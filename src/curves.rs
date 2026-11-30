//! Term structures: zero/discount curves, hazard curves, and the discount + projection pair.
//!
//! Every time argument is a year fraction on the curve's own axis (Act/365F from the valuation date for all
//! curves in the reference set). Node values are generic [`Real`], so a parallel shift seeded as a dual number
//! gives the curve Greeks in one pass.

use crate::real::Real;

/// Node time as QuantLib sees it when the reference generator builds nodes from `as_of + round(t * 365)` days.
///
/// Uses round-half-to-even like Python's `round`.
pub fn act365_node_time(t_years: f64) -> f64 {
    (t_years * 365.0).round_ties_even() / 365.0
}

/// Continuously compounded zero curve, linear in the zero rate, flat-forward extrapolation.
///
/// Reference: `ZeroCurve` (= `InterpolatedZeroCurve<Linear>`) with `Continuous` compounding and
/// `enableExtrapolation()`; discount `exp(-z(t) t)` as in `ZeroYieldStructure::discountImpl`.
#[derive(Clone, Debug)]
pub struct ZeroCurve<T: Real> {
    times: Vec<f64>,
    zeros: Vec<T>,
}

impl<T: Real> ZeroCurve<T> {
    /// Nodes must be strictly increasing in time; a single node gives a flat curve.
    pub fn new(times: Vec<f64>, zeros: Vec<T>) -> Self {
        assert!(
            !times.is_empty() && times.len() == zeros.len(),
            "ZeroCurve: need matching non-empty nodes"
        );
        assert!(
            times.windows(2).all(|w| w[0] < w[1]),
            "ZeroCurve: times must be strictly increasing"
        );
        Self { times, zeros }
    }

    /// Flat curve (reference: `FlatForward` with continuous compounding).
    pub fn flat(z: T) -> Self {
        Self {
            times: vec![0.0],
            zeros: vec![z],
        }
    }

    /// Same nodes, transformed values (e.g. lift to duals and add a shift seed).
    pub fn map<U: Real>(&self, f: impl FnMut(T) -> U) -> ZeroCurve<U> {
        ZeroCurve {
            times: self.times.clone(),
            zeros: self.zeros.iter().copied().map(f).collect(),
        }
    }

    pub fn times(&self) -> &[f64] {
        &self.times
    }

    pub fn zeros(&self) -> &[T] {
        &self.zeros
    }

    /// Continuously compounded zero rate at `t >= 0`.
    pub fn zero(&self, t: f64) -> T {
        let n = self.times.len();
        if n == 1 {
            return self.zeros[0];
        }
        let tmax = self.times[n - 1];
        // segment index; for t >= tmax this is the last segment, whose slope drives the extrapolation
        let i = self
            .times
            .partition_point(|&x| x <= t)
            .saturating_sub(1)
            .min(n - 2);
        let dx = self.times[i + 1] - self.times[i];
        if t <= tmax {
            self.zeros[i] + (self.zeros[i + 1] - self.zeros[i]) * ((t - self.times[i]) / dx)
        } else {
            let zmax = self.zeros[n - 1];
            let slope = (self.zeros[n - 1] - self.zeros[n - 2]) * (1.0 / dx);
            let inst_fwd = zmax + slope * tmax;
            (zmax * tmax + inst_fwd * (t - tmax)) * (1.0 / t)
        }
    }

    /// Discount factor `P(0, t)`.
    #[inline]
    pub fn discount(&self, t: f64) -> T {
        (-(self.zero(t) * t)).exp()
    }

    /// Simple forward `(P(t0)/P(t1) - 1) / tau` (`IborIndex::forecastFixing` / par-coupon rate).
    #[inline]
    pub fn simple_forward(&self, t0: f64, t1: f64, tau: f64) -> T {
        (self.discount(t0) / self.discount(t1) + (-1.0)) * (1.0 / tau)
    }
}

impl ZeroCurve<f64> {
    /// Build from `(years, zero)` pairs the way the reference generator does: node times are snapped to whole
    /// days (`as_of + round(t * 365)`). The pair at `t = 0` is required.
    pub fn from_year_nodes(nodes: &[(f64, f64)]) -> Self {
        Self::new(
            nodes.iter().map(|n| act365_node_time(n.0)).collect(),
            nodes.iter().map(|n| n.1).collect(),
        )
    }
}

/// Piecewise-flat hazard rate curve (backward flat: `h_i` applies on `(t_{i-1}, t_i]`, last rate extends).
///
/// Reference: `HazardRateCurve` (`InterpolatedHazardRateCurve<BackwardFlat>`).
#[derive(Clone, Debug)]
pub struct HazardCurve<T: Real> {
    times: Vec<f64>,
    hazards: Vec<T>,
}

impl<T: Real> HazardCurve<T> {
    /// `times[i]` is the right end of the interval with hazard `hazards[i]`; first interval starts at 0.
    pub fn new(times: Vec<f64>, hazards: Vec<T>) -> Self {
        assert!(
            !times.is_empty() && times.len() == hazards.len(),
            "HazardCurve: need matching non-empty nodes"
        );
        assert!(
            times[0] > 0.0 && times.windows(2).all(|w| w[0] < w[1]),
            "HazardCurve: times must increase from > 0"
        );
        Self { times, hazards }
    }

    pub fn map<U: Real>(&self, f: impl FnMut(T) -> U) -> HazardCurve<U> {
        HazardCurve {
            times: self.times.clone(),
            hazards: self.hazards.iter().copied().map(f).collect(),
        }
    }

    /// Survival probability `S(t)`.
    pub fn survival(&self, t: f64) -> T {
        let mut integral = T::c(0.0);
        let mut left = 0.0;
        for (k, (&right, &h)) in self.times.iter().zip(&self.hazards).enumerate() {
            let last = k + 1 == self.times.len();
            if t <= right || last {
                integral = integral + h * (t - left);
                break;
            }
            integral = integral + h * (right - left);
            left = right;
        }
        (-integral).exp()
    }
}

/// Discounting curve and projection (forwarding) curve. OIS single-curve is the case `fwd == disc`.
#[derive(Clone, Debug)]
pub struct CurvePair<T: Real> {
    pub disc: ZeroCurve<T>,
    pub fwd: ZeroCurve<T>,
}

impl<T: Real> CurvePair<T> {
    pub fn new(disc: ZeroCurve<T>, fwd: ZeroCurve<T>) -> Self {
        Self { disc, fwd }
    }

    /// Overnight-index (OIS) setup: forward off the discount curve.
    pub fn ois(disc: ZeroCurve<T>) -> Self {
        Self {
            fwd: disc.clone(),
            disc,
        }
    }

    #[inline]
    pub fn df(&self, t: f64) -> T {
        self.disc.discount(t)
    }

    /// Projected simple rate over `[t0, t1]` with accrual fraction `tau`.
    #[inline]
    pub fn forward(&self, t0: f64, t1: f64, tau: f64) -> T {
        self.fwd.simple_forward(t0, t1, tau)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_zero_and_flat_forward_extrapolation() {
        let c = ZeroCurve::new(vec![0.0, 1.0, 2.0], vec![0.02, 0.03, 0.04_f64]);
        assert!((c.zero(0.5) - 0.025).abs() < 1e-15);
        // beyond the last node the instantaneous forward stays at z + t * slope = 0.04 + 2 * 0.01
        let t = 3.0;
        let fwd_cum = 0.04 * 2.0 + 0.06 * (t - 2.0);
        assert!((c.discount(t) - (-fwd_cum).exp()).abs() < 1e-14);
    }

    #[test]
    fn hazard_is_piecewise_flat_backward() {
        let h = HazardCurve::new(vec![1.0, 3.0], vec![0.01, 0.02_f64]);
        assert!((h.survival(2.0) - (-(0.01 + 0.02)).exp()).abs() < 1e-15);
        assert!((h.survival(5.0) - (-(0.01 + 0.04 + 0.04)).exp()).abs() < 1e-15);
    }
}
