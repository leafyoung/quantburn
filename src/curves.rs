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

/// Discount curve with `ln P(0, t)` linear in `t` between the nodes (piecewise-constant instantaneous forward rate).
///
/// Reference: QuantLib `PiecewiseYieldCurve` over `DiscountCurve` with `LogLinear` interpolation
/// (`InterpolatedDiscountCurve<LogLinear>`), i.e. `PiecewiseLogLinearDiscount`, with the following extrapolation:
/// * before the first node the zero rate is constant (an implicit node `(0, ln P = 0)` is added when the first node is
///   at `t > 0`), so `ln P(t) = ln P(t_1) * t / t_1`;
/// * after the last node the instantaneous forward is constant at the last segment's value (`ln P` continues with the
///   last segment's slope), which is QuantLib's behaviour with `enableExtrapolation()`.
///
/// Node values are generic [`Real`], so the derivatives with respect to the node `ln P` follow from dual numbers.
#[derive(Clone, Debug)]
pub struct LogLinearDiscountCurve<T: Real> {
    times: Vec<f64>,
    ln_dfs: Vec<T>,
}

impl<T: Real> LogLinearDiscountCurve<T> {
    /// `times` strictly increasing; `ln_dfs[i] = ln P(0, times[i])`. If `times[0] == 0` its `ln P` must be 0; if
    /// `times[0] > 0` the node `(0, 0)` is implicit. At least one node with `t > 0` is required.
    pub fn new(times: Vec<f64>, ln_dfs: Vec<T>) -> Self {
        assert!(
            !times.is_empty() && times.len() == ln_dfs.len(),
            "LogLinearDiscountCurve: need matching non-empty nodes"
        );
        assert!(
            times[0] >= 0.0 && times.windows(2).all(|w| w[0] < w[1]),
            "LogLinearDiscountCurve: times must be non-negative and strictly increasing"
        );
        if times[0] == 0.0 {
            assert!(
                times.len() >= 2 && ln_dfs[0].val().abs() < 1e-14,
                "LogLinearDiscountCurve: a node at t = 0 needs ln P = 0 and a second node"
            );
            Self { times, ln_dfs }
        } else {
            let mut t = Vec::with_capacity(times.len() + 1);
            let mut v = Vec::with_capacity(times.len() + 1);
            t.push(0.0);
            v.push(T::c(0.0));
            t.extend(times);
            v.extend(ln_dfs);
            Self {
                times: t,
                ln_dfs: v,
            }
        }
    }

    /// From discount factors `P(0, t_i)`.
    pub fn from_discounts(times: Vec<f64>, dfs: Vec<T>) -> Self {
        assert!(
            dfs.iter().all(|d| d.val() > 0.0),
            "LogLinearDiscountCurve: discount factors must be positive"
        );
        Self::new(times, dfs.into_iter().map(|d| d.ln()).collect())
    }

    /// Same nodes, transformed values (e.g. lift to duals and add a shift seed).
    pub fn map<U: Real>(&self, f: impl FnMut(T) -> U) -> LogLinearDiscountCurve<U> {
        LogLinearDiscountCurve {
            times: self.times.clone(),
            ln_dfs: self.ln_dfs.iter().copied().map(f).collect(),
        }
    }

    /// Node times (including the implicit node at 0).
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// Node values `ln P(0, t_i)` (including the implicit node at 0).
    pub fn ln_dfs(&self) -> &[T] {
        &self.ln_dfs
    }

    /// Segment index of `t` (the last segment drives the extrapolation).
    fn segment(&self, t: f64) -> usize {
        let n = self.times.len();
        self.times
            .partition_point(|&x| x <= t)
            .saturating_sub(1)
            .min(n - 2)
    }

    /// `ln P(0, t)` for `t >= 0`.
    pub fn ln_discount(&self, t: f64) -> T {
        debug_assert!(t >= 0.0, "LogLinearDiscountCurve: t must be non-negative");
        let i = self.segment(t);
        let dx = self.times[i + 1] - self.times[i];
        // inside a segment and beyond the last node the same formula holds: linear continuation of the segment
        self.ln_dfs[i] + (self.ln_dfs[i + 1] - self.ln_dfs[i]) * ((t - self.times[i]) / dx)
    }

    /// Discount factor `P(0, t)`.
    #[inline]
    pub fn discount(&self, t: f64) -> T {
        self.ln_discount(t).exp()
    }

    /// Continuously compounded zero rate `-ln P(0, t) / t` (the limit at `t = 0` is the first segment's rate).
    pub fn zero(&self, t: f64) -> T {
        let tt = if t > 0.0 { t } else { 0.5 * self.times[1] };
        -(self.ln_discount(tt) * (1.0 / tt))
    }

    /// Instantaneous forward rate at `t` (right-continuous at the nodes): minus the slope of `ln P`.
    pub fn inst_forward(&self, t: f64) -> T {
        let i = self.segment(t);
        let dx = self.times[i + 1] - self.times[i];
        -((self.ln_dfs[i + 1] - self.ln_dfs[i]) * (1.0 / dx))
    }

    /// Simple forward `(P(t0)/P(t1) - 1) / tau`, the same convention as [`ZeroCurve::simple_forward`].
    #[inline]
    pub fn simple_forward(&self, t0: f64, t1: f64, tau: f64) -> T {
        (self.discount(t0) / self.discount(t1) + (-1.0)) * (1.0 / tau)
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

    #[test]
    fn loglinear_is_exact_at_nodes_and_geometric_between() {
        let (t, p) = (vec![1.0, 2.0, 5.0], vec![0.97, 0.93, 0.80_f64]);
        let c = LogLinearDiscountCurve::from_discounts(t.clone(), p.clone());
        for (ti, pi) in t.iter().zip(&p) {
            assert!((c.discount(*ti) - pi).abs() < 1e-15);
        }
        // midpoint of a segment is the geometric mean of the end discounts
        assert!((c.discount(1.5) - (0.97_f64 * 0.93).sqrt()).abs() < 1e-15);
        assert!((c.discount(0.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn loglinear_constant_zero_before_first_node_and_constant_forward_after_last() {
        let c =
            LogLinearDiscountCurve::from_discounts(vec![1.0, 2.0, 5.0], vec![0.97, 0.93, 0.80_f64]);
        // before the first node: constant zero rate
        let z1 = -(0.97_f64).ln();
        assert!((c.zero(0.25) - z1).abs() < 1e-14);
        assert!((c.discount(0.25) - (-z1 * 0.25).exp()).abs() < 1e-15);
        // after the last node: the forward of the last segment continues
        let f_last = -((0.80_f64).ln() - (0.93_f64).ln()) / 3.0;
        assert!((c.inst_forward(7.0) - f_last).abs() < 1e-14);
        assert!((c.discount(8.0) - (0.80_f64 * (-f_last * 3.0).exp())).abs() < 1e-14);
        // the forward is piecewise constant inside a segment
        assert!((c.inst_forward(1.2) - c.inst_forward(1.9)).abs() < 1e-15);
    }

    #[test]
    fn loglinear_explicit_zero_node_and_simple_forward() {
        let c = LogLinearDiscountCurve::new(vec![0.0, 1.0, 3.0], vec![0.0, -0.03, -0.12_f64]);
        assert!((c.ln_discount(2.0) - (-0.075)).abs() < 1e-15);
        let f = c.simple_forward(1.0, 2.0, 1.0);
        assert!((f - ((0.075_f64 - 0.03).exp() - 1.0)).abs() < 1e-14);
    }

    #[test]
    fn loglinear_dual_derivative_matches_finite_difference() {
        use crate::real::Dual;
        let t = vec![1.0, 2.0, 5.0];
        let base = [-0.03_f64, -0.07, -0.22];
        let eval =
            |v: [f64; 3], q: f64| LogLinearDiscountCurve::new(t.clone(), v.to_vec()).discount(q);
        for q in [0.4, 1.5, 3.0, 7.5] {
            let c = LogLinearDiscountCurve::new(
                t.clone(),
                (0..3).map(|i| Dual::<3>::var(i, base[i])).collect(),
            );
            let d = c.discount(q);
            for k in 0..3 {
                let h = 1e-6;
                let (mut up, mut dn) = (base, base);
                up[k] += h;
                dn[k] -= h;
                let fd = (eval(up, q) - eval(dn, q)) / (2.0 * h);
                assert!(
                    (d.d[k] - fd).abs() < 1e-9,
                    "q {q} node {k}: {} vs {fd}",
                    d.d[k]
                );
            }
        }
    }
}
