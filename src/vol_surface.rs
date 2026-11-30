//! Volatility-surface node tables and the interpolation QuantLib applies to them.
//!
//! * [`BlackVarianceSurface`] — expiry x strike Black vol grid. Reference: `BlackVarianceSurface`
//!   (bilinear on total variance `vol^2 * t`, a zero-variance node at `t = 0`, flat vol beyond the last expiry, and
//!   by default *linear* extrapolation of the variance in strike: QuantLib's `InterpolatorDefaultExtrapolation`,
//!   not constant. Far outside the grid the variance can turn negative and the vol NaN, as in QuantLib).
//! * [`SwaptionVolMatrix`] — expiry x swap-length grid, bilinear on the vol itself, flat extrapolation. Reference:
//!   `SwaptionVolatilityMatrix` with `flatExtrapolation = true` (QuantLib still rejects lookups outside the grid
//!   through its range check; this struct does not, it just clamps).
//!
//! Node values are generic [`Real`], so a vol bump seeded as a dual number gives vega in one pass. Times are
//! Act/365F year fractions of the node dates; use [`act365_node_time`] for nodes the generator
//! built as `as_of + round(t * 365)` days.

use crate::curves::act365_node_time;
use crate::real::Real;

/// Lower node index and weight of the upper node, for `x` inside or beyond `xs` (callers clamp when needed).
fn locate(xs: &[f64], x: f64) -> (usize, f64) {
    let n = xs.len();
    let i = xs.partition_point(|&v| v <= x).saturating_sub(1).min(n - 2);
    (i, (x - xs[i]) / (xs[i + 1] - xs[i]))
}

/// `a + (b - a) * w`.
fn lerp<T: Real>(a: T, b: T, w: f64) -> T {
    a + (b - a) * w
}

/// Black vol surface on `expiries x strikes`, QuantLib `BlackVarianceSurface` semantics.
#[derive(Clone, Debug)]
pub struct BlackVarianceSurface<T: Real> {
    times: Vec<f64>,
    /// `[0, times..]`: the extended axis with the zero-variance node.
    ext_times: Vec<f64>,
    strikes: Vec<f64>,
    /// `vols[time][strike]` (the transpose of QuantLib's strikes x dates `Matrix`).
    vols: Vec<Vec<T>>,
    /// Clamp the strike to the grid instead of extrapolating linearly (`ConstantExtrapolation`).
    constant_strike_extrapolation: bool,
}

impl<T: Real> BlackVarianceSurface<T> {
    /// `times` strictly increasing and positive, `strikes` strictly increasing (at least two),
    /// `vols[time][strike]`.
    pub fn new(times: Vec<f64>, strikes: Vec<f64>, vols: Vec<Vec<T>>) -> Self {
        assert!(
            strikes.len() >= 2 && !times.is_empty(),
            "surface needs 2+ strikes and 1+ expiry"
        );
        assert!(
            times[0] > 0.0 && times.windows(2).all(|w| w[0] < w[1]),
            "expiries must increase from > 0"
        );
        assert!(
            strikes.windows(2).all(|w| w[0] < w[1]),
            "strikes must increase"
        );
        assert!(
            vols.len() == times.len() && vols.iter().all(|r| r.len() == strikes.len()),
            "vol grid must be expiries x strikes"
        );
        Self {
            ext_times: std::iter::once(0.0).chain(times.iter().copied()).collect(),
            times,
            strikes,
            vols,
            constant_strike_extrapolation: false,
        }
    }

    /// Switch to QuantLib's `ConstantExtrapolation` in strike (vol of the nearest strike outside the grid).
    pub fn with_constant_strike_extrapolation(mut self) -> Self {
        self.constant_strike_extrapolation = true;
        self
    }

    /// Expiries in years as the generator places them (day-snapped, see [`act365_node_time`]).
    pub fn from_year_nodes(expiries: &[f64], strikes: Vec<f64>, vols: Vec<Vec<T>>) -> Self {
        Self::new(
            expiries.iter().map(|&t| act365_node_time(t)).collect(),
            strikes,
            vols,
        )
    }

    /// Same grid, transformed vols (e.g. a parallel shift carried by a dual variable).
    pub fn map<U: Real>(&self, mut f: impl FnMut(T) -> U) -> BlackVarianceSurface<U> {
        BlackVarianceSurface {
            times: self.times.clone(),
            ext_times: self.ext_times.clone(),
            strikes: self.strikes.clone(),
            vols: self
                .vols
                .iter()
                .map(|r| r.iter().map(|&v| f(v)).collect())
                .collect(),
            constant_strike_extrapolation: self.constant_strike_extrapolation,
        }
    }

    /// Total variance at node `j` of the extended time axis `[0, t_1, ..]`.
    fn node_var(&self, j: usize, s: usize) -> T {
        if j == 0 {
            T::c(0.0)
        } else {
            let v = self.vols[j - 1][s];
            v * v * self.times[j - 1]
        }
    }

    /// Total variance `sigma^2 t` at `(t, strike)`.
    pub fn variance(&self, t: f64, strike: f64) -> T {
        if t == 0.0 {
            return T::c(0.0);
        }
        let k = if self.constant_strike_extrapolation {
            strike.clamp(self.strikes[0], self.strikes[self.strikes.len() - 1])
        } else {
            strike
        };
        let tmax = self.times[self.times.len() - 1];
        let (tq, scale) = if t <= tmax {
            (t, 1.0)
        } else {
            (tmax, t / tmax)
        };
        let (i, wt) = locate(&self.ext_times, tq);
        let (s, wk) = locate(&self.strikes, k);
        let lo = lerp(self.node_var(i, s), self.node_var(i, s + 1), wk);
        let hi = lerp(self.node_var(i + 1, s), self.node_var(i + 1, s + 1), wk);
        lerp(lo, hi, wt) * scale
    }

    /// Black vol `sqrt(variance / t)` (QuantLib floors `t` at machine epsilon).
    pub fn vol(&self, t: f64, strike: f64) -> T {
        let t = t.max(f64::EPSILON);
        (self.variance(t, strike) * (1.0 / t)).sqrt()
    }
}

/// Normal (or lognormal) swaption vols on `expiries x swap lengths`, bilinear with flat extrapolation.
#[derive(Clone, Debug)]
pub struct SwaptionVolMatrix<T: Real> {
    expiries: Vec<f64>,
    lengths: Vec<f64>,
    /// `vols[expiry][length]`.
    vols: Vec<Vec<T>>,
}

impl<T: Real> SwaptionVolMatrix<T> {
    pub fn new(expiries: Vec<f64>, lengths: Vec<f64>, vols: Vec<Vec<T>>) -> Self {
        assert!(
            expiries.len() >= 2 && lengths.len() >= 2,
            "matrix needs 2+ expiries and 2+ lengths"
        );
        assert!(
            expiries.windows(2).all(|w| w[0] < w[1]) && lengths.windows(2).all(|w| w[0] < w[1]),
            "axes must increase"
        );
        assert!(
            vols.len() == expiries.len() && vols.iter().all(|r| r.len() == lengths.len()),
            "vol grid must be expiries x lengths"
        );
        Self {
            expiries,
            lengths,
            vols,
        }
    }

    pub fn map<U: Real>(&self, mut f: impl FnMut(T) -> U) -> SwaptionVolMatrix<U> {
        SwaptionVolMatrix {
            expiries: self.expiries.clone(),
            lengths: self.lengths.clone(),
            vols: self
                .vols
                .iter()
                .map(|r| r.iter().map(|&v| f(v)).collect())
                .collect(),
        }
    }

    /// Vol at option time `expiry` and swap length `length` (both in years).
    pub fn vol(&self, expiry: f64, length: f64) -> T {
        let e = expiry.clamp(self.expiries[0], self.expiries[self.expiries.len() - 1]);
        let l = length.clamp(self.lengths[0], self.lengths[self.lengths.len() - 1]);
        let (i, we) = locate(&self.expiries, e);
        let (j, wl) = locate(&self.lengths, l);
        let lo = lerp(self.vols[i][j], self.vols[i][j + 1], wl);
        let hi = lerp(self.vols[i + 1][j], self.vols[i + 1][j + 1], wl);
        lerp(lo, hi, we)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real::Dual;

    /// Market node tables of `warmrisk/qlref/cases/_market.json`, in QuantLib `Matrix` layout `[strike][expiry]`.
    const FX_T: [f64; 5] = [1.0 / 12.0, 0.25, 0.5, 1.0, 2.0];
    const FX_K: [f64; 5] = [1.0, 1.05, 1.1, 1.15, 1.2];
    const FX_VOL: [[f64; 5]; 5] = [
        [0.095, 0.092, 0.09, 0.089, 0.088],
        [0.09, 0.087, 0.085, 0.085, 0.086],
        [0.092, 0.088, 0.086, 0.087, 0.089],
        [0.095, 0.091, 0.089, 0.09, 0.093],
        [0.098, 0.094, 0.092, 0.094, 0.098],
    ];
    const EQ_T: [f64; 4] = [0.25, 0.5, 1.0, 2.0];
    const EQ_K: [f64; 5] = [70.0, 85.0, 100.0, 115.0, 130.0];
    const EQ_VOL: [[f64; 4]; 5] = [
        [0.3, 0.29, 0.28, 0.27],
        [0.25, 0.245, 0.24, 0.235],
        [0.21, 0.21, 0.21, 0.21],
        [0.19, 0.195, 0.2, 0.205],
        [0.18, 0.185, 0.19, 0.2],
    ];
    const CM_K: [f64; 5] = [60.0, 70.0, 75.0, 80.0, 90.0];
    const CM_VOL: [[f64; 4]; 5] = [
        [0.4, 0.38, 0.36, 0.34],
        [0.35, 0.34, 0.33, 0.32],
        [0.32, 0.32, 0.31, 0.3],
        [0.31, 0.31, 0.3, 0.295],
        [0.32, 0.32, 0.31, 0.3],
    ];

    /// `[strike][expiry]` -> `[expiry][strike]`.
    fn grid<const E: usize>(rows: &[[f64; E]]) -> Vec<Vec<f64>> {
        (0..E)
            .map(|j| rows.iter().map(|r| r[j]).collect())
            .collect()
    }

    fn check(what: &str, got: f64, want: f64) {
        let e = (got - want).abs() / want.abs();
        assert!(e < 1e-13, "{what}: got {got}, want {want}, rel err {e:e}");
    }

    /// `blackVol(t, K)` sampled from QuantLib 1.44 (`reviews/q2-ql-extras.py`), incl. the extrapolation regions
    /// (linear in variance in strike, flat vol in time).
    #[test]
    fn black_variance_surface_matches_quantlib() {
        let fx = BlackVarianceSurface::from_year_nodes(&FX_T, FX_K.to_vec(), grid(&FX_VOL));
        let eq = BlackVarianceSurface::from_year_nodes(&EQ_T, EQ_K.to_vec(), grid(&EQ_VOL));
        let cm = BlackVarianceSurface::from_year_nodes(&EQ_T, CM_K.to_vec(), grid(&CM_VOL));
        #[rustfmt::skip]
        let fx_ref = [
            (0.05, 1.1, 0.09200000000000001), (0.3, 1.07, 0.08673074378678082), (0.75, 1.12, 0.0878820392532804),
            (1.5, 1.18, 0.09484302820977407), (3.0, 1.1, 0.089), (0.5, 0.9, 0.09923238167942201),
            (0.5, 1.3, 0.09774529183803553), (1.0, 1.1, 0.087),
        ];
        #[rustfmt::skip]
        let eq_ref = [
            (0.1, 100.0, 0.21000000000000002), (0.3, 92.0, 0.23122998494155783), (0.75, 107.0, 0.20464878024166658),
            (1.5, 120.0, 0.2011632835948615), (3.0, 100.0, 0.21), (0.5, 50.0, 0.34080051480672946),
            (0.5, 150.0, 0.17078597904255124), (1.0, 105.0, 0.20672042311618205),
        ];
        #[rustfmt::skip]
        let cm_ref = [
            (0.1, 75.0, 0.32), (0.3, 65.0, 0.37074065077488644), (0.75, 78.0, 0.3073902131971656),
            (1.5, 85.0, 0.30004166377354996), (3.0, 75.0, 0.30000000000000004), (0.5, 40.0, 0.4492556077478568),
            (0.5, 120.0, 0.3482273611908852), (0.5, 78.0, 0.31398444150657645),
        ];
        for (name, s, pts) in [
            ("fx", &fx, &fx_ref[..]),
            ("eq", &eq, &eq_ref[..]),
            ("cm", &cm, &cm_ref[..]),
        ] {
            for &(t, k, want) in pts {
                check(&format!("{name} vol({t},{k})"), s.vol(t, k), want);
            }
        }
    }

    #[test]
    fn swaption_matrix_matches_quantlib() {
        // option times of QuantLib's matrix (day counts / 365), swap lengths in years
        let exp = vec![
            181.0 / 365.0,
            1.0,
            733.0 / 365.0,
            1826.0 / 365.0,
            3652.0 / 365.0,
        ];
        let m = SwaptionVolMatrix::new(
            exp,
            vec![1.0, 2.0, 5.0, 10.0],
            vec![
                vec![0.0075, 0.0078, 0.0082, 0.0085],
                vec![0.0078, 0.008, 0.0084, 0.0086],
                vec![0.0082, 0.0084, 0.0086, 0.0087],
                vec![0.0085, 0.0086, 0.0087, 0.0087],
                vec![0.0086, 0.0087, 0.0088, 0.0088],
            ],
        );
        let samples = [
            (0.75, 1.5, 0.00777601902173913),
            (1.5, 3.0, 0.008298641304347825),
            (3.0, 7.0, 0.008659871912168344),
            (7.0, 4.0, 0.008706589996349032),
            (1.0, 5.0, 0.0084),
        ];
        for (e, l, want) in samples {
            check(&format!("swn vol({e},{l})"), m.vol(e, l), want);
        }
        // flat extrapolation: outside the grid the nearest edge value
        assert_eq!(m.vol(20.0, 30.0), 0.0088);
        assert_eq!(m.vol(0.01, 0.1), 0.0075);
    }

    /// Dual vega through the variance interpolation equals a central difference of the surface.
    #[test]
    fn vol_shift_dual_matches_bump() {
        let s = BlackVarianceSurface::from_year_nodes(&EQ_T, EQ_K.to_vec(), grid(&EQ_VOL));
        let shifted = |x: f64| s.map(|v| v + x).vol(0.8, 107.0);
        let d = s
            .map(|v| Dual::<1>::c(v) + Dual::<1>::var(0, 0.0))
            .vol(0.8, 107.0);
        let fd = (shifted(1e-6) - shifted(-1e-6)) / 2e-6;
        assert!((d.d[0] - fd).abs() < 1e-9, "{} vs {fd}", d.d[0]);
        assert!((d.v - shifted(0.0)).abs() < 1e-15);
    }
}
