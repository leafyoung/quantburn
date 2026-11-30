//! Standard-normal tools shared by the exotic kernels: Gauss-Hermite nodes for `N(0, 1)` and the inverse CDF.
//!
//! * [`normal_nodes`] — `n`-point Gauss-Hermite quadrature for the standard normal (probabilists' Hermite
//!   polynomials, weights normalised to sum to 1). Same rule as `numpy.polynomial.hermite_e.hermegauss(n)` with
//!   `w / w.sum()`, used by the credit copula reference.
//! * [`norm_inv_cdf`] — `f64` inverse CDF (Acklam rational start, one Halley refinement; about 1e-15).
//! * [`norm_inv`] — generic [`Real`] inverse CDF. The value is computed in `f64`; the derivative follows from the
//!   implicit-function theorem (`dx = dp / phi(x)`), so duals pass through exactly to first order.

use crate::black_scholes_merton::normal_cdf;
use crate::real::{Real, FRAC_1_SQRT_2PI};

/// Nodes and weights of the `n`-point Gauss-Hermite rule for the standard normal (weights sum to 1), ascending.
///
/// Golub-Welsch: eigenvalues of the Jacobi matrix (zero diagonal, off-diagonal `sqrt(k)`) by the implicit QL
/// algorithm; the weights are the squared first components of the eigenvectors.
pub fn normal_nodes(n: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(n >= 1, "normal_nodes: need at least one node");
    let mut d = vec![0.0_f64; n];
    let mut e: Vec<f64> = (1..n).map(|k| (k as f64).sqrt()).collect();
    e.push(0.0);
    // z = first row of the eigenvector matrix, updated by the same rotations.
    let mut z = vec![0.0; n];
    z[0] = 1.0;
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            assert!(iter < 200, "normal_nodes: QL did not converge");
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut underflow = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                let f = z[i + 1];
                z[i + 1] = s * z[i] + c * f;
                z[i] = c * z[i] - s * f;
            }
            if underflow {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| d[a].total_cmp(&d[b]));
    let x: Vec<f64> = idx.iter().map(|&i| d[i]).collect();
    let mut w: Vec<f64> = idx.iter().map(|&i| z[i] * z[i]).collect();
    let s: f64 = w.iter().sum();
    for wi in &mut w {
        *wi /= s;
    }
    (x, w)
}

/// Inverse standard normal CDF, `p` in `(0, 1)`.
pub fn norm_inv_cdf(p: f64) -> f64 {
    assert!(p > 0.0 && p < 1.0, "norm_inv_cdf: p must be in (0, 1)");
    // Acklam's rational approximation.
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let p_low = 0.02425;
    let x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - p_low {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // One Halley step.
    let e = normal_cdf(x) - p;
    let u = e * (2.0 * std::f64::consts::PI).sqrt() * (0.5 * x * x).exp();
    x - u / (1.0 + 0.5 * x * u)
}

/// Generic inverse CDF: `f64` value, first-order derivative `1 / phi(x)` carried by the input's derivative.
pub fn norm_inv<T: Real>(p: T) -> T {
    let x = norm_inv_cdf(p.val());
    let pdf = FRAC_1_SQRT_2PI * (-0.5 * x * x).exp();
    // x + (p - Phi(x)) / phi(x): the correction is O(1e-16) in value, and carries dp / phi(x) in derivative.
    T::c(x) + (p + (-normal_cdf(x))) * (1.0 / pdf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real::Dual;

    /// Moments of the standard normal are integrated exactly by the 96-node rule (degree <= 191).
    #[test]
    fn gauss_hermite_integrates_polynomials_exactly() {
        for n in [5usize, 20, 96] {
            let (x, w) = normal_nodes(n);
            let m = |k: i32| x.iter().zip(&w).map(|(a, b)| b * a.powi(k)).sum::<f64>();
            assert!((m(0) - 1.0).abs() < 1e-13, "n={n}");
            assert!(m(1).abs() < 1e-13, "n={n}");
            assert!((m(2) - 1.0).abs() < 1e-11, "n={n}");
            assert!((m(4) - 3.0).abs() < 1e-10, "n={n}");
        }
    }

    /// `numpy.polynomial.hermite_e.hermegauss(96)` with weights / sum (`reviews/q3-ql-extras.py`, key
    /// `gh96_first_nodes`): first, two central and last nodes.
    #[test]
    fn gauss_hermite_96_matches_numpy() {
        let (x, w) = normal_nodes(96);
        for (i, xi, wi) in [
            (0usize, -18.549008962484557, 7.420995175863827e-76),
            (1, -17.719008048061845, 1.9638544529325142e-69),
            (47, -0.1599035480351621, 0.12596662157577185),
            (48, 0.1599035480351621, 0.12596662157577185),
            (95, 18.549008962484557, 7.420995175863827e-76),
        ] {
            assert!(
                (x[i] - xi).abs() < 1e-10 * (1.0 + xi.abs()),
                "x[{i}] = {} vs {xi}",
                x[i]
            );
            assert!(((w[i] - wi) / wi).abs() < 1e-8, "w[{i}] = {} vs {wi}", w[i]);
        }
    }

    #[test]
    fn inverse_cdf_round_trips_and_carries_derivative() {
        for p in [1e-10, 1e-4, 0.011928287138069482, 0.3, 0.5, 0.9, 0.9999] {
            assert!((normal_cdf(norm_inv_cdf(p)) - p).abs() <= 1e-15 * p.max(1e-3) + 1e-16);
        }
        let p = Dual::<1>::var(0, 0.04);
        let x = norm_inv(p);
        let pdf = FRAC_1_SQRT_2PI * (-0.5 * x.v * x.v).exp();
        assert!((x.d[0] - 1.0 / pdf).abs() < 1e-10);
    }
}
