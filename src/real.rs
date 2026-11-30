//! Scalar abstraction so product math is written once and evaluated with `f64` or forward-mode duals.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// Real scalar usable in the product kernels. Implemented by `f64` and [`Dual`].
pub trait Real:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Mul<f64, Output = Self>
    + Add<f64, Output = Self>
    + 'static
{
    /// Constant (zero derivative).
    fn c(x: f64) -> Self;
    /// Primal value.
    fn val(self) -> f64;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    /// Standard normal CDF (derivative: the normal density).
    fn norm_cdf(self) -> Self;
}

/// `1 / sqrt(2 pi)`.
pub const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

impl Real for f64 {
    #[inline]
    fn c(x: f64) -> Self {
        x
    }
    #[inline]
    fn val(self) -> f64 {
        self
    }
    #[inline]
    fn exp(self) -> Self {
        f64::exp(self)
    }
    #[inline]
    fn ln(self) -> Self {
        f64::ln(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline]
    fn norm_cdf(self) -> Self {
        crate::black_scholes_merton::normal_cdf(self)
    }
}

/// Forward-mode dual number carrying `N` directional derivatives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dual<const N: usize> {
    pub v: f64,
    pub d: [f64; N],
}

impl<const N: usize> Dual<N> {
    /// Independent variable number `i` with value `v` (derivative 1 in slot `i`).
    pub fn var(i: usize, v: f64) -> Self {
        let mut d = [0.0; N];
        d[i] = 1.0;
        Self { v, d }
    }
}

impl<const N: usize> Add for Dual<N> {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            d: std::array::from_fn(|i| self.d[i] + o.d[i]),
        }
    }
}
impl<const N: usize> Sub for Dual<N> {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            d: std::array::from_fn(|i| self.d[i] - o.d[i]),
        }
    }
}
impl<const N: usize> Mul for Dual<N> {
    type Output = Self;
    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)] // product rule
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d: std::array::from_fn(|i| self.d[i] * o.v + self.v * o.d[i]),
        }
    }
}
impl<const N: usize> Div for Dual<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        let inv = 1.0 / o.v;
        let q = self.v * inv;
        Self {
            v: q,
            d: std::array::from_fn(|i| (self.d[i] - q * o.d[i]) * inv),
        }
    }
}
impl<const N: usize> Neg for Dual<N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: std::array::from_fn(|i| -self.d[i]),
        }
    }
}
impl<const N: usize> Mul<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn mul(self, k: f64) -> Self {
        Self {
            v: self.v * k,
            d: std::array::from_fn(|i| self.d[i] * k),
        }
    }
}
impl<const N: usize> Add<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn add(self, k: f64) -> Self {
        Self {
            v: self.v + k,
            d: self.d,
        }
    }
}

impl<const N: usize> Real for Dual<N> {
    #[inline]
    fn c(x: f64) -> Self {
        Self { v: x, d: [0.0; N] }
    }
    #[inline]
    fn val(self) -> f64 {
        self.v
    }
    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            d: std::array::from_fn(|i| self.d[i] * e),
        }
    }
    #[inline]
    fn ln(self) -> Self {
        let inv = 1.0 / self.v;
        Self {
            v: self.v.ln(),
            d: std::array::from_fn(|i| self.d[i] * inv),
        }
    }
    #[inline]
    fn sqrt(self) -> Self {
        let r = self.v.sqrt();
        let half_inv = 0.5 / r;
        Self {
            v: r,
            d: std::array::from_fn(|i| self.d[i] * half_inv),
        }
    }
    #[inline]
    fn norm_cdf(self) -> Self {
        let pdf = FRAC_1_SQRT_2PI * (-0.5 * self.v * self.v).exp();
        Self {
            v: crate::black_scholes_merton::normal_cdf(self.v),
            d: std::array::from_fn(|i| self.d[i] * pdf),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_matches_analytic_derivative() {
        // f(x, y) = ln(x) * exp(y) / (x + y)
        let f = |x: Dual<2>, y: Dual<2>| x.ln() * y.exp() / (x + y);
        let (x0, y0) = (1.7_f64, 0.4_f64);
        let r = f(Dual::var(0, x0), Dual::var(1, y0));
        let s = x0 + y0;
        let dx = (y0.exp() / x0) / s - x0.ln() * y0.exp() / (s * s);
        let dy = x0.ln() * y0.exp() / s - x0.ln() * y0.exp() / (s * s);
        assert!((r.v - x0.ln() * y0.exp() / s).abs() < 1e-14);
        assert!((r.d[0] - dx).abs() < 1e-13 && (r.d[1] - dy).abs() < 1e-13);
    }

    #[test]
    fn dual_sqrt_and_norm_cdf_derivatives() {
        let x = Dual::<1>::var(0, 0.7);
        assert!((x.sqrt().d[0] - 0.5 / 0.7_f64.sqrt()).abs() < 1e-15);
        let n = x.norm_cdf();
        assert!((n.v - 0.758_036_347_776_926_9).abs() < 1e-14);
        assert!((n.d[0] - FRAC_1_SQRT_2PI * (-0.245_f64).exp()).abs() < 1e-15);
    }
}
