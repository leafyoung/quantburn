//! Port of `black_scholes_merton.py` (torchquantlib core/asset_pricing/option).
//!
//! Closed-form scalar math in f64. Also provides the crate-shared
//! high-accuracy `erf` / `normal_cdf` (double precision: Taylor series for
//! |x| < 1.6, continued-fraction erfc tail for larger |x|), used by the other
//! option modules.

/// Error function, double precision (~1e-15). Series for |x| < 1.6,
/// continued-fraction erfc tail for larger |x|.
pub fn erf(x: f64) -> f64 {
    let sqrt_pi = std::f64::consts::PI.sqrt();
    if x.abs() < 1.6 {
        // erf(x) = 2/sqrt(pi) * sum_{n>=0} (-1)^n x^(2n+1) / (n! * (2n+1))
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        let mut n = 0u64;
        while n < 300 {
            n += 1;
            term *= -x2 / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-18 * (sum.abs() + 1.0) || term.abs() < 1e-300 {
                break;
            }
        }
        2.0 / sqrt_pi * sum
    } else if x > 0.0 {
        1.0 - erfc_tail(x)
    } else {
        erfc_tail(-x) - 1.0
    }
}

/// erfc(x) for x >= 1.6 by the continued fraction
/// `erfc(x) = exp(-x^2) / sqrt(pi) * 1 / (x + (1/2) / (x + 1 / (x + (3/2) / (x + 2 / (x + ...)))))`,
/// evaluated forward with the modified Lentz algorithm until the update is below 1e-16 (relative error about 1e-15;
/// 25 terms at x = 4, 150 at x = 1.6).
///
/// This replaces a trapezoid-quadrature evaluation that was only O(h^2) accurate (3e-4 to 8e-4 relative for
/// 3.5 < |z| < 7), which the barrier tests exposed as 4e-6 price differences against QuantLib.
fn erfc_tail(x: f64) -> f64 {
    let tiny = 1e-300;
    let mut f = x;
    let (mut c, mut d) = (x, 0.0);
    for k in 1..2000 {
        let a = 0.5 * k as f64;
        d = x + a * d;
        if d == 0.0 {
            d = tiny;
        }
        c = x + a / c;
        if c == 0.0 {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    (-x * x).exp() / (std::f64::consts::PI.sqrt() * f)
}

/// Standard normal CDF.
///
/// Evaluated as `erfc(-x / sqrt(2)) / 2` so the left tail keeps full relative precision (no `1 + erf` cancellation).
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / std::f64::consts::SQRT_2)
}

/// Complementary error function `1 - erf(x)` with full relative precision in the right tail.
pub fn erfc(x: f64) -> f64 {
    if x >= 1.6 {
        erfc_tail(x)
    } else if x <= -1.6 {
        2.0 - erfc_tail(-x)
    } else {
        1.0 - erf(x)
    }
}

/// Zero-volatility value: discounted max(forward - strike, 0) style payoff.
fn deterministic_option_value(
    option_type: &str,
    spot: f64,
    strike: f64,
    expiry: f64,
    rate: f64,
    dividend: f64,
) -> f64 {
    let forward_spot = spot * ((rate - dividend) * expiry).exp();
    let discount_factor = (-rate * expiry).exp();
    if option_type == "call" {
        discount_factor * (forward_spot - strike).max(0.0)
    } else {
        discount_factor * (strike - forward_spot).max(0.0)
    }
}

/// Price a Black-Scholes-Merton option.
///
/// `option_style = "american"` uses the same lower-bounded approximation as
/// the Python source: max(european price, intrinsic value).
pub fn black_scholes_merton(
    option_type: &str,
    option_style: &str,
    spot: f64,
    strike: f64,
    expiry: f64,
    volatility: f64,
    rate: f64,
    dividend: f64,
) -> f64 {
    if option_type != "call" && option_type != "put" {
        panic!("option_type must be either 'call' or 'put'.");
    }
    if option_style != "european" && option_style != "american" {
        panic!("option_style must be either 'european' or 'american'.");
    }

    let european_price = if volatility <= 0.0 {
        deterministic_option_value(option_type, spot, strike, expiry, rate, dividend)
    } else {
        let sqrt_expiry = expiry.sqrt();
        let d1 = ((spot / strike).ln()
            + (rate - dividend + 0.5 * volatility * volatility) * expiry)
            / (volatility * sqrt_expiry);
        let d2 = d1 - volatility * sqrt_expiry;
        let nd1 = normal_cdf(d1);
        let nd2 = normal_cdf(d2);
        if option_type == "call" {
            spot * (-dividend * expiry).exp() * nd1 - strike * (-rate * expiry).exp() * nd2
        } else {
            strike * (-rate * expiry).exp() * (1.0 - nd2)
                - spot * (-dividend * expiry).exp() * (1.0 - nd1)
        }
    };

    if option_style == "european" {
        return european_price;
    }
    let intrinsic_value = if option_type == "call" {
        (spot - strike).max(0.0)
    } else {
        (strike - spot).max(0.0)
    };
    european_price.max(intrinsic_value)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected values from scripts/gen_black_scholes_merton.py (pure f64).
    #[test]
    fn european_call_put() {
        assert!(
            (black_scholes_merton("call", "european", 100.0, 100.0, 1.0, 0.2, 0.05, 0.02)
                - 9.227005508154036)
                .abs()
                < 1e-9
        );
        assert!(
            (black_scholes_merton("put", "european", 100.0, 100.0, 1.0, 0.2, 0.05, 0.02)
                - 6.330080627549918)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn american_style_is_max_of_european_and_intrinsic() {
        // ITM put where intrinsic dominates.
        let v = black_scholes_merton("put", "american", 80.0, 100.0, 1.0, 0.1, 0.05, 0.0);
        assert!((v - 20.0).abs() < 1e-9);
        // OTM call: american == european (intrinsic = 0 < european).
        let c = black_scholes_merton("call", "american", 90.0, 100.0, 1.0, 0.3, 0.02, 0.0);
        assert!((c - 7.64638494703226).abs() < 1e-9);
    }

    #[test]
    fn zero_volatility_deterministic() {
        let v = black_scholes_merton("call", "european", 100.0, 90.0, 2.0, 0.0, 0.03, 0.01);
        assert!((v - 13.261059308093147).abs() < 1e-9);
        let p = black_scholes_merton("put", "european", 100.0, 100.0, 2.0, 0.0, 0.03, 0.01);
        assert!(p.abs() < 1e-12);
    }

    #[test]
    fn normal_cdf_accuracy() {
        // Reference: scipy.stats.norm.cdf.
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-14);
        assert!((normal_cdf(1.0) - 0.8413447460685429).abs() < 1e-14);
        assert!((normal_cdf(-2.5) - 0.006209665325776132).abs() < 1e-13);
        assert!((normal_cdf(6.0) - 0.9999999990134123).abs() < 1e-12);
    }
}

#[cfg(test)]
mod cdf_tail_tests {
    use super::normal_cdf;

    /// Reference values from `scipy.stats.norm.cdf` (full double precision), left tail and the series/tail switch.
    #[test]
    fn normal_cdf_tail_is_accurate_to_relative_1e_13() {
        for (x, want) in [
            (-2.0, 0.022750131948179195),
            (-3.0, 0.0013498980316300933),
            (-3.5, 0.00023262907903552504),
            (-4.0, 3.167124183311986e-05),
            (-5.0, 2.866515718791933e-07),
            (-6.0, 9.865876450376946e-10),
            (-7.0, 1.279812543885835e-12),
            (-8.0, 6.22096057427174e-16),
        ] {
            let got = normal_cdf(x);
            assert!(
                ((got - want) / want).abs() < 1e-13,
                "N({x}) = {got}, want {want}"
            );
        }
    }
}
