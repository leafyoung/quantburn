//! Barrier and digital options on a Black-Scholes-Merton underlying (FX, EQ and CM share the kernels).
//!
//! | Product | Kernel | QuantLib reference |
//! |---|---|---|
//! | Single barrier, continuous monitoring, 4 types x call/put, rebate | [`barrier_option`] | `AnalyticBarrierEngine` (Reiner-Rubinstein) |
//! | Cash-or-nothing / asset-or-nothing digital | [`digital_option`] | `AnalyticEuropeanEngine` with `CashOrNothingPayoff`, `AssetOrNothingPayoff` |
//! | Digital with the smile slope (call-spread limit) | [`digital_from_call_spread`] | none (QuantLib's engine prices at flat vol(K)) |
//! | Binary barrier (touch / no-touch style), payoff at expiry | [`binary_barrier`] | `AnalyticBinaryBarrierEngine` |
//! | Knock-out PDE cross-check | [`barrier_pde`] | none (internal finite-difference check) |
//!
//! All analytic kernels are generic over [`Real`], so spot, vol and the discount factors can be dual numbers: the
//! dual derivative of the closed form is the exact analytic Greek (for the barrier families too; the closed form is
//! smooth in spot, vol and rates away from the barrier). Inputs are discount factors to expiry on the domestic
//! (`df_r`) and carry (`df_q`) curves and the Black vol at `(T, K)` of the contract: QuantLib looks the vol up at
//! the payoff strike, not at the barrier. Use [`crate::vanilla_options`] for the plain vanilla.
//!
//! Gaps against the QuantLib source: the log-space fallback for `(H/S)^(2 mu)` overflow at tiny variance is not
//! reproduced, and a zero-variance contract is rejected instead of priced as a forward payoff.

use crate::real::Real;
use crate::vanilla_options::OptionType;

/// Barrier direction and knock behaviour (QuantLib `Barrier::Type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierType {
    DownIn,
    UpIn,
    DownOut,
    UpOut,
}

impl BarrierType {
    fn is_down(self) -> bool {
        matches!(self, Self::DownIn | Self::DownOut)
    }
    fn is_in(self) -> bool {
        matches!(self, Self::DownIn | Self::UpIn)
    }
}

/// Underlying and curves for one contract: `vol` is the Black vol at `(t, strike)`, `df_r`/`df_q` the discount
/// factors to expiry on the domestic and carry curves (FX: foreign curve, EQ: dividend curve, CM: convenience yield).
#[derive(Clone, Copy, Debug)]
pub struct Bsm<T: Real> {
    pub spot: T,
    pub t: f64,
    pub df_r: T,
    pub df_q: T,
    pub vol: T,
}

impl<T: Real> Bsm<T> {
    fn std_dev(&self) -> T {
        self.vol * self.t.sqrt()
    }
    /// Continuously compounded zero rates at expiry, as QuantLib's `zeroRate(date, Continuous)`.
    fn zero_rates(&self) -> (T, T) {
        let inv_t = -1.0 / self.t;
        (self.df_r.ln() * inv_t, self.df_q.ln() * inv_t)
    }
}

/// One barrier contract.
#[derive(Clone, Copy, Debug)]
pub struct BarrierSpec {
    pub kind: OptionType,
    pub barrier_type: BarrierType,
    pub strike: f64,
    pub barrier: f64,
    /// Paid at expiry for knock-in, at the hit for knock-out (QuantLib convention).
    pub rebate: f64,
}

/// `power * N(y)` with `power = exp(log_power)`.
#[inline]
fn pow_n<T: Real>(log_power: T, y: T) -> T {
    log_power.exp() * y.norm_cdf()
}

/// Single-barrier option value per unit notional, continuous monitoring.
///
/// Reference: `AnalyticBarrierEngine::calculate` (terms A to F of Haug's tables, same branch structure).
pub fn barrier_option<T: Real>(spec: &BarrierSpec, m: &Bsm<T>) -> T {
    assert!(
        spec.strike > 0.0 && spec.barrier > 0.0,
        "barrier_option: positive strike and barrier required"
    );
    let s = m.spot;
    let h = spec.barrier;
    let down = spec.barrier_type.is_down();
    assert!(
        if down { s.val() > h } else { s.val() < h },
        "barrier_option: barrier already touched"
    );
    let std = m.std_dev();
    assert!(
        std.val() > 1e-12,
        "barrier_option: zero variance not supported"
    );
    let (r, q) = m.zero_rates();
    let vol = m.vol;
    let mu = (r - q) / (vol * vol) + (-0.5);
    let mu_sigma = (mu + 1.0) * std;
    let k = spec.strike;
    let reb = spec.rebate;
    let (dr, dq) = (m.df_r, m.df_q);
    let inv_std = T::c(1.0) / std;

    let ln_s_k = (s * (1.0 / k)).ln();
    let ln_s_h = (s * (1.0 / h)).ln();
    let log_hs = (s * (1.0 / h)).ln() * (-1.0); // ln(H / S)
    let ln_h2_sk = (s.ln() * (-1.0)) + (h * h / k).ln(); // ln(H^2 / (S K))
    let log_pow0 = mu * log_hs * 2.0; // ln (H/S)^(2 mu)
    let log_pow1 = log_pow0 + log_hs * 2.0; // ln (H/S)^(2 mu + 2)

    let a = |phi: f64| {
        let x1 = ln_s_k * inv_std + mu_sigma;
        (s * dq * (x1 * phi).norm_cdf() - dr * k * ((x1 - std) * phi).norm_cdf()) * phi
    };
    let b = |phi: f64| {
        let x2 = ln_s_h * inv_std + mu_sigma;
        (s * dq * (x2 * phi).norm_cdf() - dr * k * ((x2 - std) * phi).norm_cdf()) * phi
    };
    let c = |eta: f64, phi: f64| {
        let y1 = ln_h2_sk * inv_std + mu_sigma;
        let term1 = pow_n(log_pow1, y1 * eta);
        let term2 = pow_n(log_pow0, (y1 - std) * eta);
        (s * dq * term1 - dr * k * term2) * phi
    };
    let d = |eta: f64, phi: f64| {
        let y2 = log_hs * inv_std + mu_sigma;
        let term1 = pow_n(log_pow1, y2 * eta);
        let term2 = pow_n(log_pow0, (y2 - std) * eta);
        (s * dq * term1 - dr * k * term2) * phi
    };
    let e = |eta: f64| {
        if reb > 0.0 {
            let x2 = ln_s_h * inv_std + mu_sigma;
            let y2 = log_hs * inv_std + mu_sigma;
            let n1 = ((x2 - std) * eta).norm_cdf();
            let term2 = pow_n(log_pow0, (y2 - std) * eta);
            dr * (n1 - term2) * reb
        } else {
            T::c(0.0)
        }
    };
    let f = |eta: f64| {
        if reb > 0.0 {
            let lambda = (mu * mu + r * 2.0 / (vol * vol)).sqrt();
            let z = log_hs * inv_std + lambda * std;
            let term1 = pow_n((mu + lambda) * log_hs, z * eta);
            let term2 = pow_n((mu - lambda) * log_hs, (z - lambda * std * 2.0) * eta);
            (term1 + term2) * reb
        } else {
            T::c(0.0)
        }
    };

    let strike_ge = k >= h;
    use BarrierType::*;
    use OptionType::*;
    match (spec.kind, spec.barrier_type) {
        (Call, DownIn) => {
            if strike_ge {
                c(1.0, 1.0) + e(1.0)
            } else {
                a(1.0) - b(1.0) + d(1.0, 1.0) + e(1.0)
            }
        }
        (Call, UpIn) => {
            if strike_ge {
                a(1.0) + e(-1.0)
            } else {
                b(1.0) - c(-1.0, 1.0) + d(-1.0, 1.0) + e(-1.0)
            }
        }
        (Call, DownOut) => {
            if strike_ge {
                a(1.0) - c(1.0, 1.0) + f(1.0)
            } else {
                b(1.0) - d(1.0, 1.0) + f(1.0)
            }
        }
        (Call, UpOut) => {
            if strike_ge {
                f(-1.0)
            } else {
                a(1.0) - b(1.0) + c(-1.0, 1.0) - d(-1.0, 1.0) + f(-1.0)
            }
        }
        (Put, DownIn) => {
            if strike_ge {
                b(-1.0) - c(1.0, -1.0) + d(1.0, -1.0) + e(1.0)
            } else {
                a(-1.0) + e(1.0)
            }
        }
        (Put, UpIn) => {
            if strike_ge {
                a(-1.0) - b(-1.0) + d(-1.0, -1.0) + e(-1.0)
            } else {
                c(-1.0, -1.0) + e(-1.0)
            }
        }
        (Put, DownOut) => {
            if strike_ge {
                a(-1.0) - b(-1.0) + c(1.0, -1.0) - d(1.0, -1.0) + f(1.0)
            } else {
                f(1.0)
            }
        }
        (Put, UpOut) => {
            if strike_ge {
                b(-1.0) - d(-1.0, -1.0) + f(-1.0)
            } else {
                a(-1.0) - c(-1.0, -1.0) + f(-1.0)
            }
        }
    }
}

/// Payout of a digital: cash `c` if in the money, or the asset itself.
#[derive(Clone, Copy, Debug)]
pub enum DigitalPayout {
    Cash(f64),
    Asset,
}

/// European digital value per unit notional: cash-or-nothing `df_r c N(w d2)`, asset-or-nothing `S df_q N(w d1)`.
///
/// Reference: `AnalyticEuropeanEngine` with `CashOrNothingPayoff` / `AssetOrNothingPayoff`, vol taken at the
/// strike (flat smile in strike). The digital Greeks of a smile are not those of a flat vol: see
/// [`digital_from_call_spread`].
pub fn digital_option<T: Real>(
    kind: OptionType,
    payout: DigitalPayout,
    strike: f64,
    m: &Bsm<T>,
) -> T {
    let w = kind.sign();
    let std = m.std_dev();
    let fwd = m.spot * m.df_q / m.df_r;
    let d1 = (fwd * (1.0 / strike)).ln() / std + std * 0.5;
    match payout {
        DigitalPayout::Cash(c) => m.df_r * ((d1 - std) * w).norm_cdf() * c,
        DigitalPayout::Asset => m.spot * m.df_q * (d1 * w).norm_cdf(),
    }
}

/// Cash-or-nothing call (paying 1) priced as the limit of a tight call spread, `-dC/dK` by central difference,
/// so the vol smile slope enters: `C(K)` is any call pricer that looks up vol at its own strike.
///
/// Reference: none in QuantLib; the engine above prices at a flat vol(K) and the `fx_digital` case note says the
/// smile-slope part of delta and vega is not captured.
pub fn digital_from_call_spread(call_price: impl Fn(f64) -> f64, strike: f64, h: f64) -> f64 {
    -(call_price(strike + h) - call_price(strike - h)) / (2.0 * h)
}

/// Binary barrier contract: a digital payout at expiry, conditional on touching (`In`) or not touching (`Out`)
/// the barrier before expiry; the payoff of the digital must be in the money for the contract to pay.
#[derive(Clone, Copy, Debug)]
pub struct BinaryBarrierSpec {
    pub kind: OptionType,
    pub barrier_type: BarrierType,
    pub payout: DigitalPayout,
    pub strike: f64,
    pub barrier: f64,
}

/// Binary barrier, payoff at expiry. Reference: `AnalyticBinaryBarrierEngine` (`payoffAtExpiry` branch, Haug's
/// B1..B4 terms). Cash-at-hit variants are not implemented. Degenerate cases (spot beyond the barrier) are
/// rejected here; QuantLib prices them as knocked-out (zero) or as the plain digital.
pub fn binary_barrier<T: Real>(spec: &BinaryBarrierSpec, m: &Bsm<T>) -> T {
    let s = m.spot;
    let h = spec.barrier;
    let down = spec.barrier_type.is_down();
    assert!(
        if down { s.val() > h } else { s.val() < h },
        "binary_barrier: spot beyond barrier"
    );
    let std = m.std_dev();
    assert!(
        std.val() > 1e-12,
        "binary_barrier: zero variance not supported"
    );
    let var = std * std;
    let mut mu = (m.df_q / m.df_r).ln() / var + (-0.5);
    let kk = match spec.payout {
        DigitalPayout::Cash(c) => T::c(c),
        DigitalPayout::Asset => {
            mu = mu + 1.0;
            s * m.df_q / m.df_r
        }
    };
    let k = spec.strike;
    let ln_s_x = (s * (1.0 / k)).ln();
    let ln_s_h = (s * (1.0 / h)).ln();
    let ln_h_s = ln_s_h * (-1.0);
    let ln_h2_sx = (s.ln() * (-1.0)) + (h * h / k).ln();
    let h_s_2mu = (mu * ln_h_s * 2.0).exp();
    let eta = if down { 1.0 } else { -1.0 };
    let phi = spec.kind.sign();
    let ms = mu * std;
    let cum_x1 = ((ln_s_x / std + ms) * phi).norm_cdf();
    let cum_x2 = ((ln_s_h / std + ms) * phi).norm_cdf();
    let cum_y1 = ((ln_h2_sx / std + ms) * eta).norm_cdf();
    let cum_y2 = ((ln_h_s / std + ms) * eta).norm_cdf();
    let zero = T::c(0.0);
    let strike_ge = k >= h;
    use BarrierType::*;
    use OptionType::*;
    let alpha = match (spec.barrier_type, spec.kind) {
        (DownIn, Call) => {
            if strike_ge {
                h_s_2mu * cum_y1
            } else {
                cum_x1 - cum_x2 + h_s_2mu * cum_y2
            }
        }
        (DownIn, Put) => {
            if strike_ge {
                cum_x2 + h_s_2mu * (cum_y2 - cum_y1)
            } else {
                cum_x1
            }
        }
        (UpIn, Call) => {
            if strike_ge {
                cum_x1
            } else {
                cum_x2 + h_s_2mu * (cum_y2 - cum_y1)
            }
        }
        (UpIn, Put) => {
            if strike_ge {
                cum_x1 - cum_x2 + h_s_2mu * cum_y2
            } else {
                h_s_2mu * cum_y1
            }
        }
        (DownOut, Call) => {
            if strike_ge {
                cum_x1 - h_s_2mu * cum_y1
            } else {
                cum_x2 - h_s_2mu * cum_y2
            }
        }
        (DownOut, Put) => {
            if strike_ge {
                cum_x1 - cum_x2 + h_s_2mu * (cum_y1 - cum_y2)
            } else {
                zero
            }
        }
        (UpOut, Call) => {
            if strike_ge {
                zero
            } else {
                cum_x1 - cum_x2 + h_s_2mu * (cum_y1 - cum_y2)
            }
        }
        (UpOut, Put) => {
            if strike_ge {
                cum_x2 - h_s_2mu * cum_y2
            } else {
                cum_x1 - h_s_2mu * cum_y1
            }
        }
    };
    m.df_r * kk * alpha
}

/// Knock-out barrier by Crank-Nicolson finite differences in `ln S` (flat `r`, `q`, `vol`; zero rebate).
///
/// The grid places the barrier on a node (value 0 there), extends `n_sd` standard deviations on the open side with
/// the vanilla forward intrinsic as far boundary, and starts with Rannacher implicit half-steps to damp the payoff
/// kink. Knock-in follows from `vanilla - knock-out`. `f64` only; used as the internal cross-check where QuantLib
/// has no second engine. Returns the value at `s0` by linear interpolation.
#[allow(clippy::too_many_arguments)]
pub fn barrier_pde(
    kind: OptionType,
    barrier_type: BarrierType,
    s0: f64,
    strike: f64,
    barrier: f64,
    t: f64,
    r: f64,
    q: f64,
    vol: f64,
    nx: usize,
    nt: usize,
) -> f64 {
    assert!(
        !barrier_type.is_in(),
        "barrier_pde prices knock-outs; use vanilla - knock-out for knock-ins"
    );
    let down = barrier_type.is_down();
    let w = kind.sign();
    let width = 6.0 * vol * t.sqrt() + (r - q).abs() * t + 0.5;
    let xb = barrier.ln();
    let x0 = s0.ln();
    // Open end of the grid; the barrier node is index 0 (down) or nx (up).
    let far = if down {
        (x0 + width).max(strike.ln() + width)
    } else {
        (x0 - width).min(strike.ln() - width)
    };
    let dx = (far - xb) / nx as f64; // negative for up barriers
    let x: Vec<f64> = (0..=nx).map(|i| xb + dx * i as f64).collect();
    let mut v: Vec<f64> = x
        .iter()
        .map(|&xi| (w * (xi.exp() - strike)).max(0.0))
        .collect();
    let (s2, mu) = (vol * vol, r - q - 0.5 * vol * vol);
    let (lo, mid, up) = (
        0.5 * s2 / (dx * dx) - 0.5 * mu / dx,
        -s2 / (dx * dx) - r,
        0.5 * s2 / (dx * dx) + 0.5 * mu / dx,
    );
    // x[0] is the barrier node, x[nx] the open end, whatever the direction.
    let (far_idx, bar_idx) = (nx, 0);
    // Backward in time: tau = time to expiry, V_tau = L V.
    let mut tau = 0.0;
    let dt = t / nt as f64;
    let step = |v: &mut Vec<f64>, h: f64, theta: f64, tau_new: f64| {
        // (I - theta h L) v_new = (I + (1 - theta) h L) v_old with Dirichlet ends.
        let n = nx + 1;
        let (mut aa, mut bb, mut cc, mut rhs) =
            (vec![0.0; n], vec![1.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 1..n - 1 {
            aa[i] = -theta * h * lo;
            bb[i] = 1.0 - theta * h * mid;
            cc[i] = -theta * h * up;
            rhs[i] = v[i] + (1.0 - theta) * h * (lo * v[i - 1] + mid * v[i] + up * v[i + 1]);
        }
        let fwd_intrinsic = w * (s0_far(x[far_idx], q, tau_new) - strike * (-r * tau_new).exp());
        bb[far_idx] = 1.0;
        rhs[far_idx] = fwd_intrinsic.max(0.0);
        rhs[bar_idx] = 0.0;
        // Thomas algorithm.
        for i in 1..n {
            let mfac = aa[i] / bb[i - 1];
            bb[i] -= mfac * cc[i - 1];
            rhs[i] -= mfac * rhs[i - 1];
        }
        let mut sol = vec![0.0; n];
        sol[n - 1] = rhs[n - 1] / bb[n - 1];
        for i in (0..n - 1).rev() {
            sol[i] = (rhs[i] - cc[i] * sol[i + 1]) / bb[i];
        }
        *v = sol;
    };
    // Rannacher start: two implicit steps, each split in two halves.
    for _ in 0..2 {
        for _ in 0..2 {
            tau += dt / 2.0;
            step(&mut v, dt / 2.0, 1.0, tau);
        }
    }
    for _ in 2..nt {
        tau += dt;
        step(&mut v, dt, 0.5, tau);
    }
    // Interpolate at x0.
    let pos = (x0 - xb) / dx;
    let i = (pos.floor() as usize).min(nx - 1);
    let f = pos - i as f64;
    v[i] * (1.0 - f) + v[i + 1] * f
}

/// Discounted-forward leg of the far boundary: `S e^{-q tau}` at the grid point `ln S = x`.
fn s0_far(x: f64, q: f64, tau: f64) -> f64 {
    x.exp() * (-q * tau).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real::Dual;
    use crate::test_market::*;
    use crate::vanilla_options::european_option;

    /// `(type, option, strike, barrier, rebate, QuantLib npv per unit)`: `AnalyticBarrierEngine`, 1y, both strike
    /// sides of the barrier, rebate 0 and > 0 (`reviews/q3-ql-extras.py`, key `barrier`).
    const EQ_BARRIERS: &[(BarrierType, OptionType, f64, f64, f64, f64)] = &[
        (
            BarrierType::DownOut,
            OptionType::Call,
            100.0,
            85.0,
            0.0,
            8.827349355508943,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            100.0,
            85.0,
            3.0,
            10.107172060614477,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            80.0,
            85.0,
            0.0,
            18.421249402779857,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            80.0,
            85.0,
            3.0,
            19.992500036604334,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            100.0,
            85.0,
            0.0,
            0.6344807595051138,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            100.0,
            85.0,
            3.0,
            1.9143034646106483,
        ),
        (BarrierType::DownOut, OptionType::Put, 80.0, 85.0, 0.0, 0.0),
        (
            BarrierType::DownOut,
            OptionType::Put,
            80.0,
            85.0,
            3.0,
            1.5712506338244774,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            100.0,
            85.0,
            0.0,
            0.5823687030108848,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            100.0,
            85.0,
            3.0,
            2.213142053446851,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            80.0,
            85.0,
            0.0,
            5.141514294311676,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            80.0,
            85.0,
            3.0,
            6.490761999698202,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            100.0,
            85.0,
            0.0,
            6.342987253940751,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            100.0,
            85.0,
            3.0,
            7.973760604376717,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            80.0,
            85.0,
            0.0,
            1.9147248689711027,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            80.0,
            85.0,
            3.0,
            3.263972574357628,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            100.0,
            120.0,
            0.0,
            1.0157748403030564,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            100.0,
            120.0,
            3.0,
            2.163584966027397,
        ),
        (BarrierType::UpOut, OptionType::Call, 125.0, 120.0, 0.0, 0.0),
        (
            BarrierType::UpOut,
            OptionType::Call,
            125.0,
            120.0,
            3.0,
            1.0480973032121086,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            100.0,
            120.0,
            0.0,
            6.6672555192548195,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            100.0,
            120.0,
            3.0,
            7.8150656449791605,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            125.0,
            120.0,
            0.0,
            20.386465339505474,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            125.0,
            120.0,
            3.0,
            21.434562642717584,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            100.0,
            120.0,
            0.0,
            8.393943218216773,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            100.0,
            120.0,
            3.0,
            10.152201390080542,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            125.0,
            120.0,
            0.0,
            1.6670746600204005,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            125.0,
            120.0,
            3.0,
            3.521902351019695,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            100.0,
            120.0,
            0.0,
            0.3102124941910449,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            100.0,
            120.0,
            3.0,
            2.0684706660548144,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            125.0,
            120.0,
            0.0,
            2.8680952542490594,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            125.0,
            120.0,
            3.0,
            4.722922945248354,
        ),
    ];
    const FX_BARRIERS: &[(BarrierType, OptionType, f64, f64, f64, f64)] = &[
        (
            BarrierType::DownOut,
            OptionType::Call,
            1.1,
            1.0,
            0.0,
            0.046229316959130434,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            1.1,
            1.0,
            0.02,
            0.05072700610056232,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            0.95,
            1.0,
            0.0,
            0.14757024779438313,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            0.95,
            1.0,
            0.02,
            0.15272613660886464,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            1.1,
            1.0,
            0.0,
            0.007700274825049227,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            1.1,
            1.0,
            0.02,
            0.012197963966481113,
        ),
        (BarrierType::DownOut, OptionType::Put, 0.95, 1.0, 0.0, 0.0),
        (
            BarrierType::DownOut,
            OptionType::Put,
            0.95,
            1.0,
            0.02,
            0.005155888814481502,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            1.1,
            1.0,
            0.0,
            0.0005187888296161215,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            1.1,
            1.0,
            0.02,
            0.015316539260033532,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            0.95,
            1.0,
            0.0,
            0.01610931875796992,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            0.95,
            1.0,
            0.02,
            0.03026482157444801,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            1.1,
            1.0,
            0.0,
            0.020927481880648056,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            1.1,
            1.0,
            0.02,
            0.03572523231106547,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            0.95,
            1.0,
            0.0,
            0.0014408015964552032,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            0.95,
            1.0,
            0.02,
            0.015596304412933294,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            1.1,
            1.25,
            0.0,
            0.020106504512165144,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            1.1,
            1.25,
            0.02,
            0.023533364648458573,
        ),
        (BarrierType::UpOut, OptionType::Call, 1.3, 1.25, 0.0, 0.0),
        (
            BarrierType::UpOut,
            OptionType::Call,
            1.3,
            1.25,
            0.02,
            0.004684870884285746,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            1.1,
            1.25,
            0.0,
            0.02858891217485542,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            1.1,
            1.25,
            0.02,
            0.03201577231114885,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            1.3,
            1.25,
            0.0,
            0.1644768827385138,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            1.3,
            1.25,
            0.02,
            0.16916175362279953,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            1.1,
            1.25,
            0.0,
            0.026641601276581408,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            1.1,
            1.25,
            0.02,
            0.04247817411908666,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            1.3,
            1.25,
            0.0,
            0.0036214731581849513,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            1.3,
            1.25,
            0.02,
            0.01822683289414262,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            1.1,
            1.25,
            0.0,
            3.884453084186212e-05,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            1.1,
            1.25,
            0.02,
            0.015875417373347113,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            1.3,
            1.25,
            0.0,
            0.013182129167086387,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            1.3,
            1.25,
            0.02,
            0.027787488903044055,
        ),
    ];
    /// `(type, option, payout, strike, barrier, npv)`: `AnalyticBinaryBarrierEngine`, payoff at expiry, 1y.
    const EQ_BINARY: &[(BarrierType, OptionType, DigitalPayout, f64, f64, f64)] = &[
        (
            BarrierType::DownOut,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            100.0,
            85.0,
            0.4269785460477028,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            80.0,
            85.0,
            0.449749235128842,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            DigitalPayout::Asset,
            100.0,
            85.0,
            51.525203960279214,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            DigitalPayout::Asset,
            80.0,
            85.0,
            54.40118821308721,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            100.0,
            85.0,
            0.11661257076428617,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            80.0,
            85.0,
            0.0,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            DigitalPayout::Asset,
            100.0,
            85.0,
            11.026776316923506,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            DigitalPayout::Asset,
            80.0,
            85.0,
            0.0,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            100.0,
            85.0,
            0.05880044221956567,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            80.0,
            85.0,
            0.3210733218440781,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            DigitalPayout::Asset,
            100.0,
            85.0,
            6.462412924967452,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            DigitalPayout::Asset,
            80.0,
            85.0,
            30.827380041837916,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            100.0,
            85.0,
            0.3583978801207685,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            80.0,
            85.0,
            0.18996688217940308,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            DigitalPayout::Asset,
            100.0,
            85.0,
            29.496800758136096,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            DigitalPayout::Asset,
            80.0,
            85.0,
            13.282625705381145,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            100.0,
            120.0,
            0.15047673484653354,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            125.0,
            120.0,
            0.0,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            DigitalPayout::Asset,
            100.0,
            120.0,
            16.063448324956394,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            DigitalPayout::Asset,
            125.0,
            120.0,
            0.0,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            100.0,
            120.0,
            0.4356093224413892,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            125.0,
            120.0,
            0.6182758969997645,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            DigitalPayout::Asset,
            100.0,
            120.0,
            36.89367672488411,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            DigitalPayout::Asset,
            125.0,
            120.0,
            56.898021785465076,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            100.0,
            120.0,
            0.33530225342073494,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            125.0,
            120.0,
            0.1259462335518717,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            DigitalPayout::Asset,
            100.0,
            120.0,
            41.924168560290276,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            DigitalPayout::Asset,
            125.0,
            120.0,
            17.410353854004367,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            100.0,
            120.0,
            0.03940112844366547,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            125.0,
            120.0,
            0.21656730860068682,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            DigitalPayout::Asset,
            100.0,
            120.0,
            3.629900350175499,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            DigitalPayout::Asset,
            125.0,
            120.0,
            24.20281832083683,
        ),
    ];
    const FX_BINARY: &[(BarrierType, OptionType, DigitalPayout, f64, f64, f64)] = &[
        (
            BarrierType::DownOut,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            1.1,
            1.0,
            0.5241252321346093,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            0.95,
            1.0,
            0.7077751408239048,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            DigitalPayout::Asset,
            1.1,
            1.0,
            0.6227670723072007,
        ),
        (
            BarrierType::DownOut,
            OptionType::Call,
            DigitalPayout::Asset,
            0.95,
            1.0,
            0.8199566315770928,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            1.1,
            1.0,
            0.21576228938626127,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            0.95,
            1.0,
            0.0,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            DigitalPayout::Asset,
            1.1,
            1.0,
            0.22963824349983816,
        ),
        (
            BarrierType::DownOut,
            OptionType::Put,
            DigitalPayout::Asset,
            0.95,
            1.0,
            0.0,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            1.1,
            1.0,
            0.01427042665035724,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            0.95,
            1.0,
            0.21162485101122422,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            DigitalPayout::Asset,
            1.1,
            1.0,
            0.01621625814500909,
        ),
        (
            BarrierType::DownIn,
            OptionType::Call,
            DigitalPayout::Asset,
            0.95,
            1.0,
            0.21715292721863283,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            1.1,
            1.0,
            0.2066314909810954,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            0.95,
            1.0,
            0.04138944731719423,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            DigitalPayout::Asset,
            1.1,
            1.0,
            0.20636715819855686,
        ),
        (
            BarrierType::DownIn,
            OptionType::Put,
            DigitalPayout::Asset,
            0.95,
            1.0,
            0.03787917335487931,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            1.1,
            1.25,
            0.3709343970054741,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            1.2,
            1.25,
            0.043803100833734246,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            DigitalPayout::Asset,
            1.1,
            1.25,
            0.42813434121818666,
        ),
        (
            BarrierType::UpOut,
            OptionType::Call,
            DigitalPayout::Asset,
            1.2,
            1.25,
            0.05329877832055441,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            1.1,
            1.25,
            0.42089424511978824,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            1.2,
            1.25,
            0.71772323367859,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            DigitalPayout::Asset,
            1.1,
            1.25,
            0.43439475745691164,
        ),
        (
            BarrierType::UpOut,
            OptionType::Put,
            DigitalPayout::Asset,
            1.2,
            1.25,
            0.7710197450227774,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            1.1,
            1.25,
            0.16746126177949253,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            1.2,
            1.25,
            0.16203460517722196,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            DigitalPayout::Asset,
            1.1,
            1.25,
            0.2108489892340232,
        ),
        (
            BarrierType::UpIn,
            OptionType::Call,
            DigitalPayout::Asset,
            1.2,
            1.25,
            0.20754782954726966,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            1.1,
            1.25,
            0.0014995352475684228,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            1.2,
            1.25,
            0.037228499462777065,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            DigitalPayout::Asset,
            1.1,
            1.25,
            0.0016106442414834032,
        ),
        (
            BarrierType::UpIn,
            OptionType::Put,
            DigitalPayout::Asset,
            1.2,
            1.25,
            0.043122379260003556,
        ),
    ];
    /// `(option, payout, strike, npv)`: `AnalyticEuropeanEngine` with cash / asset-or-nothing payoffs, 1y.
    const EQ_DIGITAL: &[(OptionType, DigitalPayout, f64, f64)] = &[
        (
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            100.0,
            0.48577898826726806,
        ),
        (
            OptionType::Call,
            DigitalPayout::Asset,
            100.0,
            57.98761688524663,
        ),
        (
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            100.0,
            0.4750104508850551,
        ),
        (
            OptionType::Put,
            DigitalPayout::Asset,
            100.0,
            40.52357707505964,
        ),
        (
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            105.0,
            0.3973264048205968,
        ),
        (
            OptionType::Call,
            DigitalPayout::Asset,
            105.0,
            48.794868677760306,
        ),
        (
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            105.0,
            0.5634630343317264,
        ),
        (
            OptionType::Put,
            DigitalPayout::Asset,
            105.0,
            49.71632528254596,
        ),
        (
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            110.0,
            0.31446365244671803,
        ),
        (
            OptionType::Call,
            DigitalPayout::Asset,
            110.0,
            39.760601875642415,
        ),
        (
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            110.0,
            0.6463257867056051,
        ),
        (
            OptionType::Put,
            DigitalPayout::Asset,
            110.0,
            58.750592084663865,
        ),
    ];
    const FX_DIGITAL: &[(OptionType, DigitalPayout, f64, f64)] = &[
        (
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            1.1,
            0.5383956587849674,
        ),
        (
            OptionType::Call,
            DigitalPayout::Asset,
            1.1,
            0.638983330452211,
        ),
        (
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            1.1,
            0.42239378036735575,
        ),
        (
            OptionType::Put,
            DigitalPayout::Asset,
            1.1,
            0.43600540169839397,
        ),
        (
            OptionType::Call,
            DigitalPayout::Cash(1.0),
            1.15,
            0.3489222143950594,
        ),
        (
            OptionType::Call,
            DigitalPayout::Asset,
            1.15,
            0.4272266804465012,
        ),
        (
            OptionType::Put,
            DigitalPayout::Cash(1.0),
            1.15,
            0.6118672247572637,
        ),
        (
            OptionType::Put,
            DigitalPayout::Asset,
            1.15,
            0.6477620517041037,
        ),
    ];
    /// `-dC/dK` by central difference (h = 1e-4) on the QuantLib FX call price with the case smile, K = 1.10, 1y.
    const FX_DIGITAL_SMILE: f64 = 0.5174353773329532;

    #[derive(Clone, Copy)]
    enum Mkt {
        Eq,
        Fx,
    }

    /// 1y market of the cases with vol looked up at the contract strike.
    fn bsm(m: Mkt, strike: f64) -> Bsm<f64> {
        let t = t_of("2027-01-15");
        match m {
            Mkt::Eq => Bsm {
                spot: 100.0,
                t,
                df_r: usd().discount(t),
                df_q: (-0.015_f64 * t).exp(),
                vol: eq_surface().vol(t, strike),
            },
            Mkt::Fx => Bsm {
                spot: 1.1,
                t,
                df_r: usd().discount(t),
                df_q: eur().discount(t),
                vol: fx_surface().vol(t, strike),
            },
        }
    }

    #[test]
    fn barrier_options_match_quantlib_analytic_engine() {
        for (mk, table) in [(Mkt::Eq, EQ_BARRIERS), (Mkt::Fx, FX_BARRIERS)] {
            for &(bt, kind, k, h, rebate, want) in table {
                let spec = BarrierSpec {
                    kind,
                    barrier_type: bt,
                    strike: k,
                    barrier: h,
                    rebate,
                };
                let got = barrier_option(&spec, &bsm(mk, k));
                check(
                    "barrier",
                    &format!("{bt:?} {kind:?} K={k} H={h} rebate={rebate}"),
                    got,
                    want,
                    1e-9,
                );
            }
        }
    }

    /// Cases `fx_barrier` (up-out EUR call, notional 1e6) and `eq_barrier` (down-out call, multiplier 100), with the
    /// bumped Greeks reproduced by the dual number (spot +1 %, vol +1 point, central-difference tolerance).
    #[test]
    fn case_parity_and_dual_greeks() {
        for (mk, spec, scale, npv, d_spot, d_vol) in [
            (
                Mkt::Fx,
                BarrierSpec {
                    kind: OptionType::Call,
                    barrier_type: BarrierType::UpOut,
                    strike: 1.1,
                    barrier: 1.25,
                    rebate: 0.0,
                },
                1e6,
                20106.504512165146,
                882.890764161788,
                -2898.5301011017254,
            ),
            (
                Mkt::Eq,
                BarrierSpec {
                    kind: OptionType::Call,
                    barrier_type: BarrierType::DownOut,
                    strike: 100.0,
                    barrier: 85.0,
                    rebate: 0.0,
                },
                100.0,
                882.7349355508943,
                64.53319402411336,
                25.743104211731065,
            ),
        ] {
            let b = bsm(mk, spec.strike);
            check("case", "npv", barrier_option(&spec, &b) * scale, npv, 1e-9);
            let bd = Bsm::<Dual<2>> {
                spot: Dual::var(0, b.spot),
                t: b.t,
                df_r: Dual::c(b.df_r),
                df_q: Dual::c(b.df_q),
                vol: Dual::var(1, b.vol),
            };
            let p = barrier_option(&spec, &bd);
            // QuantLib's number is the central difference of a rebuild: reproduced exactly by an f64 bump ...
            let at = |ds: f64, dv: f64| {
                let bb = Bsm {
                    spot: b.spot * (1.0 + ds),
                    vol: b.vol + dv,
                    ..b
                };
                barrier_option(&spec, &bb) * scale
            };
            check(
                "case",
                "bump delta +1%",
                (at(0.01, 0.0) - at(-0.01, 0.0)) / 2.0,
                d_spot,
                1e-9,
            );
            check(
                "case",
                "bump vega +1pt",
                (at(0.0, 0.01) - at(0.0, -0.01)) / 2.0,
                d_vol,
                1e-9,
            );
            // ... and the exact dual derivative differs by that bump's O(h^2) error (about 1 % near a barrier).
            check(
                "case",
                "dual delta +1%",
                p.d[0] * b.spot * 0.01 * scale,
                d_spot,
                2e-2,
            );
            check("case", "dual vega +1pt", p.d[1] * 0.01 * scale, d_vol, 2e-2);
        }
    }

    /// Knock-in plus knock-out is the vanilla (rebate 0), and the PDE knock-out agrees with the closed form.
    #[test]
    fn in_out_parity_and_pde_cross_check() {
        for (mk, spot, k, h) in [
            (Mkt::Eq, 100.0, 100.0, 85.0),
            (Mkt::Eq, 100.0, 95.0, 120.0),
            (Mkt::Fx, 1.1, 1.1, 1.25),
            (Mkt::Fx, 1.1, 1.12, 1.0),
        ] {
            let b = bsm(mk, k);
            let down = h < spot;
            for kind in [OptionType::Call, OptionType::Put] {
                let (ko_t, ki_t) = if down {
                    (BarrierType::DownOut, BarrierType::DownIn)
                } else {
                    (BarrierType::UpOut, BarrierType::UpIn)
                };
                let mk_spec = |bt| BarrierSpec {
                    kind,
                    barrier_type: bt,
                    strike: k,
                    barrier: h,
                    rebate: 0.0,
                };
                let ko = barrier_option(&mk_spec(ko_t), &b);
                let ki = barrier_option(&mk_spec(ki_t), &b);
                let van = european_option(kind, k, b.spot, b.t, b.df_r, b.df_q, b.vol);
                check(
                    "parity",
                    &format!("{kind:?} K={k} H={h}"),
                    ko + ki,
                    van,
                    1e-12,
                );
                let (r, q) = (-b.df_r.ln() / b.t, -b.df_q.ln() / b.t);
                let pde = barrier_pde(kind, ko_t, b.spot, k, h, b.t, r, q, b.vol, 800, 400);
                // knock-outs that are worthless by construction are compared on an absolute scale
                assert!(
                    (pde - ko).abs() <= 2e-4 * van.max(1e-3 * b.spot),
                    "pde {kind:?} K={k} H={h}: pde {pde} closed form {ko}"
                );
            }
        }
    }

    #[test]
    fn digital_matches_quantlib_and_case() {
        for (mk, table) in [(Mkt::Eq, EQ_DIGITAL), (Mkt::Fx, FX_DIGITAL)] {
            for &(kind, payout, k, want) in table {
                let got = digital_option(kind, payout, k, &bsm(mk, k));
                check(
                    "digital",
                    &format!("{kind:?} {payout:?} K={k}"),
                    got,
                    want,
                    1e-9,
                );
            }
        }
        // case fx_digital: cash-or-nothing call K 1.10, notional 1e6.
        let b = bsm(Mkt::Fx, 1.1);
        let flat = digital_option(OptionType::Call, DigitalPayout::Cash(1.0), 1.1, &b);
        check("fx_digital", "npv", flat * 1e6, 538395.6587849674, 1e-9);
        // With the smile slope the same digital is -dC/dK of the call surface: not what the flat-vol engine returns.
        let call = |k: f64| {
            let bk = bsm(Mkt::Fx, k);
            european_option(OptionType::Call, k, bk.spot, bk.t, bk.df_r, bk.df_q, bk.vol)
        };
        let smile = digital_from_call_spread(call, 1.1, 1e-4);
        check(
            "fx_digital",
            "smile call-spread",
            smile,
            FX_DIGITAL_SMILE,
            1e-9,
        );
        assert!(
            (smile - flat).abs() > 0.01,
            "the smile slope must move the digital by > 1 point of notional"
        );
    }

    #[test]
    fn digital_dual_greeks_miss_the_smile_slope() {
        // Flat-vol delta of the case digital: QuantLib extra `delta_spot` = 3959276.4468 (per notional 1e6).
        let b = bsm(Mkt::Fx, 1.1);
        let bd = Bsm::<Dual<1>> {
            spot: Dual::var(0, b.spot),
            t: b.t,
            df_r: Dual::c(b.df_r),
            df_q: Dual::c(b.df_q),
            vol: Dual::c(b.vol),
        };
        let p = digital_option(OptionType::Call, DigitalPayout::Cash(1.0), 1.1, &bd);
        check("fx_digital", "delta", p.d[0] * 1e6, 3959276.446812548, 1e-9);
    }

    #[test]
    fn binary_barrier_matches_quantlib() {
        for (mk, table) in [(Mkt::Eq, EQ_BINARY), (Mkt::Fx, FX_BINARY)] {
            for &(bt, kind, payout, k, h, want) in table {
                let spec = BinaryBarrierSpec {
                    kind,
                    barrier_type: bt,
                    payout,
                    strike: k,
                    barrier: h,
                };
                let got = binary_barrier(&spec, &bsm(mk, k));
                check(
                    "binary",
                    &format!("{bt:?} {kind:?} {payout:?} K={k} H={h}"),
                    got,
                    want,
                    1e-9,
                );
            }
        }
    }

    /// Knock-in plus knock-out binary equals the European digital.
    #[test]
    fn binary_in_out_parity() {
        let b = bsm(Mkt::Eq, 100.0);
        for payout in [DigitalPayout::Cash(1.0), DigitalPayout::Asset] {
            for (ko, ki, h) in [
                (BarrierType::DownOut, BarrierType::DownIn, 85.0),
                (BarrierType::UpOut, BarrierType::UpIn, 120.0),
            ] {
                let f = |bt| {
                    binary_barrier(
                        &BinaryBarrierSpec {
                            kind: OptionType::Call,
                            barrier_type: bt,
                            payout,
                            strike: 100.0,
                            barrier: h,
                        },
                        &b,
                    )
                };
                let dg = digital_option(OptionType::Call, payout, 100.0, &b);
                check(
                    "binary parity",
                    &format!("{payout:?} H={h}"),
                    f(ko) + f(ki),
                    dg,
                    1e-12,
                );
            }
        }
    }
}
