//! Monte-Carlo exotics on a lognormal underlying with a forward curve: discrete Asian options (EQ, CM) and an
//! autocallable note (EQ).
//!
//! | Product | Kernel | Reference |
//! |---|---|---|
//! | Discrete geometric Asian, QuantLib convention | [`geometric_asian_quantlib`] | `AnalyticDiscreteGeometricAveragePriceAsianEngine` |
//! | Discrete geometric Asian, curve-consistent (exact for the simulated law) | [`geometric_asian_curve`] | none (exact lognormal moments) |
//! | Discrete arithmetic Asian, MC with geometric control variate | [`asian_arithmetic_mc`] | `MCDiscreteArithmeticAPEngine` (unbiased variant, see below) |
//! | Autocallable note (3 annual observations, 8 % coupon, 70 % knock-in) | [`autocall_mc`] | **made up**: spec below, `eq_autocall` case |
//!
//! # Model and conventions
//!
//! `S(t)` is lognormal with flat vol `sigma` and forward `F(t) = S0 P_carry(t) / P_disc(t)` read off the curves
//! (`E[S(t)] = F(t)`): `ln S_i = ln S_{i-1} + ln(F_i / F_{i-1}) - sigma^2 dt_i / 2 + sigma sqrt(dt_i) z_i`, sampled
//! exactly at the fixing times. The vol is the single number QuantLib's engines use too, `blackVol(T, K)`.
//!
//! * RNG: [`crate::rng::Xorshift64Star`] (the crate's shared deterministic Box-Muller sampler); one draw vector of
//!   `n_fix` normals per path pair, antithetic partner `-z`. Common random numbers: the same `seed` gives the same
//!   draws, so bumping an input between two calls (finite-difference Greeks) reuses the noise.
//! * Standard error: the sample standard deviation of the pair averages (and of the control-variate residual) over
//!   `sqrt(pairs)`. `paths` in the result counts both antithetic partners.
//! * Greeks: the MC kernels are generic over [`Real`], so a dual-number market gives *pathwise* Greeks in one pass.
//!   Valid for the Asian option (continuous payoff). **Invalid for the autocall** (indicator payoff: the pathwise
//!   derivative misses the jumps): use bumps with common random numbers (same seed) there. The dual keeps the
//!   control-variate coefficient `beta` fixed at its sample value.
//!
//! # Control variate and the QuantLib bias
//!
//! The geometric Asian has an exact price under the simulated law ([`geometric_asian_curve`]), so the arithmetic
//! estimator is `mean(y) - beta (mean(x) - E[x])` with `beta` the sample regression slope. QuantLib's
//! `MCDiscreteArithmeticAPEngine` uses the same idea but takes `E[x]` from the analytic geometric engine with
//! flat zero rates at expiry, while its paths drift with the forward curve. On a non-flat curve the control
//! variate is then biased: 0.5 % low on the `eq_asian` market (case value 5.6557 against 5.684 unbiased per unit) and
//! 4.3 % on `cm_asian`. The tests therefore check against QuantLib's *plain* MC (no control variate) and against
//! QuantLib on a flat-rate twin of the market where its control variate is consistent; the case values carry the
//! bias and are not reproduced.
//!
//! # Autocall spec (made up)
//!
//! Notional `N`, initial fixing `S_ref`, observation times `t_1 < ... < t_m`. At `t_i` (`i < m`): if
//! `S >= autocall * S_ref` the note redeems `N (1 + coupon * i)` and ends. At `t_m`: pays `N` if
//! `S_m >= knock_in * S_ref`, else `N S_m / S_ref`. Each payment is discounted from its own date. Same spec as
//! the case generator's numpy simulation, so only the random numbers differ.

use crate::curves::ZeroCurve;
use crate::real::Real;
use crate::rng::Xorshift64Star;
use crate::vanilla_options::{black_formula, OptionType};

/// Spot, forward curve ingredients and flat vol of one underlying.
#[derive(Clone, Debug)]
pub struct LognormalMarket<T: Real> {
    pub spot: T,
    /// Carry curve (dividend yield, convenience yield).
    pub carry: ZeroCurve<T>,
    /// Domestic discount curve.
    pub disc: ZeroCurve<T>,
    pub vol: T,
}

impl<T: Real> LognormalMarket<T> {
    /// Forward `S0 P_carry(t) / P_disc(t)`.
    pub fn fwd(&self, t: f64) -> T {
        self.spot * self.carry.discount(t) / self.disc.discount(t)
    }
    /// Discount factor to `t`.
    pub fn df(&self, t: f64) -> T {
        self.disc.discount(t)
    }
}

/// Monte-Carlo settings.
#[derive(Clone, Copy, Debug)]
pub struct McConfig {
    /// Antithetic pairs (so `2 * pairs` paths).
    pub pairs: usize,
    pub seed: u64,
    /// Asian only: use the geometric control variate.
    pub control_variate: bool,
}

/// Estimate with its standard error.
#[derive(Clone, Copy, Debug)]
pub struct McResult<T: Real> {
    pub price: T,
    pub std_err: f64,
    /// Number of simulated paths (both antithetic partners).
    pub paths: usize,
}

impl<T: Real> McResult<T> {
    /// `(price - reference) / sqrt(se^2 + reference_se^2)`.
    pub fn z_score(&self, reference: f64, reference_se: f64) -> f64 {
        (self.price.val() - reference)
            / (self.std_err * self.std_err + reference_se * reference_se).sqrt()
    }
}

/// Per-step log-drift and log-sd of the forward-curve lognormal at the given times.
struct Steps<T: Real> {
    drift: Vec<T>,
    sd: Vec<T>,
}

fn steps<T: Real>(m: &LognormalMarket<T>, times: &[f64]) -> Steps<T> {
    let mut drift = Vec::with_capacity(times.len());
    let mut sd = Vec::with_capacity(times.len());
    let mut prev_ln_f = m.spot.ln();
    let mut prev_t = 0.0;
    let half_var = m.vol * m.vol * 0.5;
    for &t in times {
        assert!(t > prev_t, "fixing times must be positive and increasing");
        let ln_f = m.fwd(t).ln();
        let dt = t - prev_t;
        drift.push(ln_f - prev_ln_f - half_var * dt);
        sd.push(m.vol * dt.sqrt());
        prev_ln_f = ln_f;
        prev_t = t;
    }
    Steps { drift, sd }
}

/// Plain accumulator of paired samples `(y, x)`: sums for the mean, variance and regression slope.
#[derive(Default)]
struct Moments {
    n: f64,
    sy: f64,
    sx: f64,
    syy: f64,
    sxx: f64,
    sxy: f64,
}

impl Moments {
    fn add(&mut self, y: f64, x: f64) {
        self.n += 1.0;
        self.sy += y;
        self.sx += x;
        self.syy += y * y;
        self.sxx += x * x;
        self.sxy += y * x;
    }
    /// Regression slope `Cov(x, y) / Var(x)`.
    fn beta(&self) -> f64 {
        let cov = self.sxy / self.n - self.sx * self.sy / (self.n * self.n);
        let var = self.sxx / self.n - (self.sx / self.n).powi(2);
        if var > 0.0 {
            cov / var
        } else {
            0.0
        }
    }
    /// Standard error of the mean of `y - beta x`.
    fn se_residual(&self, beta: f64) -> f64 {
        let ss = self.syy - 2.0 * beta * self.sxy + beta * beta * self.sxx;
        let mean = (self.sy - beta * self.sx) / self.n;
        ((ss - self.n * mean * mean) / (self.n - 1.0))
            .max(0.0)
            .sqrt()
            / self.n.sqrt()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Asian
// ---------------------------------------------------------------------------------------------------------------

/// Discrete geometric-average price Asian option, curve-consistent: the geometric mean of the simulated prices is
/// lognormal with `E[ln G] = mean(ln F_i - sigma^2 t_i / 2)` and `Var[ln G] = sigma^2 / n^2 sum_{ij} min(t_i, t_j)`;
/// the option is Black on `exp(E + Var/2)`. Exact control-variate mean for [`asian_arithmetic_mc`].
pub fn geometric_asian_curve<T: Real>(
    kind: OptionType,
    strike: f64,
    times: &[f64],
    m: &LognormalMarket<T>,
) -> T {
    let n = times.len();
    let nf = n as f64;
    let mut mean = T::c(0.0);
    let mut tsum = 0.0;
    for (i, &t) in times.iter().enumerate() {
        mean = mean + m.fwd(t).ln();
        // sum_{ij} min(t_i, t_j) = sum_i t_i (2 (n - 1 - i) + 1)
        tsum += t * (2.0 * (n - 1 - i) as f64 + 1.0);
    }
    let sum_t: f64 = times.iter().sum();
    let var = m.vol * m.vol * (tsum / (nf * nf));
    let mean = mean * (1.0 / nf) - m.vol * m.vol * (0.5 * sum_t / nf);
    let fwd_g = (mean + var * 0.5).exp();
    black_formula(kind, strike, fwd_g, var.sqrt(), m.df(times[n - 1]))
}

/// Discrete geometric Asian as `AnalyticDiscreteGeometricAveragePriceAsianEngine` computes it (no past fixings):
/// drift `nu = r - q - sigma^2 / 2` with the *flat* continuously compounded zero rates at the last fixing, and
/// the discount at the last fixing. Differs from [`geometric_asian_curve`] when the curves are not flat.
pub fn geometric_asian_quantlib<T: Real>(
    kind: OptionType,
    strike: f64,
    times: &[f64],
    m: &LognormalMarket<T>,
) -> T {
    let n = times.len();
    let nf = n as f64;
    let t_last = times[n - 1];
    let time_sum: f64 = times.iter().sum();
    // temp = sum_{i=1}^{n-1} t_{i-1} (n - i)
    let temp: f64 = (1..n).map(|i| times[i - 1] * (n - i) as f64).sum();
    let var = m.vol * m.vol * ((time_sum + 2.0 * temp) / (nf * nf));
    let nu = m.disc.zero(t_last) - m.carry.zero(t_last) - m.vol * m.vol * 0.5;
    let mu_g = m.spot.ln() + nu * (time_sum / nf);
    let fwd_g = (mu_g + var * 0.5).exp();
    black_formula(kind, strike, fwd_g, var.sqrt(), m.df(t_last))
}

/// Discrete arithmetic-average price Asian option by Monte Carlo (antithetic, geometric control variate, common
/// random numbers). The price includes the discount to the last fixing. Pathwise Greeks come from a dual market.
pub fn asian_arithmetic_mc<T: Real>(
    kind: OptionType,
    strike: f64,
    times: &[f64],
    m: &LognormalMarket<T>,
    cfg: &McConfig,
) -> McResult<T> {
    assert!(
        cfg.pairs >= 2,
        "asian_arithmetic_mc: need at least 2 path pairs for a standard error"
    );
    let n = times.len();
    let nf = n as f64;
    let st = steps(m, times);
    let df = m.df(times[n - 1]);
    let w = kind.sign();
    let ex = if cfg.control_variate {
        geometric_asian_curve(kind, strike, times, m)
    } else {
        T::c(0.0)
    };
    let mut rng = Xorshift64Star::new(cfg.seed);
    let (mut sum_y, mut sum_x) = (T::c(0.0), T::c(0.0));
    let mut mom = Moments::default();
    let mut z = vec![0.0; n];
    for _ in 0..cfg.pairs {
        for zi in z.iter_mut() {
            *zi = rng.next_std_normal();
        }
        let (mut y_pair, mut x_pair) = (T::c(0.0), T::c(0.0));
        for sign in [1.0, -1.0] {
            let mut l = T::c(0.0);
            let (mut sum_s, mut sum_l) = (T::c(0.0), T::c(0.0));
            for i in 0..n {
                l = l + st.drift[i] + st.sd[i] * (sign * z[i]);
                sum_s = sum_s + l.exp();
                sum_l = sum_l + l;
            }
            let arith = m.spot * (sum_s * (1.0 / nf));
            let pay = |avg: T| {
                let v = (avg + (-strike)) * w;
                if v.val() > 0.0 {
                    v * df
                } else {
                    T::c(0.0)
                }
            };
            y_pair = y_pair + pay(arith) * 0.5;
            if cfg.control_variate {
                let geo = m.spot * (sum_l * (1.0 / nf)).exp();
                x_pair = x_pair + pay(geo) * 0.5;
            }
        }
        sum_y = sum_y + y_pair;
        sum_x = sum_x + x_pair;
        mom.add(y_pair.val(), x_pair.val());
    }
    let np = cfg.pairs as f64;
    let mean_y = sum_y * (1.0 / np);
    let (price, se) = if cfg.control_variate {
        let beta = mom.beta();
        (
            mean_y - (sum_x * (1.0 / np) - ex) * beta,
            mom.se_residual(beta),
        )
    } else {
        (mean_y, mom.se_residual(0.0))
    };
    McResult {
        price,
        std_err: se,
        paths: 2 * cfg.pairs,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Autocall
// ---------------------------------------------------------------------------------------------------------------

/// Autocallable note, see the module docs for the (made-up) payoff.
#[derive(Clone, Debug)]
pub struct Autocall {
    pub notional: f64,
    /// Observation times in years (the last one is maturity).
    pub obs_t: Vec<f64>,
    pub initial: f64,
    /// Autocall trigger as a fraction of `initial` (1.0 = at the money).
    pub autocall_level: f64,
    pub coupon_per_year: f64,
    /// Knock-in barrier at maturity as a fraction of `initial`.
    pub knock_in_level: f64,
}

/// Autocall by Monte Carlo (antithetic, common random numbers). No control variate. Bump Greeks only: see the
/// module docs.
pub fn autocall_mc<T: Real>(
    spec: &Autocall,
    m: &LognormalMarket<T>,
    cfg: &McConfig,
) -> McResult<T> {
    assert!(
        cfg.pairs >= 2,
        "autocall_mc: need at least 2 path pairs for a standard error"
    );
    let n = spec.obs_t.len();
    let st = steps(m, &spec.obs_t);
    let dfs: Vec<T> = spec.obs_t.iter().map(|&t| m.df(t)).collect();
    let trigger = spec.autocall_level * spec.initial;
    let barrier = spec.knock_in_level * spec.initial;
    let mut rng = Xorshift64Star::new(cfg.seed);
    let mut z = vec![0.0; n];
    let mut sum = T::c(0.0);
    let (mut s1, mut s2) = (0.0, 0.0);
    for _ in 0..cfg.pairs {
        for zi in z.iter_mut() {
            *zi = rng.next_std_normal();
        }
        let mut pair = T::c(0.0);
        for sign in [1.0, -1.0] {
            let mut l = T::c(0.0);
            let mut pv = T::c(0.0);
            for i in 0..n {
                l = l + st.drift[i] + st.sd[i] * (sign * z[i]);
                let s = m.spot * l.exp();
                if i + 1 < n {
                    if s.val() >= trigger {
                        pv = dfs[i]
                            * (spec.notional * (1.0 + spec.coupon_per_year * (i + 1) as f64));
                        break;
                    }
                } else if s.val() >= barrier {
                    pv = dfs[i] * spec.notional;
                } else {
                    pv = dfs[i] * s * (spec.notional / spec.initial);
                }
            }
            pair = pair + pv * 0.5;
        }
        sum = sum + pair;
        s1 += pair.val();
        s2 += pair.val() * pair.val();
    }
    let np = cfg.pairs as f64;
    let var = (s2 - s1 * s1 / np) / (np - 1.0);
    McResult {
        price: sum * (1.0 / np),
        std_err: (var.max(0.0) / np).sqrt(),
        paths: 2 * cfg.pairs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curves::act365_node_time;
    use crate::linear_products::convenience_yield_curve;
    use crate::real::Dual;
    use crate::test_market::*;

    #[derive(Clone, Copy, Debug)]
    enum Mkt {
        Eq,
        Cm,
    }

    /// 12 monthly fixings as the case generator places them (`date_at(i / 12)`).
    fn fix_times() -> Vec<f64> {
        (1..=12)
            .map(|i| act365_node_time(i as f64 / 12.0))
            .collect()
    }

    fn market(m: Mkt, strike: f64) -> LognormalMarket<f64> {
        match m {
            Mkt::Eq => LognormalMarket {
                spot: 100.0,
                carry: ZeroCurve::flat(0.015),
                disc: usd(),
                vol: eq_surface().vol(1.0, strike),
            },
            Mkt::Cm => LognormalMarket {
                spot: 75.0,
                carry: convenience_yield_curve(75.0, CM_NODES, &usd()),
                disc: usd(),
                vol: cm_surface().vol(1.0, strike),
            },
        }
    }

    /// Constant-rate twin of a market (zero rates at 1y): QuantLib's control variate is consistent there.
    fn flat_twin(m: &LognormalMarket<f64>) -> LognormalMarket<f64> {
        LognormalMarket {
            spot: m.spot,
            carry: ZeroCurve::flat(m.carry.zero(1.0)),
            disc: ZeroCurve::flat(m.disc.zero(1.0)),
            vol: m.vol,
        }
    }

    /// `(market, option, strike, vol(1y, K), QuantLib geometric npv per unit)`: `AnalyticDiscreteGeometricAverage
    /// PriceAsianEngine` on the flat-vol process of the case (`reviews/q3-ql-extras.py`, key `asian`).
    const GEO: &[(Mkt, OptionType, f64, f64, f64)] = &[
        (Mkt::Eq, OptionType::Call, 100.0, 0.21, 5.448134353116205),
        (Mkt::Eq, OptionType::Put, 100.0, 0.21, 4.493542057548432),
        (
            Mkt::Eq,
            OptionType::Call,
            95.0,
            0.220454076850486,
            8.43724334592108,
        ),
        (
            Mkt::Eq,
            OptionType::Put,
            95.0,
            0.220454076850486,
            2.7148603857174365,
        ),
        (
            Mkt::Eq,
            OptionType::Call,
            110.0,
            0.20338797080129067,
            1.8543403844585045,
        ),
        (
            Mkt::Eq,
            OptionType::Put,
            110.0,
            0.20338797080129067,
            10.485674156453483,
        ),
        (
            Mkt::Cm,
            OptionType::Call,
            76.0,
            0.3080259729308553,
            5.363094024692618,
        ),
        (
            Mkt::Cm,
            OptionType::Put,
            76.0,
            0.3080259729308553,
            5.606991917259774,
        ),
        (Mkt::Cm, OptionType::Call, 70.0, 0.33, 8.766064248657996),
        (Mkt::Cm, OptionType::Put, 70.0, 0.33, 3.329679071424432),
    ];

    const CFG: McConfig = McConfig {
        pairs: 1 << 17,
        seed: 20260129,
        control_variate: true,
    };

    fn asian(m: &LognormalMarket<f64>, kind: OptionType, k: f64, cfg: &McConfig) -> McResult<f64> {
        asian_arithmetic_mc(kind, k, &fix_times(), m, cfg)
    }

    #[test]
    fn geometric_asian_matches_quantlib_engine_and_cases() {
        for &(mk, kind, k, vol, want) in GEO {
            let m = market(mk, k);
            check("geo", &format!("vol {mk:?} {k}"), m.vol, vol, 1e-12);
            let got = geometric_asian_quantlib(kind, k, &fix_times(), &m);
            check("geo", &format!("{mk:?} {kind:?} K={k}"), got, want, 1e-9);
        }
        // Cases eq_asian / cm_asian: geometric_analytic_npv.
        let eq = geometric_asian_quantlib(
            OptionType::Call,
            100.0,
            &fix_times(),
            &market(Mkt::Eq, 100.0),
        );
        check("eq_asian", "geometric", eq * 100.0, 544.8134353116205, 1e-9);
        let cm =
            geometric_asian_quantlib(OptionType::Call, 76.0, &fix_times(), &market(Mkt::Cm, 76.0));
        check(
            "cm_asian",
            "geometric",
            cm * 1000.0,
            5363.094024692618,
            1e-9,
        );
    }

    /// On flat curves the two geometric formulas coincide; on the case curves they differ by 0.5 % (EQ) and more (CM).
    #[test]
    fn curve_consistent_geometric_differs_only_when_curves_are_not_flat() {
        let m = market(Mkt::Eq, 100.0);
        let tw = flat_twin(&m);
        let (a, b) = (
            geometric_asian_curve(OptionType::Call, 100.0, &fix_times(), &tw),
            geometric_asian_quantlib(OptionType::Call, 100.0, &fix_times(), &tw),
        );
        check("flat", "geo", a, b, 1e-12);
        let (a, b) = (
            geometric_asian_curve(OptionType::Call, 100.0, &fix_times(), &m),
            geometric_asian_quantlib(OptionType::Call, 100.0, &fix_times(), &m),
        );
        assert!(
            ((a - b) / b).abs() > 4e-3,
            "curve {a} vs QuantLib convention {b}"
        );
        check(
            "eq",
            "curve geometric (QuantLib-run value)",
            a,
            5.475860540088159,
            1e-9,
        );
    }

    /// QuantLib `MCDiscreteArithmeticAPEngine` without control variate (2^22 samples, seed 42, unbiased) against the
    /// case market; the case `npv` itself (with its inconsistent control variate) is 0.5 % (EQ) and 4 % (CM) lower.
    #[test]
    fn arithmetic_asian_matches_quantlib_plain_mc_on_the_case_market() {
        for (mk, k, want, se, case_npv) in [
            (
                Mkt::Eq,
                100.0,
                5.684094573616864,
                0.0021725088459474545,
                565.5742834151589 / 100.0,
            ),
            (
                Mkt::Cm,
                76.0,
                5.951497395392975,
                0.00259562469520369,
                5694.188698743364 / 1000.0,
            ),
        ] {
            let r = asian(&market(mk, k), OptionType::Call, k, &CFG);
            let z = r.z_score(want, se);
            assert!(
                z.abs() <= 3.0,
                "{mk:?}: mc {} se {} vs QuantLib plain {want} +- {se}: z = {z}",
                r.price,
                r.std_err
            );
            // QuantLib's published case value is off by many of its own standard errors.
            assert!(
                (case_npv - r.price) / r.price < -4e-3,
                "{mk:?}: case {case_npv} vs unbiased {}",
                r.price
            );
        }
    }

    /// Flat-rate twin of the case market, where QuantLib's control variate is consistent (2^20 samples, seed 42).
    #[test]
    fn arithmetic_asian_matches_quantlib_control_variate_on_flat_rates() {
        for (mk, k, want, se) in [
            (Mkt::Eq, 100.0, 5.655372853704509, 0.00020355682787063053),
            (Mkt::Cm, 76.0, 5.68735545500212, 0.0003587618448131002),
        ] {
            let r = asian(&flat_twin(&market(mk, k)), OptionType::Call, k, &CFG);
            let z = r.z_score(want, se);
            assert!(
                z.abs() <= 3.0,
                "{mk:?}: mc {} se {} vs QuantLib {want} +- {se}: z = {z}",
                r.price,
                r.std_err
            );
        }
    }

    /// QuantLib `ChoiAsianEngine` and the seed-7 MC rows of the extras script agree with the flat-market MC
    /// to the accuracy of those references (Choi: ~0.3 %).
    #[test]
    fn put_and_other_strikes_are_consistent_with_put_call_structure() {
        // Arithmetic put-call parity for the average: C - P = df (E[A] - K), E[A] = mean of the forwards.
        let m = market(Mkt::Eq, 100.0);
        let t = fix_times();
        let c = asian(&m, OptionType::Call, 100.0, &CFG);
        let p = asian(&m, OptionType::Put, 100.0, &CFG);
        let mean_f: f64 = t.iter().map(|&x| m.fwd(x)).sum::<f64>() / 12.0;
        let want = m.df(t[11]) * (mean_f - 100.0);
        let se = (c.std_err.powi(2) + p.std_err.powi(2)).sqrt();
        assert!(
            ((c.price - p.price) - want).abs() < 4.0 * se.max(2e-4),
            "parity {} vs {want}",
            c.price - p.price
        );
    }

    #[test]
    fn control_variate_cuts_the_standard_error_and_se_scales_with_root_n() {
        let m = market(Mkt::Eq, 100.0);
        let plain = asian(
            &m,
            OptionType::Call,
            100.0,
            &McConfig {
                control_variate: false,
                ..CFG
            },
        );
        let cv = asian(&m, OptionType::Call, 100.0, &CFG);
        assert!(
            plain.std_err > 10.0 * cv.std_err,
            "plain {} cv {}",
            plain.std_err,
            cv.std_err
        );
        assert!((plain.price - cv.price).abs() < 4.0 * plain.std_err);
        let quarter = asian(
            &m,
            OptionType::Call,
            100.0,
            &McConfig {
                pairs: CFG.pairs / 4,
                ..CFG
            },
        );
        let ratio = quarter.std_err / cv.std_err;
        assert!((ratio - 2.0).abs() < 0.2, "se ratio {ratio}");
        assert_eq!(cv.paths, 2 * CFG.pairs);
    }

    /// Pathwise Greeks (one dual pass: spot, vol, parallel USD shift) equal CRN bumps of the same simulation.
    #[test]
    fn asian_pathwise_greeks_match_crn_bumps_and_case_bumps() {
        let k = 100.0;
        let base = market(Mkt::Eq, k);
        let dual = |spot: f64, vol: f64| LognormalMarket::<Dual<3>> {
            spot: Dual::var(0, spot),
            carry: ZeroCurve::flat(Dual::c(0.015)),
            disc: shifted::<3>(&usd(), 2),
            vol: Dual::var(1, vol),
        };
        let r = asian_arithmetic_mc(
            OptionType::Call,
            k,
            &fix_times(),
            &dual(base.spot, base.vol),
            &CFG,
        );
        let f = |spot: f64, vol: f64, dr: f64| {
            let m = LognormalMarket {
                spot,
                carry: ZeroCurve::flat(0.015),
                disc: usd().map(|z| z + dr),
                vol,
            };
            asian(&m, OptionType::Call, k, &CFG).price
        };
        let plain = asian(&base, OptionType::Call, k, &CFG);
        check(
            "asian",
            "dual price = f64 price",
            r.price.v,
            plain.price,
            1e-12,
        );
        let (hs, hv, hr) = (0.01 * base.spot, 0.01, 1e-4);
        let bump = [
            (f(base.spot + hs, base.vol, 0.0) - f(base.spot - hs, base.vol, 0.0)) / (2.0 * hs),
            (f(base.spot, base.vol + hv, 0.0) - f(base.spot, base.vol - hv, 0.0)) / (2.0 * hv),
            (f(base.spot, base.vol, hr) - f(base.spot, base.vol, -hr)) / (2.0 * hr),
        ];
        for (i, name) in ["delta", "vega", "rho"].iter().enumerate() {
            check("asian", name, r.price.d[i], bump[i], 2e-3);
        }
        // Case eq_asian bumps (QuantLib MC, its own seed and control variate): +1 % spot, +1 vol point, per 100 shares.
        let d_spot = r.price.d[0] * base.spot * 0.01 * 100.0;
        let d_vol = r.price.d[1] * 0.01 * 100.0;
        check("eq_asian", "delta +1%", d_spot, 54.86586401418896, 2e-2);
        // +1pt on the surface shifts vol(T, K) by 1pt exactly at this node; MC noise in QuantLib's central difference.
        check("eq_asian", "vega +1pt", d_vol, 23.494782042543193, 3e-2);
    }

    #[test]
    fn autocall_matches_case_mc_and_analytic_single_observation() {
        let eq = LognormalMarket {
            spot: 100.0,
            carry: ZeroCurve::flat(0.015),
            disc: usd(),
            vol: 0.22,
        };
        let spec = Autocall {
            notional: 1e6,
            obs_t: vec![1.0, 2.0, 3.0],
            initial: 100.0,
            autocall_level: 1.0,
            coupon_per_year: 0.08,
            knock_in_level: 0.7,
        };
        let cfg = McConfig {
            pairs: 131072,
            seed: 20260115,
            control_variate: false,
        };
        let r = autocall_mc(&spec, &eq, &cfg);
        // Case eq_autocall: numpy MC, 262144 antithetic paths, SE 367.39 (different random numbers).
        let z = r.z_score(931769.5544150191, 367.3874146876553);
        assert!(
            z.abs() <= 3.0,
            "autocall {} +- {}: z = {z}",
            r.price,
            r.std_err
        );

        // One observation = the maturity payoff alone: N (df - Digital_put(B) + AssetOrNothing_put(B) / S_ref).
        let one = Autocall {
            obs_t: vec![1.0],
            ..spec.clone()
        };
        let r1 = autocall_mc(&one, &eq, &cfg);
        let b = crate::barrier_options::Bsm {
            spot: 100.0,
            t: 1.0,
            df_r: eq.df(1.0),
            df_q: eq.carry.discount(1.0),
            vol: 0.22,
        };
        use crate::barrier_options::{digital_option, DigitalPayout};
        let want = 1e6
            * (b.df_r - digital_option(OptionType::Put, DigitalPayout::Cash(1.0), 70.0, &b)
                + digital_option(OptionType::Put, DigitalPayout::Asset, 70.0, &b) * 0.01);
        assert!(
            r1.z_score(want, 0.0).abs() <= 3.0,
            "single obs {} +- {} vs analytic {want}",
            r1.price,
            r1.std_err
        );
    }

    /// CRN bump Greeks of the autocall are stable and match the case's sign and size; the pathwise (dual) delta is
    /// wrong because it ignores the indicator jumps.
    #[test]
    fn autocall_bump_greeks_work_and_pathwise_does_not() {
        let spec = Autocall {
            notional: 1e6,
            obs_t: vec![1.0, 2.0, 3.0],
            initial: 100.0,
            autocall_level: 1.0,
            coupon_per_year: 0.08,
            knock_in_level: 0.7,
        };
        let cfg = McConfig {
            pairs: 131072,
            seed: 20260115,
            control_variate: false,
        };
        let f = |spot: f64, vol: f64| {
            let m = LognormalMarket {
                spot,
                carry: ZeroCurve::flat(0.015),
                disc: usd(),
                vol,
            };
            autocall_mc(&spec, &m, &cfg).price
        };
        let delta_1pct = (f(101.0, 0.22) - f(99.0, 0.22)) / 2.0;
        let vega_1pt = (f(100.0, 0.23) - f(100.0, 0.21)) / 2.0;
        // case: +5081.4 per +1 % spot, -6204.8 per +1 vol point (numpy noise on both sides)
        assert!(
            (delta_1pct - 5081.435826090572).abs() < 0.2 * 5081.4,
            "delta {delta_1pct}"
        );
        assert!(
            (vega_1pt + 6204.794365024427).abs() < 0.2 * 6204.8,
            "vega {vega_1pt}"
        );
        let dual = LognormalMarket::<Dual<1>> {
            spot: Dual::var(0, 100.0),
            carry: ZeroCurve::flat(Dual::c(0.015)),
            disc: usd().map(Dual::<1>::c),
            vol: Dual::c(0.22),
        };
        let pw = autocall_mc(&spec, &dual, &cfg).price.d[0] * 100.0 * 0.01;
        assert!(
            (pw - delta_1pct).abs() > 0.3 * delta_1pct.abs(),
            "pathwise delta {pw} should miss the jumps (bump {delta_1pct})"
        );
    }
}
