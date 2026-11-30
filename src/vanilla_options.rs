//! Vanilla options on the product-kernel layer (generic over [`Real`], so `f64` or dual-number Greeks).
//!
//! | Product | Kernel | QuantLib reference |
//! |---|---|---|
//! | FX option (Garman-Kohlhagen), EQ option, CM option | [`european_option`], [`black76`] | `AnalyticEuropeanEngine` on a `BlackScholesMertonProcess` |
//! | EQ American | [`american_crr`] | `BinomialVanillaEngine("crr")` |
//! | Swaption (Black, Bachelier) | [`Swaption`] | `BlackSwaptionEngine`, `BachelierSwaptionEngine` |
//! | Cap / floor (Black, Bachelier) | [`CapFloor`] | `BlackCapFloorEngine`, `BachelierCapFloorEngine` |
//! | Bond option (call / put on a fixed bond) | [`BondOption`] | `CallableFixedRateBond` + `BlackCallableFixedRateBondEngine` |
//! | CDS option | [`CdsOption`] | `CdsOption` + `BlackCdsOptionEngine` |
//!
//! Everything is a function of already-derived market numbers (discount factors, forwards, vols, times): date and
//! calendar work stays in the `from_dates` constructors. Vol-surface lookups live in [`crate::vol_surface`].
//! Analytic Greeks ([`bsm_greeks`]) and implied vols ([`implied_black_vol`], [`implied_bachelier_vol`]) are `f64`.

use crate::black_scholes_merton::normal_cdf;
use crate::curves::{CurvePair, HazardCurve, ZeroCurve};
use crate::daycount::{thirty360_bond, Serial};
use crate::linear_products::{time, Cds, FixedLeg, FloatLeg, Period};
use crate::real::{Real, FRAC_1_SQRT_2PI};

/// Call or put (QuantLib `Option::Type`, with `sign()` = `Integer(type)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptionType {
    Call,
    Put,
}

impl OptionType {
    /// +1 for a call, -1 for a put.
    pub fn sign(self) -> f64 {
        match self {
            Self::Call => 1.0,
            Self::Put => -1.0,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Black and Bachelier formulas
// ---------------------------------------------------------------------------------------------------------------

/// Black formula on a forward: `df * w * (F N(w d1) - K N(w d2))`, `d1 = ln(F/K)/s + s/2`, `s = vol sqrt(t)`.
///
/// Reference: `blackFormula(type, strike, forward, stdDev, discount)`; zero std dev gives the intrinsic value.
/// `strike` must be positive (use a shifted strike and forward for displaced lognormal).
pub fn black_formula<T: Real>(kind: OptionType, strike: f64, fwd: T, std_dev: T, df: T) -> T {
    assert!(strike > 0.0, "black_formula: strike must be positive");
    let w = kind.sign();
    if std_dev.val() <= 0.0 {
        return if w * (fwd.val() - strike) > 0.0 {
            df * ((fwd + (-strike)) * w)
        } else {
            T::c(0.0)
        };
    }
    let d1 = (fwd * (1.0 / strike)).ln() / std_dev + std_dev * 0.5;
    let d2 = d1 - std_dev;
    (fwd * (d1 * w).norm_cdf() - (d2 * w).norm_cdf() * strike) * w * df
}

/// Bachelier (normal) formula: `df * (w (F - K) N(d) + s phi(d))`, `d = w (F - K) / s`, `s = vol sqrt(t)`.
///
/// Reference: `bachelierBlackFormula`; zero std dev gives the intrinsic value.
pub fn bachelier_formula<T: Real>(kind: OptionType, strike: f64, fwd: T, std_dev: T, df: T) -> T {
    let w = kind.sign();
    if std_dev.val() <= 0.0 {
        return if w * (fwd.val() - strike) > 0.0 {
            df * ((fwd + (-strike)) * w)
        } else {
            T::c(0.0)
        };
    }
    let d = (fwd + (-strike)) * w / std_dev;
    let pdf = (d * d * (-0.5)).exp() * FRAC_1_SQRT_2PI;
    ((fwd + (-strike)) * w * d.norm_cdf() + std_dev * pdf) * df
}

/// European option under Black-Scholes-Merton with discount factors to expiry (any curve shape):
/// forward `S P_q / P_r`, price `black_formula(.., vol sqrt(t), P_r)`.
///
/// FX is Garman-Kohlhagen (`P_q` = foreign curve, `spot` = domestic per foreign), EQ takes the dividend curve, CM the
/// implied convenience-yield curve. Reference: `AnalyticEuropeanEngine`. Multiply by notional / multiplier outside.
pub fn european_option<T: Real>(
    kind: OptionType,
    strike: f64,
    spot: T,
    t: T,
    df_r: T,
    df_q: T,
    vol: T,
) -> T {
    black_formula(kind, strike, spot * df_q / df_r, vol * t.sqrt(), df_r)
}

/// [`european_option`] from continuously compounded zero rates `r`, `q` at expiry (flat-rate form of the Greeks).
pub fn european_option_zero<T: Real>(
    kind: OptionType,
    strike: f64,
    spot: T,
    t: T,
    r: T,
    q: T,
    vol: T,
) -> T {
    european_option(
        kind,
        strike,
        spot,
        t,
        (-(r * t)).exp(),
        (-(q * t)).exp(),
        vol,
    )
}

/// Option on a forward or future (Black-76): `df * black(F, K, vol sqrt(t))`.
pub fn black76<T: Real>(kind: OptionType, strike: f64, fwd: T, t: T, df: T, vol: T) -> T {
    black_formula(kind, strike, fwd, vol * t.sqrt(), df)
}

// ---------------------------------------------------------------------------------------------------------------
// Analytic Greeks and implied vol (f64)
// ---------------------------------------------------------------------------------------------------------------

/// Closed-form BSM price and Greeks per unit of option, QuantLib's `VanillaOption` conventions.
#[derive(Clone, Copy, Debug)]
pub struct BsmGreeks {
    pub price: f64,
    /// `dV/dS`.
    pub delta: f64,
    /// `d2V/dS2`.
    pub gamma: f64,
    /// `dV/dvol` per 1.00 of vol.
    pub vega: f64,
    /// `dV/dt` in calendar time per year, i.e. `-dV/dT` (`thetaPerDay` = theta / 365).
    pub theta: f64,
    /// `dV/dr` per 1.00, dividend yield held fixed.
    pub rho: f64,
    /// `dV/dq` per 1.00 (`dividendRho`).
    pub rho_q: f64,
}

/// Analytic Greeks for flat zero rates `r`, `q` to expiry (`vol > 0`, `t > 0`).
pub fn bsm_greeks(
    kind: OptionType,
    strike: f64,
    spot: f64,
    t: f64,
    r: f64,
    q: f64,
    vol: f64,
) -> BsmGreeks {
    assert!(
        vol > 0.0 && t > 0.0 && strike > 0.0 && spot > 0.0,
        "bsm_greeks: need positive vol, t, strike, spot"
    );
    let w = kind.sign();
    let (sd, dq, dr) = (vol * t.sqrt(), (-q * t).exp(), (-r * t).exp());
    let d1 = ((spot / strike).ln() + (r - q) * t) / sd + 0.5 * sd;
    let d2 = d1 - sd;
    let pdf = FRAC_1_SQRT_2PI * (-0.5 * d1 * d1).exp();
    let (n1, n2) = (normal_cdf(w * d1), normal_cdf(w * d2));
    BsmGreeks {
        price: w * (spot * dq * n1 - strike * dr * n2),
        delta: w * dq * n1,
        gamma: dq * pdf / (spot * sd),
        vega: spot * dq * pdf * t.sqrt(),
        theta: -spot * dq * pdf * vol / (2.0 * t.sqrt()) - w * r * strike * dr * n2
            + w * q * spot * dq * n1,
        rho: w * strike * t * dr * n2,
        rho_q: -w * t * spot * dq * n1,
    }
}

/// Root of a function that is increasing in `x` on `[lo, hi]`, with derivative `fp` (safeguarded Newton).
fn solve_increasing(
    f: impl Fn(f64) -> f64,
    fp: impl Fn(f64) -> f64,
    target: f64,
    (mut lo, mut hi): (f64, f64),
) -> f64 {
    let mut x = 0.5 * (lo + hi);
    for _ in 0..200 {
        let e = f(x) - target;
        if e > 0.0 {
            hi = x;
        } else {
            lo = x;
        }
        let mut nx = x - e / fp(x);
        if !(nx > lo && nx < hi) {
            nx = 0.5 * (lo + hi);
        }
        if (nx - x).abs() <= 1e-15 * nx.abs().max(1e-12) {
            return nx;
        }
        x = nx;
    }
    x
}

/// Upper bracket for a std-dev search: doubles until the model price exceeds the target.
fn bracket(price_of: impl Fn(f64) -> f64, target: f64) -> Result<(f64, f64), String> {
    let mut hi = 1.0;
    while price_of(hi) < target {
        hi *= 2.0;
        if hi > 1e6 {
            return Err("implied vol: price above any attainable model value".into());
        }
    }
    Ok((0.0, hi))
}

/// Black implied vol of a discounted `price` (QuantLib `blackFormulaImpliedStdDev`, divided by `sqrt(t)`).
pub fn implied_black_vol(
    kind: OptionType,
    strike: f64,
    fwd: f64,
    t: f64,
    df: f64,
    price: f64,
) -> Result<f64, String> {
    let w = kind.sign();
    let p = price / df;
    let intrinsic = (w * (fwd - strike)).max(0.0);
    let upper = if kind == OptionType::Call {
        fwd
    } else {
        strike
    };
    if !(p > intrinsic && p < upper) {
        return Err("implied vol: price outside (intrinsic, upper bound)".into());
    }
    let model = |s: f64| black_formula(kind, strike, fwd, s, 1.0);
    let vega = |s: f64| {
        let d1 = (fwd / strike).ln() / s + 0.5 * s;
        fwd * FRAC_1_SQRT_2PI * (-0.5 * d1 * d1).exp()
    };
    let bounds = bracket(model, p)?;
    Ok(solve_increasing(model, vega, p, bounds) / t.sqrt())
}

/// Bachelier implied normal vol of a discounted `price`.
pub fn implied_bachelier_vol(
    kind: OptionType,
    strike: f64,
    fwd: f64,
    t: f64,
    df: f64,
    price: f64,
) -> Result<f64, String> {
    let p = price / df;
    if p <= (kind.sign() * (fwd - strike)).max(0.0) {
        return Err("implied vol: price at or below intrinsic".into());
    }
    let model = |s: f64| bachelier_formula(kind, strike, fwd, s, 1.0);
    let vega = |s: f64| {
        let d = (fwd - strike) / s;
        FRAC_1_SQRT_2PI * (-0.5 * d * d).exp()
    };
    // the normal std dev scales with the forward / strike gap, so bracket relative to it
    let scale = (fwd - strike).abs().max(1e-4 * strike.abs().max(1e-4));
    let bounds = bracket(|s| model(s * scale), p).map(|(l, h)| (l * scale, h * scale))?;
    Ok(solve_increasing(model, vega, p, bounds) / t.sqrt())
}

// ---------------------------------------------------------------------------------------------------------------
// American option on a CRR tree
// ---------------------------------------------------------------------------------------------------------------

/// American option on QuantLib's equal-jumps CRR lattice (`dx = vol sqrt(dt)`, `p_u = 1/2 + (r - q - vol^2/2) dt / (2 dx)`,
/// discount `exp(-r dt)`, exercise at every node including `t = 0`).
///
/// `r`, `q` are the zero rates to expiry and `vol` the surface vol at (expiry, strike), exactly what
/// `BinomialVanillaEngine` freezes into its flat process. The generic helpers in `option_utils` carry no
/// dividend yield, hence this lattice. `f64` only: Greeks are bumps.
#[allow(clippy::too_many_arguments)]
pub fn american_crr(
    kind: OptionType,
    strike: f64,
    spot: f64,
    t: f64,
    r: f64,
    q: f64,
    vol: f64,
    steps: usize,
) -> f64 {
    assert!(
        steps > 0 && vol > 0.0 && t > 0.0,
        "american_crr: need steps, vol, t > 0"
    );
    let w = kind.sign();
    let dt = t / steps as f64;
    let dx = vol * dt.sqrt();
    let pu = 0.5 + 0.5 * (r - q - 0.5 * vol * vol) * dt / dx;
    assert!(
        (0.0..=1.0).contains(&pu),
        "american_crr: probability {pu} outside [0, 1], use more steps"
    );
    let disc = (-r * dt).exp();
    let node = |i: usize, j: usize| spot * ((2.0 * j as f64 - i as f64) * dx).exp();
    let mut v: Vec<f64> = (0..=steps)
        .map(|j| (w * (node(steps, j) - strike)).max(0.0))
        .collect();
    for i in (0..steps).rev() {
        for j in 0..=i {
            let cont = disc * (pu * v[j + 1] + (1.0 - pu) * v[j]);
            v[j] = cont.max(w * (node(i, j) - strike));
        }
    }
    v[0]
}

// ---------------------------------------------------------------------------------------------------------------
// Swaption
// ---------------------------------------------------------------------------------------------------------------

/// European swaption, physical settlement, on a vanilla fixed-vs-float swap starting at or after expiry.
///
/// Reference: `Swaption` with `BlackSwaptionEngine` / `BachelierSwaptionEngine`. Value = annuity x Black-style
/// formula on the fair swap rate, the annuity being the fixed-leg BPS discounted on `disc`.
#[derive(Clone, Debug)]
pub struct Swaption {
    pub notional: f64,
    pub strike: f64,
    /// +1 payer (pay fixed), -1 receiver.
    pub side: f64,
    /// Act/365F time to expiry.
    pub expiry_t: f64,
    pub fixed: FixedLeg,
    pub float: FloatLeg,
}

impl Swaption {
    fn kind(&self) -> OptionType {
        if self.side > 0.0 {
            OptionType::Call
        } else {
            OptionType::Put
        }
    }

    /// `N * sum(tau_i P(pay_i))` (`|fixedLegBPS| / 1bp`).
    pub fn annuity<T: Real>(&self, c: &CurvePair<T>) -> T {
        self.fixed.annuity(c) * self.notional
    }

    /// Fair (ATM) swap rate: float leg PV over annuity (`VanillaSwap::fairRate`).
    pub fn forward_rate<T: Real>(&self, c: &CurvePair<T>) -> T {
        self.float.pv(self.notional, c) / self.annuity(c)
    }

    /// Normal-vol (Bachelier) value; `normal_vol` is absolute, e.g. 0.0084.
    pub fn npv_bachelier<T: Real>(&self, c: &CurvePair<T>, normal_vol: T) -> T {
        let std_dev = normal_vol * self.expiry_t.sqrt();
        bachelier_formula(
            self.kind(),
            self.strike,
            self.forward_rate(c),
            std_dev,
            self.annuity(c),
        )
    }

    /// Shifted-lognormal Black value (`shift = 0` for plain Black).
    pub fn npv_black<T: Real>(&self, c: &CurvePair<T>, vol: T, shift: f64) -> T {
        let std_dev = vol * self.expiry_t.sqrt();
        black_formula(
            self.kind(),
            self.strike + shift,
            self.forward_rate(c) + shift,
            std_dev,
            self.annuity(c),
        )
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Cap / floor
// ---------------------------------------------------------------------------------------------------------------

/// Cap or floor on an Ibor leg: a strip of caplets / floorlets, no gearing or spread.
///
/// Reference: `Cap` / `Floor` with `BlackCapFloorEngine` / `BachelierCapFloorEngine` and a flat vol. Each caplet is
/// `N tau P(end) * formula(strike, forward, vol sqrt(t_fix))`; a fixing on or before the valuation date has zero
/// std dev (intrinsic on the forward, or on the known fixing if one is supplied).
#[derive(Clone, Debug)]
pub struct CapFloor {
    pub kind: OptionType,
    pub notional: f64,
    pub strike: f64,
    /// Accrual rows; `end_t` is the discounting time (QuantLib discounts at the accrual end).
    pub leg: FloatLeg,
    /// Act/365F time to each fixing date (<= 0 once fixed).
    pub fix_t: Vec<f64>,
}

impl CapFloor {
    /// `fixings[i]` is the fixing date of `periods[i]`; rows with `end <= as_of` are dropped. `known_rate(start)` gives
    /// an already-set fixing.
    #[allow(clippy::too_many_arguments)]
    pub fn from_dates(
        as_of: Serial,
        periods: &[Period],
        fixings: &[Serial],
        dc: fn(Serial, Serial) -> f64,
        kind: OptionType,
        notional: f64,
        strike: f64,
        known_rate: &dyn Fn(Serial) -> Option<f64>,
    ) -> Self {
        assert_eq!(periods.len(), fixings.len(), "one fixing date per period");
        let live: Vec<(Period, Serial)> = periods
            .iter()
            .copied()
            .zip(fixings.iter().copied())
            .filter(|(p, _)| p.2 > as_of)
            .collect();
        let rows: Vec<Period> = live.iter().map(|(p, _)| *p).collect();
        Self {
            kind,
            notional,
            strike,
            leg: FloatLeg::from_dates(as_of, &rows, dc, 1.0, 0.0, known_rate),
            fix_t: live.iter().map(|(_, f)| time(as_of, *f)).collect(),
        }
    }

    /// Per-caplet values given a pricing closure `(forward, std_dev_scale, discounted_accrual) -> value`.
    fn caplets<T: Real>(&self, c: &CurvePair<T>, f: impl Fn(T, f64, T) -> T) -> Vec<T> {
        (0..self.leg.end_t.len())
            .map(|i| {
                let (s, e, tau) = (self.leg.start_t[i], self.leg.end_t[i], self.leg.tau[i]);
                let fwd = self.leg.known[i].map_or_else(|| c.forward(s, e, tau), T::c);
                let sqrt_t = if self.fix_t[i] > 0.0 {
                    self.fix_t[i].sqrt()
                } else {
                    0.0
                };
                f(fwd, sqrt_t, c.df(e) * (self.notional * tau))
            })
            .collect()
    }

    /// Caplet values under a flat normal vol.
    pub fn caplets_bachelier<T: Real>(&self, c: &CurvePair<T>, normal_vol: T) -> Vec<T> {
        self.caplets(c, |fwd, sq, da| {
            bachelier_formula(self.kind, self.strike, fwd, normal_vol * sq, da)
        })
    }

    /// Caplet values under a flat (shifted) lognormal vol.
    pub fn caplets_black<T: Real>(&self, c: &CurvePair<T>, vol: T, shift: f64) -> Vec<T> {
        self.caplets(c, |fwd, sq, da| {
            black_formula(self.kind, self.strike + shift, fwd + shift, vol * sq, da)
        })
    }

    pub fn npv_bachelier<T: Real>(&self, c: &CurvePair<T>, normal_vol: T) -> T {
        sum(self.caplets_bachelier(c, normal_vol))
    }

    pub fn npv_black<T: Real>(&self, c: &CurvePair<T>, vol: T, shift: f64) -> T {
        sum(self.caplets_black(c, vol, shift))
    }
}

fn sum<T: Real>(v: Vec<T>) -> T {
    v.into_iter().fold(T::c(0.0), |a, x| a + x)
}

// ---------------------------------------------------------------------------------------------------------------
// Bond option
// ---------------------------------------------------------------------------------------------------------------

/// European call or put on a fixed-rate bond, priced like QuantLib's Black callable-bond engine.
///
/// The option is Black on the forward cash price with a *price* vol converted from the flat forward-yield vol as
/// `yield_vol * modified_duration * forward_yield` (semi-annual compounded yield and duration of the cash flows after
/// exercise, QuantLib's step-wise discounting). The strike is a cash amount: `price * face / 100`, plus the coupon accrued
/// at exercise when the price is quoted clean (`CallableFixedRateBond::setupArguments` converts it, 1.44 included).
/// A callable bond is the plain bond minus the call; a putable bond adds the put ([`Self::bond_npv`]).
#[derive(Clone, Debug)]
pub struct BondOption {
    pub kind: OptionType,
    pub cash_strike: f64,
    /// Compounding periods per year of the yield used for the vol conversion.
    pub frequency: f64,
    /// Act/365F time to the exercise date (discounting and vol time).
    pub exercise_t: f64,
    pub settle_t: f64,
    /// `(pay_t, amount)` of every cash flow after the valuation date.
    flows: Vec<(f64, f64)>,
    /// Cash flows after the settlement date.
    settle_flows: Vec<(f64, f64)>,
    /// Coupons paid between settlement and exercise (the redemption is excluded).
    income: Vec<(f64, f64)>,
    /// Cash flows after exercise: `(pay_t, amount, cumulative 30/360 step-wise discount time)`.
    fwd_flows: Vec<(f64, f64, f64)>,
}

impl BondOption {
    /// `periods` is the full coupon table `(accrual start, accrual end, payment)`; coupons accrue 30/360 (bond basis).
    /// The redemption (`redemption` per 100 of face) pays on `redemption_date`, like the last coupon.
    #[allow(clippy::too_many_arguments)]
    pub fn from_dates(
        as_of: Serial,
        settle: Serial,
        exercise: Serial,
        kind: OptionType,
        face: f64,
        coupon: f64,
        redemption: f64,
        periods: &[Period],
        redemption_date: Serial,
        strike_price: f64,
        clean_strike: bool,
        frequency: f64,
    ) -> Self {
        // coupon accrued at exercise (30/360) from the first coupon still unpaid on that date
        let accrued = periods
            .iter()
            .find(|p| p.2 > exercise)
            .map_or(0.0, |&(s, _, _)| {
                face * coupon * thirty360_bond(s, exercise)
            });
        let mut o = Self {
            kind,
            cash_strike: strike_price * face / 100.0 + if clean_strike { accrued } else { 0.0 },
            frequency,
            exercise_t: time(as_of, exercise),
            settle_t: time(as_of, settle),
            flows: vec![],
            settle_flows: vec![],
            income: vec![],
            fwd_flows: vec![],
        };
        let mut cum = 0.0;
        let mut last = exercise;
        for &(s, e, p) in periods {
            let amount = face * coupon * thirty360_bond(s, e);
            o.push(as_of, settle, exercise, p, amount, true);
            if p > exercise {
                // QuantLib `getStepwiseDiscountTime`: the first period after exercise is the remainder of its accrual
                cum += if last != s {
                    thirty360_bond(s, p) - thirty360_bond(s, last)
                } else {
                    thirty360_bond(last, p)
                };
                o.fwd_flows.push((time(as_of, p), amount, cum));
                last = p;
            }
        }
        let amount = face * redemption / 100.0;
        o.push(as_of, settle, exercise, redemption_date, amount, false);
        cum += thirty360_bond(last, redemption_date);
        o.fwd_flows
            .push((time(as_of, redemption_date), amount, cum));
        o
    }

    fn push(
        &mut self,
        as_of: Serial,
        settle: Serial,
        exercise: Serial,
        pay: Serial,
        amount: f64,
        coupon: bool,
    ) {
        let row = (time(as_of, pay), amount);
        if pay > as_of {
            self.flows.push(row);
        }
        if pay > settle {
            self.settle_flows.push(row);
            if coupon && pay <= exercise {
                self.income.push(row);
            }
        }
    }

    fn pv<T: Real>(flows: &[(f64, f64)], disc: &ZeroCurve<T>) -> T {
        flows
            .iter()
            .fold(T::c(0.0), |a, &(t, x)| a + disc.discount(t) * x)
    }

    /// Plain bond NPV at the valuation date (`DiscountingBondEngine`).
    pub fn plain_npv<T: Real>(&self, disc: &ZeroCurve<T>) -> T {
        Self::pv(&self.flows, disc)
    }

    /// Price `sum amount_i (1 + y/f)^(-f a_i)` and `-dP/dy` at yield `y` (plain `f64`).
    fn yield_fn(&self, y: f64) -> (f64, f64) {
        let f = self.frequency;
        self.fwd_flows
            .iter()
            .fold((0.0, 0.0), |(p, d), &(_, amt, a)| {
                let g = (1.0 + y / f).powf(-f * a);
                (p + amt * g, d + amt * a * g / (1.0 + y / f))
            })
    }

    /// Forward yield and modified duration of the cash flows after exercise for forward NPV `fwd_npv`.
    ///
    /// The yield is solved in `f64`, then one Newton step in `T` arithmetic carries its derivative (implicit function).
    fn forward_yield_duration<T: Real>(&self, fwd_npv: T) -> (T, T) {
        let f = self.frequency;
        let y0 = solve_increasing(
            |y| -self.yield_fn(y).0,
            |y| self.yield_fn(y).1,
            -fwd_npv.val(),
            (-0.5, 5.0),
        );
        let (p0, dp0) = self.yield_fn(y0);
        let y = (fwd_npv + (-p0)) * (-1.0 / dp0) + y0; // dP/dy = -dp0
        let ln1 = (y * (1.0 / f) + 1.0).ln();
        let (mut p, mut d) = (T::c(0.0), T::c(0.0));
        for &(_, amt, a) in &self.fwd_flows {
            p = p + (ln1 * (-f * a)).exp() * amt;
            d = d + (ln1 * (-(f * a + 1.0))).exp() * (amt * a);
        }
        (y, d / p)
    }

    /// Value of the option today: `DF(exercise) * black(forward cash price, cash strike, price vol sqrt(t))`.
    pub fn price<T: Real>(&self, disc: &ZeroCurve<T>, yield_vol: T) -> T {
        let df_settle = disc.discount(self.settle_t);
        let df_ex = disc.discount(self.exercise_t);
        let value_at_settle = Self::pv(&self.settle_flows, disc) / df_settle;
        let income = Self::pv(&self.income, disc) / df_settle;
        let fwd_cash = (value_at_settle - income) / df_ex;
        let fwd_npv = self
            .fwd_flows
            .iter()
            .fold(T::c(0.0), |a, &(t, x, _)| a + disc.discount(t) * x)
            / df_ex;
        let (y, dur) = self.forward_yield_duration(fwd_npv);
        let price_vol = yield_vol * dur * y;
        black_formula(
            self.kind,
            self.cash_strike,
            fwd_cash,
            price_vol * self.exercise_t.sqrt(),
            T::c(1.0),
        ) * df_ex
    }

    /// Bond with the embedded option: a call is sold by the holder (`npv - call`), a put bought (`npv + put`).
    pub fn bond_npv<T: Real>(&self, disc: &ZeroCurve<T>, yield_vol: T) -> T {
        let opt = self.price(disc, yield_vol);
        match self.kind {
            OptionType::Call => self.plain_npv(disc) - opt,
            OptionType::Put => self.plain_npv(disc) + opt,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// CDS option
// ---------------------------------------------------------------------------------------------------------------

/// European option on a forward-starting CDS (payer = protection buyer = call on the spread), Black on the forward
/// spread with the risky annuity as numeraire. Reference: `CdsOption` + `BlackCdsOptionEngine`.
///
/// The underlying `cds` must start after `expiry_t`. A non-knock-out payer also receives the front-end protection
/// `N (1 - R) P(default by expiry) P(expiry)`.
#[derive(Clone, Debug)]
pub struct CdsOption {
    pub cds: Cds,
    pub expiry_t: f64,
    pub knocks_out: bool,
}

impl CdsOption {
    /// `|coupon leg NPV| / spread`: PV01-style annuity including notional.
    pub fn risky_annuity<T: Real>(&self, hazard: &HazardCurve<T>, disc: &ZeroCurve<T>) -> T {
        let (coupon, _, _) = self.cds.legs(hazard, disc);
        let a = if coupon.val() < 0.0 { -coupon } else { coupon };
        a * (1.0 / self.cds.spread)
    }

    /// `spread_vol` is the flat Black vol of the forward spread.
    pub fn npv<T: Real>(&self, hazard: &HazardCurve<T>, disc: &ZeroCurve<T>, spread_vol: T) -> T {
        let buyer = self.cds.side > 0.0;
        let kind = if buyer {
            OptionType::Call
        } else {
            OptionType::Put
        };
        let std_dev = spread_vol * self.expiry_t.sqrt();
        let mut v = black_formula(
            kind,
            self.cds.spread,
            self.cds.fair_spread(hazard, disc),
            std_dev,
            self.risky_annuity(hazard, disc),
        );
        if buyer && !self.knocks_out {
            let default_prob = -hazard.survival(self.expiry_t) + 1.0;
            v = v + default_prob
                * disc.discount(self.expiry_t)
                * (self.cds.notional * (1.0 - self.cds.recovery));
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curves::act365_node_time;
    use crate::daycount::{act360, parse_iso};
    use crate::linear_products::convenience_yield_curve;
    use crate::real::Dual;
    use crate::vol_surface::BlackVarianceSurface;

    const ASOF: Serial = 46037; // 2026-01-15
    const BP: f64 = 1e-4;
    /// QuantLib's bumped Greeks are central differences, so they differ from the exact derivative by their O(h^2)
    /// error: ~5e-4 relative for a 1 % spot / 1 vol-point bump, ~1e-5 for a 1 bp rate bump.
    const BUMP_1PCT_TOL: f64 = 2e-3;
    const BUMP_1BP_TOL: f64 = 3e-5;

    const USD_OIS: &[(f64, f64)] = &[
        (0.0, 0.043),
        (0.08333333333333333, 0.043),
        (0.25, 0.0425),
        (0.5, 0.0415),
        (1.0, 0.04),
        (2.0, 0.039),
        (3.0, 0.0392),
        (5.0, 0.04),
        (7.0, 0.041),
        (10.0, 0.042),
        (20.0, 0.043),
        (30.0, 0.0425),
    ];
    /// `USD_OIS + 30 bp` (the 3M projection curve of the reference market).
    fn usd_3m() -> ZeroCurve<f64> {
        ZeroCurve::new(
            USD_OIS.iter().map(|n| act365_node_time(n.0)).collect(),
            USD_OIS.iter().map(|n| n.1 + 0.003).collect(),
        )
    }
    fn usd() -> ZeroCurve<f64> {
        ZeroCurve::from_year_nodes(USD_OIS)
    }
    fn eur() -> ZeroCurve<f64> {
        ZeroCurve::from_year_nodes(&[
            (0.0, 0.0225),
            (0.08333333333333333, 0.0225),
            (0.25, 0.0225),
            (0.5, 0.0228),
            (1.0, 0.023),
            (2.0, 0.0235),
            (3.0, 0.024),
            (5.0, 0.025),
            (7.0, 0.026),
            (10.0, 0.027),
            (20.0, 0.0275),
            (30.0, 0.027),
        ])
    }
    const CM_NODES: &[(f64, f64)] = &[
        (0.0, 75.0),
        (0.08333333333333333, 75.4),
        (0.25, 76.2),
        (0.5, 77.0),
        (1.0, 77.5),
        (2.0, 76.5),
    ];

    fn d(s: &str) -> Serial {
        parse_iso(s).unwrap()
    }
    fn periods(dates: &[&str]) -> Vec<Period> {
        dates
            .windows(2)
            .map(|w| (d(w[0]), d(w[1]), d(w[1])))
            .collect()
    }
    /// Act/365F time of a date from the valuation date, as QuantLib's `timeFromReference`.
    fn t_of(s: &str) -> f64 {
        time(ASOF, d(s))
    }
    fn check(case: &str, what: &str, got: f64, want: f64, tol: f64) {
        let e = (got - want).abs() / want.abs().max(1e-300);
        assert!(
            e <= tol,
            "{case} {what}: got {got}, want {want}, rel err {e:e} > {tol:e}"
        );
    }
    fn shifted<const N: usize>(c: &ZeroCurve<f64>, slot: usize) -> ZeroCurve<Dual<N>> {
        let s = Dual::<N>::var(slot, 0.0);
        c.map(|z| Dual::<N>::c(z) + s)
    }
    /// `[strike][expiry]` market grids -> a surface.
    fn surface(
        expiries: &[f64],
        strikes: &[f64],
        by_strike: &[&[f64]],
    ) -> BlackVarianceSurface<f64> {
        let grid = (0..expiries.len())
            .map(|j| by_strike.iter().map(|r| r[j]).collect())
            .collect();
        BlackVarianceSurface::from_year_nodes(expiries, strikes.to_vec(), grid)
    }
    fn fx_surface() -> BlackVarianceSurface<f64> {
        surface(
            &[1.0 / 12.0, 0.25, 0.5, 1.0, 2.0],
            &[1.0, 1.05, 1.1, 1.15, 1.2],
            &[
                &[0.095, 0.092, 0.09, 0.089, 0.088],
                &[0.09, 0.087, 0.085, 0.085, 0.086],
                &[0.092, 0.088, 0.086, 0.087, 0.089],
                &[0.095, 0.091, 0.089, 0.09, 0.093],
                &[0.098, 0.094, 0.092, 0.094, 0.098],
            ],
        )
    }
    fn eq_surface() -> BlackVarianceSurface<f64> {
        surface(
            &[0.25, 0.5, 1.0, 2.0],
            &[70.0, 85.0, 100.0, 115.0, 130.0],
            &[
                &[0.3, 0.29, 0.28, 0.27],
                &[0.25, 0.245, 0.24, 0.235],
                &[0.21, 0.21, 0.21, 0.21],
                &[0.19, 0.195, 0.2, 0.205],
                &[0.18, 0.185, 0.19, 0.2],
            ],
        )
    }
    fn cm_surface() -> BlackVarianceSurface<f64> {
        surface(
            &[0.25, 0.5, 1.0, 2.0],
            &[60.0, 70.0, 75.0, 80.0, 90.0],
            &[
                &[0.4, 0.38, 0.36, 0.34],
                &[0.35, 0.34, 0.33, 0.32],
                &[0.32, 0.32, 0.31, 0.3],
                &[0.31, 0.31, 0.3, 0.295],
                &[0.32, 0.32, 0.31, 0.3],
            ],
        )
    }

    /// One BSM market: spot, rate curves at expiry (flat-rate zeros for the Greeks), vol at (t, K).
    struct Bsm {
        spot: f64,
        t: f64,
        strike: f64,
        r: f64,
        q: f64,
        vol: f64,
    }

    fn fx_case(strike: f64, expiry: &str) -> Bsm {
        let t = t_of(expiry);
        Bsm {
            spot: 1.1,
            t,
            strike,
            r: usd().zero(t),
            q: eur().zero(t),
            vol: fx_surface().vol(t, strike),
        }
    }
    fn eq_case(strike: f64, expiry: &str) -> Bsm {
        let t = t_of(expiry);
        Bsm {
            spot: 100.0,
            t,
            strike,
            r: usd().zero(t),
            q: 0.015,
            vol: eq_surface().vol(t, strike),
        }
    }
    fn cm_case(strike: f64, expiry: &str) -> Bsm {
        let t = t_of(expiry);
        let q = convenience_yield_curve(75.0, CM_NODES, &usd());
        Bsm {
            spot: 75.0,
            t,
            strike,
            r: usd().zero(t),
            q: q.zero(t),
            vol: cm_surface().vol(t, strike),
        }
    }

    /// QuantLib `VanillaOption` per unit (`reviews/q2-ql-extras.py`): price, delta, gamma, vega, theta, rho, rho_q.
    const FX_CALL: [f64; 7] = [
        0.0467481057887468,
        0.580893936774736,
        3.959276446812549,
        0.4167930315559572,
        -0.027123289258821928,
        0.5922352246634637,
        -0.6389833304522105,
    ];
    const FX_PUT: [f64; 7] = [
        0.038387813937588194,
        -0.4759392572715801,
        4.015776437851132,
        0.428631187925741,
        -0.008469682809482196,
        -0.561920996936326,
        0.5235331829987379,
    ];
    const EQ_CALL: [f64; 7] = [
        7.075596171597645,
        0.48794868677760295,
        0.019010013193749335,
        39.29757970856066,
        -4.9986540224778775,
        41.71927250616267,
        -48.79486867776031,
    ];
    const EQ_PUT: [f64; 7] = [
        3.4142745290444565,
        -0.30993228474862133,
        0.022379524551271544,
        24.804443134179568,
        -4.565662096814514,
        -17.156617936194525,
        15.45415776006825,
    ];
    const CM_CALL: [f64; 7] = [
        6.220831129300537,
        0.5237854534122999,
        0.024087599975039932,
        21.216663067958066,
        -8.490837493778953,
        16.48624705080876,
        -19.588140928980536,
    ];

    /// Analytic Greeks against QuantLib, and the generic pricer against the QuantLib price.
    #[test]
    fn european_options_and_analytic_greeks_match_quantlib() {
        let cases: [(&str, OptionType, Bsm, [f64; 7]); 5] = [
            (
                "fx_call",
                OptionType::Call,
                fx_case(1.10, "2027-01-15"),
                FX_CALL,
            ),
            (
                "fx_put",
                OptionType::Put,
                fx_case(1.12, "2027-01-15"),
                FX_PUT,
            ),
            (
                "eq_call",
                OptionType::Call,
                eq_case(105.0, "2027-01-15"),
                EQ_CALL,
            ),
            (
                "eq_put",
                OptionType::Put,
                eq_case(95.0, "2026-07-16"),
                EQ_PUT,
            ),
            (
                "cm_call",
                OptionType::Call,
                cm_case(78.0, "2026-07-16"),
                CM_CALL,
            ),
        ];
        for (name, kind, m, want) in cases {
            let g = bsm_greeks(kind, m.strike, m.spot, m.t, m.r, m.q, m.vol);
            let got = [g.price, g.delta, g.gamma, g.vega, g.theta, g.rho, g.rho_q];
            let labels = ["price", "delta", "gamma", "vega", "theta", "rho", "rho_q"];
            for i in 0..7 {
                check(name, labels[i], got[i], want[i], 1e-9);
            }
            // the generic pricer on zero rates and on curve discount factors agrees with the closed form
            check(
                name,
                "generic price",
                european_option_zero(kind, m.strike, m.spot, m.t, m.r, m.q, m.vol),
                want[0],
                1e-9,
            );
        }
    }

    /// Case parity (NPV and the case's bumped Greeks), the way the market-data layer would bump: spot / vol /
    /// curves are dual variables, vol a surface shift.
    #[test]
    fn fx_eq_cm_case_parity_and_dual_greeks() {
        // fx_option: 1M EUR call, K 1.10, 1y
        let (n, k, t) = (1_000_000.0, 1.10, t_of("2027-01-15"));
        let (usd_c, eur_c, fx_s) = (usd(), eur(), fx_surface());
        let npv = |spot: f64, du: f64, de: f64, dv: f64| {
            let (r, q) = (usd_c.zero(t) + du, eur_c.zero(t) + de);
            n * european_option_zero(OptionType::Call, k, spot, t, r, q, fx_s.vol(t, k) + dv)
        };
        check(
            "fx_option",
            "npv",
            npv(1.1, 0.0, 0.0, 0.0),
            46748.105788746805,
            1e-9,
        );
        // QuantLib bumps: relative spot 1%, vol +1pt, zero rates +1bp; central differences of full rebuilds
        let cd = |f: &dyn Fn(f64) -> f64, h: f64| (f(h) - f(-h)) / 2.0;
        check(
            "fx_option",
            "bump spot",
            cd(&|x| npv(1.1 * (1.0 + x), 0.0, 0.0, 0.0), 0.01),
            6386.84938272931,
            1e-9,
        );
        check(
            "fx_option",
            "bump vol",
            cd(&|x| npv(1.1, 0.0, 0.0, x), 0.01),
            4166.860359490907,
            1e-9,
        );
        check(
            "fx_option",
            "bump usd",
            cd(&|x| npv(1.1, x, 0.0, 0.0), BP),
            59.22351957395949,
            1e-9,
        );
        check(
            "fx_option",
            "bump eur",
            cd(&|x| npv(1.1, 0.0, x, 0.0), BP),
            -63.89833255598933,
            1e-9,
        );
        // dual Greeks (slots: 0 spot, 1 vol, 2 usd shift, 3 eur shift) vs the central-difference values (O(h^2) apart)
        let g = european_option_zero(
            OptionType::Call,
            k,
            Dual::<4>::var(0, 1.1),
            Dual::<4>::c(t),
            Dual::<4>::var(2, usd_c.zero(t)),
            Dual::<4>::var(3, eur_c.zero(t)),
            Dual::<4>::var(1, fx_s.vol(t, k)),
        ) * n;
        check(
            "fx_option",
            "dual spot",
            g.d[0] * 1.1 * 0.01,
            6386.84938272931,
            BUMP_1PCT_TOL,
        );
        check(
            "fx_option",
            "dual vol",
            g.d[1] * 0.01,
            4166.860359490907,
            BUMP_1PCT_TOL,
        );
        check(
            "fx_option",
            "dual usd",
            g.d[2] * BP,
            59.22351957395949,
            BUMP_1BP_TOL,
        );
        check(
            "fx_option",
            "dual eur",
            g.d[3] * BP,
            -63.89833255598933,
            BUMP_1BP_TOL,
        );

        // eq_option: x100 multiplier, K 105, 1y; flat 1.5 % dividend
        let m = eq_case(105.0, "2027-01-15");
        let eq_npv = |spot: f64, du: f64, dv: f64| {
            100.0
                * european_option_zero(
                    OptionType::Call,
                    105.0,
                    spot,
                    m.t,
                    m.r + du,
                    0.015,
                    eq_surface().map(|v| v + dv).vol(m.t, 105.0),
                )
        };
        check(
            "eq_option",
            "npv",
            eq_npv(100.0, 0.0, 0.0),
            707.5596171597646,
            1e-9,
        );
        check(
            "eq_option",
            "bump spot",
            cd(&|x| eq_npv(100.0 * (1.0 + x), 0.0, 0.0), 0.01),
            48.791882100210955,
            1e-9,
        );
        check(
            "eq_option",
            "bump vol",
            cd(&|x| eq_npv(100.0, 0.0, x), 0.01),
            39.28656328588124,
            1e-9,
        );
        check(
            "eq_option",
            "bump usd",
            cd(&|x| eq_npv(100.0, x, 0.0), BP),
            0.41719272276844777,
            1e-9,
        );

        // cm_option: Black-76 on F(T) with the case's black76 check, and the BSM / convenience-yield route
        let (size, k, t) = (1000.0, 78.0, t_of("2026-07-16"));
        let usd_c = usd();
        let q = convenience_yield_curve(75.0, CM_NODES, &usd_c);
        let cm_vol = cm_surface().vol(t, k);
        let bsm = size
            * european_option(
                OptionType::Call,
                k,
                75.0,
                t,
                usd_c.discount(t),
                q.discount(t),
                cm_vol,
            );
        check("cm_option", "npv", bsm, 6220.831129300537, 1e-9);
        let fwd = 75.0 * q.discount(t) / usd_c.discount(t);
        check(
            "cm_option",
            "black76 == bsm",
            size * black76(OptionType::Call, k, fwd, t, usd_c.discount(t), cm_vol),
            bsm,
            1e-12,
        );
        // QuantLib's own `black76_check`: vol and discount at the rounded 0.5y, forward at the expiry date
        let v05 = cm_surface().vol(0.5, k);
        check(
            "cm_option",
            "black76_check",
            size * black76(OptionType::Call, k, fwd, 0.5, usd_c.discount(0.5), v05),
            6228.493290633103,
            1e-9,
        );
    }

    /// `cm_option` case bumps: spot and every forward node scaled together, so the convenience-yield curve (which
    /// also depends on the USD curve) moves with them.
    #[test]
    fn cm_option_bump_parity() {
        let (size, k, t) = (1000.0, 78.0, t_of("2026-07-16"));
        let (usd_c, cm_s) = (usd(), cm_surface());
        let npv = |sc: f64, du: f64, dv: f64| {
            let u = usd_c.map(|z| z + du);
            let nodes: Vec<(f64, f64)> =
                CM_NODES.iter().map(|&(t, f)| (t, f * (1.0 + sc))).collect();
            let q = convenience_yield_curve(75.0 * (1.0 + sc), &nodes, &u);
            let vol = cm_s.map(|v| v + dv).vol(t, k);
            size * european_option(
                OptionType::Call,
                k,
                75.0 * (1.0 + sc),
                t,
                u.discount(t),
                q.discount(t),
                vol,
            )
        };
        let cd = |f: &dyn Fn(f64) -> f64, h: f64| (f(h) - f(-h)) / 2.0;
        check(
            "cm_option",
            "bump fwd",
            cd(&|x| npv(x, 0.0, 0.0), 0.01),
            392.81118894193014,
            1e-9,
        );
        check(
            "cm_option",
            "bump vol",
            cd(&|x| npv(0.0, 0.0, x), 0.01),
            212.13998018387974,
            1e-9,
        );
        check(
            "cm_option",
            "bump usd",
            cd(&|x| npv(0.0, x, 0.0), BP),
            -0.3101893879488671,
            1e-8,
        );
        // dual: slot 0 forward scale, 1 usd shift, 2 vol shift
        let sc = Dual::<3>::var(0, 0.0) + 1.0;
        let u = shifted::<3>(&usd_c, 1);
        let nodes: Vec<(f64, Dual<3>)> = CM_NODES.iter().map(|&(t, f)| (t, sc * f)).collect();
        let q = convenience_yield_curve(sc * 75.0, &nodes, &u);
        let vol = cm_s
            .map(|v| Dual::<3>::c(v) + Dual::<3>::var(2, 0.0))
            .vol(t, k);
        let g = european_option(
            OptionType::Call,
            k,
            sc * 75.0,
            Dual::<3>::c(t),
            u.discount(t),
            q.discount(t),
            vol,
        ) * size;
        check(
            "cm_option",
            "dual fwd",
            g.d[0] * 0.01,
            392.81118894193014,
            BUMP_1PCT_TOL,
        );
        check(
            "cm_option",
            "dual vol",
            g.d[2] * 0.01,
            212.13998018387974,
            BUMP_1PCT_TOL,
        );
        check(
            "cm_option",
            "dual usd",
            g.d[1] * BP,
            -0.3101893879488671,
            BUMP_1BP_TOL,
        );
    }

    /// Dual-number Greeks equal the analytic ones (delta, vega, rho, rho_q, theta; gamma from the dual derivative of delta).
    #[test]
    fn dual_greeks_match_analytic() {
        let m = eq_case(105.0, "2027-01-15");
        for kind in [OptionType::Call, OptionType::Put] {
            let a = bsm_greeks(kind, m.strike, m.spot, m.t, m.r, m.q, m.vol);
            // slots: 0 spot, 1 vol, 2 r, 3 q, 4 t
            let p = european_option_zero(
                kind,
                m.strike,
                Dual::<5>::var(0, m.spot),
                Dual::<5>::var(4, m.t),
                Dual::<5>::var(2, m.r),
                Dual::<5>::var(3, m.q),
                Dual::<5>::var(1, m.vol),
            );
            check("dual", "price", p.v, a.price, 1e-13);
            check("dual", "delta", p.d[0], a.delta, 1e-12);
            check("dual", "vega", p.d[1], a.vega, 1e-12);
            check("dual", "rho", p.d[2], a.rho, 1e-12);
            check("dual", "rho_q", p.d[3], a.rho_q, 1e-12);
            check("dual", "theta", -p.d[4], a.theta, 1e-12);
            // gamma: dual derivative of the analytic delta w.r.t. spot
            let w = kind.sign();
            let s = Dual::<1>::var(0, m.spot);
            let sd = m.vol * m.t.sqrt();
            let d1 = (s * (1.0 / m.strike)).ln() * (1.0 / sd) + 0.5 * sd + (m.r - m.q) * m.t / sd;
            let delta = (d1 * w).norm_cdf() * (w * (-m.q * m.t).exp());
            check("dual", "gamma", delta.d[0], a.gamma, 1e-12);
        }
    }

    #[test]
    fn implied_vol_round_trips() {
        // QuantLib prices re-inverted to the surface vols they came from
        let v = implied_black_vol(
            OptionType::Call,
            1.1,
            1.1 * eur().discount(1.0) / usd().discount(1.0),
            1.0,
            usd().discount(1.0),
            0.0467481057887468,
        )
        .unwrap();
        check("implied", "fx_option vol", v, 0.087, 1e-10);
        for (kind, k, fwd, vol, t) in [
            (OptionType::Call, 105.0, 101.0, 0.2, 1.0),
            (OptionType::Put, 80.0, 101.0, 0.35, 0.25),
            (OptionType::Put, 120.0, 101.0, 0.05, 5.0),
            (OptionType::Call, 60.0, 101.0, 0.9, 2.0),
        ] {
            let df = 0.97;
            let p = black_formula(kind, k, fwd, vol * f64::sqrt(t), df);
            check(
                "implied",
                "black",
                implied_black_vol(kind, k, fwd, t, df, p).unwrap(),
                vol,
                1e-9,
            );
        }
        for (kind, k, fwd, nvol, t) in [
            (OptionType::Call, 0.045, 0.0426, 0.0085, 1.0),
            (OptionType::Put, 0.03, 0.0426, 0.0100, 5.0),
            (OptionType::Call, 0.0426, 0.0426, 0.0070, 0.5),
        ] {
            let df = 0.95;
            let p = bachelier_formula(kind, k, fwd, nvol * f64::sqrt(t), df);
            check(
                "implied",
                "bachelier",
                implied_bachelier_vol(kind, k, fwd, t, df, p).unwrap(),
                nvol,
                1e-9,
            );
        }
        assert!(implied_black_vol(OptionType::Call, 100.0, 100.0, 1.0, 1.0, 0.0).is_err());
        assert!(implied_black_vol(OptionType::Call, 100.0, 100.0, 1.0, 1.0, 100.0).is_err());
    }

    /// `BinomialVanillaEngine("crr")` American (and European tree) values from QuantLib.
    #[test]
    fn american_crr_matches_quantlib() {
        // (kind, strike, expiry, steps, american, european tree)
        let rows = [
            (
                OptionType::Put,
                105.0,
                "2027-01-15",
                50,
                9.994293562528881,
                9.581624275105725,
            ),
            (
                OptionType::Put,
                105.0,
                "2027-01-15",
                200,
                9.995244677887861,
                9.584332738572172,
            ),
            (
                OptionType::Call,
                95.0,
                "2027-01-15",
                50,
                12.067035360195236,
                12.067035344211131,
            ),
            (
                OptionType::Call,
                95.0,
                "2027-01-15",
                200,
                12.07455037506224,
                12.074550333722112,
            ),
            (
                OptionType::Put,
                100.0,
                "2028-01-15",
                50,
                9.623756621463729,
                9.001993367438052,
            ),
            (
                OptionType::Put,
                100.0,
                "2028-01-15",
                200,
                9.644500106896539,
                9.043900494001688,
            ),
        ];
        for (kind, k, exp, steps, am, _eu) in rows {
            let m = eq_case(k, exp);
            // BinomialVanillaEngine freezes the flat vol at (expiry, spot), not at the strike
            let vol = eq_surface().vol(m.t, m.spot);
            let v = american_crr(kind, k, m.spot, m.t, m.r, m.q, vol, steps);
            check(
                "american",
                &format!("{kind:?} K{k} {exp} n{steps}"),
                v,
                am,
                1e-10,
            );
        }
        // the American put exceeds the European Black-Scholes value, the dividend-paying call too
        let m = eq_case(105.0, "2027-01-15");
        let eu = european_option_zero(OptionType::Put, 105.0, m.spot, m.t, m.r, m.q, m.vol);
        assert!(american_crr(OptionType::Put, 105.0, m.spot, m.t, m.r, m.q, m.vol, 400) > eu);
        // converges to the closed form without early exercise (call, no dividend): tree error ~ 1/steps
        let c = european_option_zero(OptionType::Call, 105.0, m.spot, m.t, m.r, 0.0, m.vol);
        let a = american_crr(OptionType::Call, 105.0, m.spot, m.t, m.r, 0.0, m.vol, 2000);
        assert!((a - c).abs() < 2e-3, "{a} vs {c}");
    }

    #[rustfmt::skip]
    const SWAPTION_FIXED: &[&str] = &[
        "2027-01-20", "2027-07-20", "2028-01-20", "2028-07-20", "2029-01-22", "2029-07-20",
        "2030-01-22", "2030-07-22", "2031-01-21", "2031-07-21", "2032-01-20",
    ];
    #[rustfmt::skip]
    const SWAPTION_FLOAT: &[&str] = &[
        "2027-01-20", "2027-04-20", "2027-07-20", "2027-10-20", "2028-01-20", "2028-04-20",
        "2028-07-20", "2028-10-20", "2029-01-22", "2029-04-20", "2029-07-20", "2029-10-22",
        "2030-01-22", "2030-04-22", "2030-07-22", "2030-10-21", "2031-01-21", "2031-04-21",
        "2031-07-21", "2031-10-20", "2032-01-20",
    ];

    fn swaption(side: f64) -> Swaption {
        Swaption {
            notional: 10_000_000.0,
            strike: 0.042,
            side,
            expiry_t: t_of("2027-01-15"),
            fixed: FixedLeg::from_dates(
                ASOF,
                &periods(SWAPTION_FIXED),
                crate::daycount::thirty360_bond,
            ),
            float: FloatLeg::from_dates(ASOF, &periods(SWAPTION_FLOAT), act360, 1.0, 0.0, &|_| {
                None
            }),
        }
    }

    #[test]
    fn swaption_black_and_bachelier_parity() {
        let c = CurvePair::new(usd(), usd_3m());
        let (payer, receiver) = (swaption(1.0), swaption(-1.0));
        check(
            "swaption",
            "annuity",
            payer.annuity(&c),
            4311.810547474975 * 1e4,
            1e-9,
        );
        check(
            "swaption",
            "atm_rate",
            payer.forward_rate(&c),
            0.04399795560125214,
            1e-9,
        );
        // case value (Bachelier, normal vol 84 bp read from the matrix at 1Y x 5Y)
        check(
            "swaption",
            "payer bachelier",
            payer.npv_bachelier(&c, 0.0084),
            191635.86479563426,
            1e-9,
        );
        check(
            "swaption",
            "receiver bachelier",
            receiver.npv_bachelier(&c, 0.0084),
            105487.8044469777,
            1e-9,
        );
        // synthetic Black cases (flat 25 % lognormal vol)
        check(
            "swaption",
            "payer black",
            payer.npv_black(&c, 0.25, 0.0),
            230667.11435731975,
            1e-9,
        );
        check(
            "swaption",
            "receiver black",
            receiver.npv_black(&c, 0.25, 0.0),
            144519.0540086632,
            1e-9,
        );
        // put-call parity: payer - receiver = annuity * (F - K)
        let parity = payer.npv_black(&c, 0.25, 0.0) - receiver.npv_black(&c, 0.25, 0.0);
        check(
            "swaption",
            "parity",
            parity,
            payer.annuity(&c) * (payer.forward_rate(&c) - 0.042),
            1e-12,
        );

        // case bumped Greeks as duals: slot 0 discount shift, 1 projection shift, 2 normal vol
        let sh = |c: &ZeroCurve<f64>, slot| shifted::<3>(c, slot);
        let cd = CurvePair::new(sh(&usd(), 0), sh(&usd_3m(), 1));
        let g = payer.npv_bachelier(&cd, Dual::<3>::var(2, 0.0084));
        check(
            "swaption",
            "dnpv_usd_all_+1bp",
            (g.d[0] + g.d[1]) * BP,
            2540.886039383433,
            BUMP_1BP_TOL,
        );
        check(
            "swaption",
            "dnpv_swn_vol_+1bp",
            g.d[2] * BP,
            1672.1808563445666,
            BUMP_1BP_TOL,
        );
    }

    #[rustfmt::skip]
    const CAP_DATES: &[&str] = &[
        "2026-01-20", "2026-04-20", "2026-07-20", "2026-10-20", "2027-01-20", "2027-04-20",
        "2027-07-20", "2027-10-20", "2028-01-20", "2028-04-20", "2028-07-20", "2028-10-20",
        "2029-01-22", "2029-04-20", "2029-07-20", "2029-10-22", "2030-01-22", "2030-04-22",
        "2030-07-22", "2030-10-21", "2031-01-21",
    ];
    #[rustfmt::skip]
    const CAP_FIXINGS: &[&str] = &[
        "2026-01-15", "2026-04-16", "2026-07-16", "2026-10-16", "2027-01-15", "2027-04-16",
        "2027-07-16", "2027-10-18", "2028-01-18", "2028-04-18", "2028-07-18", "2028-10-18",
        "2029-01-18", "2029-04-18", "2029-07-18", "2029-10-18", "2030-01-17", "2030-04-17",
        "2030-07-18", "2030-10-17",
    ];

    fn cap_floor(kind: OptionType, strike: f64, known_first: bool) -> CapFloor {
        let fixings: Vec<Serial> = CAP_FIXINGS.iter().map(|s| d(s)).collect();
        // the shipped cap case was generated after `bond_floating` seeded a 4.50 % USDTERM3M fixing for as-of
        let known = move |s: Serial| (known_first && s <= ASOF + 5).then_some(0.045);
        CapFloor::from_dates(
            ASOF,
            &periods(CAP_DATES),
            &fixings,
            act360,
            kind,
            10_000_000.0,
            strike,
            &known,
        )
    }

    #[test]
    fn cap_floor_parity() {
        let c = CurvePair::new(usd(), usd_3m());
        // forecast first fixing (clean QuantLib state): caplet 1 is intrinsic on the 4.5055 % forward
        let cap = cap_floor(OptionType::Call, 0.045, false);
        let caplets = cap.caplets_bachelier(&c, 0.0085);
        check(
            "cap",
            "caplet 1 (intrinsic)",
            caplets[0],
            137.0073288957773,
            1e-9,
        );
        check("cap", "caplet 2", caplets[1], 2230.332061512821, 1e-9);
        check("cap", "caplet 20", caplets[19], 15034.95576110535, 1e-9);
        check(
            "cap",
            "bachelier cap",
            cap.npv_bachelier(&c, 0.0085),
            170026.17359689824,
            1e-9,
        );
        check(
            "cap",
            "black cap vol30",
            cap.npv_black(&c, 0.30, 0.0),
            283173.62875293015,
            1e-9,
        );
        let floor = cap_floor(OptionType::Put, 0.04, false);
        check(
            "floor",
            "bachelier floor",
            floor.npv_bachelier(&c, 0.0085),
            169483.46441287495,
            1e-9,
        );
        check(
            "floor",
            "black floor vol30",
            floor.npv_black(&c, 0.30, 0.0),
            264490.49841793,
            1e-9,
        );

        // the `ir_cap` case: first fixing stored at 4.50 % -> that caplet is worth zero
        let cap = cap_floor(OptionType::Call, 0.045, true);
        check(
            "ir_cap",
            "npv",
            cap.npv_bachelier(&c, 0.0085),
            169889.16626800247,
            1e-9,
        );
        // slots: 0 discount shift, 1 projection shift, 2 normal vol
        let cd = CurvePair::new(shifted::<3>(&usd(), 0), shifted::<3>(&usd_3m(), 1));
        let g = cap.npv_bachelier(&cd, Dual::<3>::var(2, 0.0085));
        check(
            "ir_cap",
            "dnpv_usd_all_+1bp",
            (g.d[0] + g.d[1]) * BP,
            1666.0439299663994,
            BUMP_1BP_TOL,
        );
        check(
            "ir_cap",
            "dnpv_cap_vol_+1bp",
            g.d[2] * BP,
            2472.7216062022053,
            BUMP_1BP_TOL,
        );
    }

    const BOND_TABLE: &[[&str; 3]] = &[
        ["2025-11-16", "2026-01-14", "2026-01-14"],
        ["2026-01-14", "2026-07-14", "2026-07-14"],
        ["2026-07-14", "2027-01-14", "2027-01-14"],
        ["2027-01-14", "2027-07-14", "2027-07-14"],
        ["2027-07-14", "2028-01-14", "2028-01-14"],
        ["2028-01-14", "2028-07-14", "2028-07-14"],
        ["2028-07-14", "2029-01-14", "2029-01-16"],
        ["2029-01-14", "2029-07-14", "2029-07-16"],
        ["2029-07-14", "2030-01-14", "2030-01-14"],
        ["2030-01-14", "2030-07-14", "2030-07-15"],
        ["2030-07-14", "2031-01-14", "2031-01-14"],
    ];

    fn bond_option(kind: OptionType) -> BondOption {
        let table: Vec<Period> = BOND_TABLE
            .iter()
            .map(|r| (d(r[0]), d(r[1]), d(r[2])))
            .collect();
        BondOption::from_dates(
            ASOF,
            d("2026-01-16"),
            d("2028-03-15"),
            kind,
            1_000_000.0,
            0.045,
            100.0,
            &table,
            d("2031-01-14"),
            100.0, // call / put price, quoted clean
            true,
            2.0,
        )
    }

    /// Synthetic case (no shipped `bond_option` case): bond of `bond_fixed`, European call or put at 100 on 2028-03-15,
    /// 20 % forward-yield vol; QuantLib `CallableFixedRateBond` + `BlackCallableFixedRateBondEngine`.
    #[test]
    fn bond_option_matches_quantlib_black_callable_engine() {
        let disc = usd();
        for (kind, bond_ref) in [
            (OptionType::Call, 1003859.8041896874),
            (OptionType::Put, 1028578.6319417992),
        ] {
            let o = bond_option(kind);
            check(
                "bond_option",
                "plain npv",
                o.plain_npv(&disc),
                1020864.3927647031,
                1e-12,
            );
            check(
                "bond_option",
                &format!("{kind:?} bond npv"),
                o.bond_npv(&disc, 0.2),
                bond_ref,
                1e-10,
            );
        }
        // dual: vega w.r.t. yield vol and DV01 (slot 1) vs central differences of the f64 pricer
        let o = bond_option(OptionType::Call);
        let g = o.price(&shifted::<2>(&disc, 1), Dual::<2>::var(0, 0.2));
        let fd_vol = (o.price(&disc, 0.2 + 1e-6) - o.price(&disc, 0.2 - 1e-6)) / 2e-6;
        check("bond_option", "dual vega", g.d[0], fd_vol, 1e-7);
        let up = disc.map(|z| z + 1e-6);
        let dn = disc.map(|z| z - 1e-6);
        let fd_rate = (o.price(&up, 0.2) - o.price(&dn, 0.2)) / 2e-6;
        check(
            "bond_option",
            "dual dv01 (through yield and duration)",
            g.d[1],
            fd_rate,
            1e-6,
        );
    }

    #[rustfmt::skip]
    const CDS_DATES: &[&str] = &[
        "2026-12-21", "2027-03-22", "2027-06-21", "2027-09-20", "2027-12-20", "2028-03-20",
        "2028-06-20", "2028-09-20", "2028-12-20", "2029-03-20", "2029-06-20", "2029-09-20",
        "2029-12-20", "2030-03-20", "2030-06-20", "2030-09-20", "2030-12-20", "2031-03-20",
        "2031-06-20", "2031-09-22", "2031-12-22", "2032-03-20",
    ];

    fn hazard() -> HazardCurve<f64> {
        let nodes = [
            (1.0, 0.012),
            (3.0, 0.015),
            (5.0, 0.018),
            (7.0, 0.02),
            (10.0, 0.021),
        ];
        HazardCurve::new(
            nodes.iter().map(|h| act365_node_time(h.0)).collect(),
            nodes.iter().map(|h| h.1).collect(),
        )
    }

    /// `WeekendsOnly` + `Following` advance by `n` business days (serial 2 is a Monday).
    fn advance_weekdays(mut s: Serial, n: u32) -> Serial {
        let mut left = n;
        while left > 0 {
            s += 1;
            if (s - 2) % 7 < 5 {
                left -= 1;
            }
        }
        s
    }

    fn cds_option(side: f64, knocks_out: bool) -> CdsOption {
        let prot = d("2027-01-16");
        // maturity 2032-03-20 is a Saturday: the schedule keeps it unadjusted but the last coupon pays on the Monday
        let mut table = periods(CDS_DATES);
        table.last_mut().unwrap().2 = d("2032-03-22");
        CdsOption {
            cds: Cds::from_dates(
                ASOF,
                prot,
                &table,
                10_000_000.0,
                0.01,
                0.4,
                side,
                advance_weekdays(prot, 3),
            ),
            expiry_t: t_of("2027-01-15"),
            knocks_out,
        }
    }

    /// `cds_option` case (payer, knock-out) plus two synthetic variants (non-knock-out payer, receiver).
    #[test]
    fn cds_option_parity() {
        let (hz, usd) = (hazard(), usd());
        let ko = cds_option(1.0, true);
        check(
            "cds_option",
            "risky annuity",
            ko.risky_annuity(&hz, &usd),
            43738160.95466781,
            1e-9,
        );
        check(
            "cds_option",
            "fair spread",
            ko.cds.fair_spread(&hz, &usd),
            0.010204143385740466,
            1e-9,
        );
        check(
            "cds_option",
            "npv",
            ko.npv(&hz, &usd, 0.4),
            74593.78597195596,
            1e-9,
        );
        check(
            "cds_option",
            "payer non-ko",
            cds_option(1.0, false).npv(&hz, &usd, 0.4),
            143357.21982855786,
            1e-9,
        );
        check(
            "cds_option",
            "receiver",
            cds_option(-1.0, true).npv(&hz, &usd, 0.4),
            65664.92970860859,
            1e-9,
        );

        // dual slots: 0 hazard shift, 1 usd shift, 2 spread vol
        let s = Dual::<3>::var(0, 0.0);
        let g = ko.npv(
            &hz.map(|h| Dual::<3>::c(h) + s),
            &shifted::<3>(&usd, 1),
            Dual::<3>::var(2, 0.4),
        );
        check(
            "cds_option",
            "dnpv_hazard_+1bp",
            g.d[0] * BP,
            1530.1595007867072,
            BUMP_1PCT_TOL,
        );
        check(
            "cds_option",
            "dnpv_usd_+1bp",
            g.d[1] * BP,
            -27.272583789628698,
            BUMP_1BP_TOL,
        );
        check(
            "cds_option",
            "dnpv_cds_vol_+1pt",
            g.d[2] * 0.01,
            1725.506573152321,
            BUMP_1PCT_TOL,
        );
    }
}
