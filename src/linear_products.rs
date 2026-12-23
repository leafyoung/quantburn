//! Linear products (new module, no Python original; QuantLib-referenced): FX forward / future, IR swap (single-curve OIS and dual-curve), fixed and floating bonds,
//! CM / EQ / FX futures, EQ cash, CDS.
//!
//! All pricers are generic over [`Real`]. Cash-flow tables hold *future* flows only (`pay > as_of`) with times in
//! years on the curve axis and accrual fractions already computed; the `from_dates` constructors do that static
//! derivation from serial dates (calendars and schedule generation stay outside).

use crate::curves::{CurvePair, HazardCurve, ZeroCurve};
use crate::daycount::{act360, act365f, Serial};
use crate::real::Real;

/// Time on the curve axis (Act/365F from `as_of`).
#[inline]
pub fn time(as_of: Serial, d: Serial) -> f64 {
    act365f(as_of, d)
}

// ---------------------------------------------------------------------------------------------------------------
// Forwards and futures
// ---------------------------------------------------------------------------------------------------------------

/// `spot * P_carry(t) / P_disc(t)`: FX (carry = foreign curve), EQ (carry = dividend yield), CM (carry =
/// convenience yield). Reference: `Mkt.fx_fwd/eq_fwd/cm_fwd` of the case generator.
#[inline]
pub fn forward_price<T: Real>(spot: T, carry: &ZeroCurve<T>, disc: &ZeroCurve<T>, t: f64) -> T {
    spot * carry.discount(t) / disc.discount(t)
}

/// Convenience-yield curve implied by commodity forward nodes: `q(T) = r(T) - ln(F(T)/S) / T`.
///
/// `nodes[0]` is the spot node (skipped). Mirrors the reference generator exactly: `r` and `ln(F/S)/T` use the
/// *exact* node time `T`, while the resulting yield node is placed at the day-snapped time, and a node at 0
/// repeats the first yield.
pub fn convenience_yield_curve<T: Real>(
    spot: T,
    nodes: &[(f64, T)],
    disc: &ZeroCurve<T>,
) -> ZeroCurve<T> {
    let mut times = vec![0.0];
    let mut q = Vec::with_capacity(nodes.len());
    for &(t, f) in &nodes[1..] {
        q.push(disc.zero(t) - (f / spot).ln() * (1.0 / t));
        times.push(crate::curves::act365_node_time(t));
    }
    let mut zs = vec![q[0]];
    zs.extend(q);
    ZeroCurve::new(times, zs)
}

/// FX forward, source-currency notional. Reference: `FxForward` + `DiscountingFxForwardEngine`
/// (`npvTargetCurrency()`).
#[derive(Clone, Debug)]
pub struct FxForward {
    /// Notional in the source (foreign) currency.
    pub notional: f64,
    /// Contract rate (target per source).
    pub strike: f64,
    pub t: f64,
    /// +1 receive source / pay target.
    pub side: f64,
}

/// NPV in the target (domestic) currency: `side * N * (S * P_for(t) - K * P_dom(t))`.
pub fn fx_forward_npv<T: Real>(
    spot: T,
    foreign: &ZeroCurve<T>,
    domestic: &ZeroCurve<T>,
    f: &FxForward,
) -> T {
    (spot * foreign.discount(f.t) - domestic.discount(f.t) * f.strike) * (f.side * f.notional)
}

/// Exchange-traded future, margined (no discounting): `side * size * (F - trade_price)`.
/// Reference: none in QuantLib (formula case `fx_future` / `eq_future` / `cm_future`).
#[derive(Clone, Debug)]
pub struct Future {
    /// Contract size (FX), multiplier (EQ) or contract size (CM).
    pub size: f64,
    pub trade_price: f64,
    pub t: f64,
    pub side: f64,
}

/// Mark-to-market of a margined future given its futures price.
#[inline]
pub fn future_npv<T: Real>(futures_price: T, f: &Future) -> T {
    (futures_price + (-f.trade_price)) * (f.side * f.size)
}

pub fn fx_future_npv<T: Real>(
    spot: T,
    foreign: &ZeroCurve<T>,
    domestic: &ZeroCurve<T>,
    f: &Future,
) -> T {
    future_npv(forward_price(spot, foreign, domestic, f.t), f)
}

pub fn eq_future_npv<T: Real>(
    spot: T,
    div_yield: &ZeroCurve<T>,
    disc: &ZeroCurve<T>,
    f: &Future,
) -> T {
    future_npv(forward_price(spot, div_yield, disc, f.t), f)
}

/// `conv_yield` from [`convenience_yield_curve`].
pub fn cm_future_npv<T: Real>(
    spot: T,
    conv_yield: &ZeroCurve<T>,
    disc: &ZeroCurve<T>,
    f: &Future,
) -> T {
    future_npv(forward_price(spot, conv_yield, disc, f.t), f)
}

/// EQ cash position: `quantity * spot`.
#[inline]
pub fn eq_cash_npv<T: Real>(spot: T, quantity: f64) -> T {
    spot * quantity
}

// ---------------------------------------------------------------------------------------------------------------
// Legs, swaps, bonds
// ---------------------------------------------------------------------------------------------------------------

/// Accrual period `(accrual_start, accrual_end, payment)` as serials.
pub type Period = (Serial, Serial, Serial);

/// Fixed coupons: payment time and accrual fraction (day counter of the leg).
#[derive(Clone, Debug, Default)]
pub struct FixedLeg {
    pub pay_t: Vec<f64>,
    pub tau: Vec<f64>,
}

impl FixedLeg {
    /// Keeps periods with `pay > as_of` (`CashFlow::hasOccurred` with reference-date events excluded).
    pub fn from_dates(as_of: Serial, periods: &[Period], dc: fn(Serial, Serial) -> f64) -> Self {
        let mut l = Self::default();
        for &(s, e, p) in periods.iter().filter(|p| p.2 > as_of) {
            l.pay_t.push(time(as_of, p));
            l.tau.push(dc(s, e));
        }
        l
    }

    /// `N * rate * sum(tau_i * P(pay_i))`.
    pub fn pv<T: Real>(&self, notional: f64, rate: f64, c: &CurvePair<T>) -> T {
        self.annuity(c) * (notional * rate)
    }

    /// `sum(tau_i * P(pay_i))`.
    pub fn annuity<T: Real>(&self, c: &CurvePair<T>) -> T {
        let mut a = T::c(0.0);
        for (&t, &tau) in self.pay_t.iter().zip(&self.tau) {
            a = a + c.df(t) * tau;
        }
        a
    }
}

/// Floating coupons projected off the forwarding curve as par coupons:
/// `rate = (P(start)/P(end) - 1) / tau` (QuantLib's default `IborCoupon` with at-par coupons; for an overnight
/// index with all fixings forecast the daily compounding telescopes to the same expression).
#[derive(Clone, Debug)]
pub struct FloatLeg {
    pub pay_t: Vec<f64>,
    pub start_t: Vec<f64>,
    pub end_t: Vec<f64>,
    /// Accrual fraction (coupon day counter, also used as the index spanning time).
    pub tau: Vec<f64>,
    /// Already-fixed index rate, if the fixing is in the past.
    pub known: Vec<Option<f64>>,
    pub gearing: f64,
    pub spread: f64,
}

impl FloatLeg {
    /// `known_rate(accrual_start)` supplies past fixings for coupons whose fixing is already set.
    pub fn from_dates(
        as_of: Serial,
        periods: &[Period],
        dc: fn(Serial, Serial) -> f64,
        gearing: f64,
        spread: f64,
        known_rate: &dyn Fn(Serial) -> Option<f64>,
    ) -> Self {
        let mut l = Self {
            pay_t: vec![],
            start_t: vec![],
            end_t: vec![],
            tau: vec![],
            known: vec![],
            gearing,
            spread,
        };
        for &(s, e, p) in periods.iter().filter(|p| p.2 > as_of) {
            l.pay_t.push(time(as_of, p));
            l.start_t.push(time(as_of, s));
            l.end_t.push(time(as_of, e));
            l.tau.push(dc(s, e));
            l.known.push(known_rate(s));
        }
        l
    }

    /// `sum N * tau * (gearing * index + spread) * P(pay)`.
    pub fn pv<T: Real>(&self, notional: f64, c: &CurvePair<T>) -> T {
        let mut v = T::c(0.0);
        for i in 0..self.pay_t.len() {
            let idx = match self.known[i] {
                Some(r) => T::c(r),
                None => c.forward(self.start_t[i], self.end_t[i], self.tau[i]),
            };
            v = v
                + (idx * self.gearing + self.spread)
                    * c.df(self.pay_t[i])
                    * (notional * self.tau[i]);
        }
        v
    }
}

/// Vanilla fixed-vs-float swap, dual curve (`disc` discounts, `fwd` projects); OIS swap with
/// [`CurvePair::ois`]. Reference: `VanillaSwap` / `OvernightIndexedSwap` + `DiscountingSwapEngine`.
#[derive(Clone, Debug)]
pub struct Swap {
    pub notional: f64,
    pub fixed_rate: f64,
    pub fixed: FixedLeg,
    pub float: FloatLeg,
    /// +1 payer (pay fixed, receive float), -1 receiver.
    pub side: f64,
}

impl Swap {
    /// PV of the fixed leg (positive).
    pub fn fixed_leg_pv<T: Real>(&self, c: &CurvePair<T>) -> T {
        self.fixed.pv(self.notional, self.fixed_rate, c)
    }

    /// PV of the floating leg (positive).
    pub fn float_leg_pv<T: Real>(&self, c: &CurvePair<T>) -> T {
        self.float.pv(self.notional, c)
    }

    pub fn npv<T: Real>(&self, c: &CurvePair<T>) -> T {
        (self.float_leg_pv(c) - self.fixed_leg_pv(c)) * self.side
    }

    /// Fair fixed rate: float PV over fixed annuity.
    pub fn fair_rate<T: Real>(&self, c: &CurvePair<T>) -> T {
        self.float_leg_pv(c) / (self.fixed.annuity(c) * self.notional)
    }
}

/// Payment date of an overnight-indexed coupon: `end` advanced by `lag` business days (`is_business`), the payment lag of
/// QuantLib's `OvernightIndexedSwap` (`paymentLag` with the payment calendar). `lag = 0` pays on `end`; `end` is assumed to be already adjusted by the schedule.
pub fn ois_pay_date(end: Serial, lag: u32, is_business: &dyn Fn(Serial) -> bool) -> Serial {
    let (mut d, mut n) = (end, 0);
    while n < lag {
        d += 1;
        if is_business(d) {
            n += 1;
        }
    }
    d
}

/// OIS accrual periods `(start, end, pay)` from the accrual boundary dates `b` (`b.len() - 1` periods) with a payment lag.
/// A single-payment (bullet) swap, such as a CNY SHIBOR O/N swap that pays once at maturity, is the two-date schedule `[start, maturity]`.
pub fn ois_periods(b: &[Serial], lag: u32, is_business: &dyn Fn(Serial) -> bool) -> Vec<Period> {
    b.windows(2)
        .map(|w| (w[0], w[1], ois_pay_date(w[1], lag, is_business)))
        .collect()
}

impl Swap {
    /// Single-curve OIS swap on `periods` (use [`ois_periods`]): fixed leg `rate * tau * P(pay)` and floating leg
    /// `(P(start)/P(end) - 1) * P(pay)` (compounded overnight index with every fixing forecast), both paid on the lagged date.
    /// `side` is +1 payer (pay fixed). Price with [`CurvePair::ois`].
    pub fn ois(
        as_of: Serial,
        notional: f64,
        fixed_rate: f64,
        side: f64,
        periods: &[Period],
        dc: fn(Serial, Serial) -> f64,
    ) -> Self {
        Self {
            notional,
            fixed_rate,
            fixed: FixedLeg::from_dates(as_of, periods, dc),
            float: FloatLeg::from_dates(as_of, periods, dc, 1.0, 0.0, &|_| None),
            side,
        }
    }
}

/// Fixed-rate bond. Reference: `FixedRateBond` + `DiscountingBondEngine` (NPV at the evaluation date).
#[derive(Clone, Debug)]
pub struct FixedBond {
    pub face: f64,
    pub coupon: f64,
    pub leg: FixedLeg,
    /// Redemption per 100 of face, paid at `redemption_t`.
    pub redemption: f64,
    pub redemption_t: f64,
}

impl FixedBond {
    /// Dirty NPV at the evaluation date. Curve argument: only `disc` is used.
    pub fn npv<T: Real>(&self, c: &CurvePair<T>) -> T {
        self.leg.pv(self.face, self.coupon, c)
            + c.df(self.redemption_t) * (self.face * self.redemption / 100.0)
    }
}

/// Floating-rate bond. Reference: `FloatingRateBond` + `DiscountingBondEngine` with an `IborIndex`.
#[derive(Clone, Debug)]
pub struct FloatBond {
    pub face: f64,
    pub leg: FloatLeg,
    pub redemption: f64,
    pub redemption_t: f64,
}

impl FloatBond {
    pub fn npv<T: Real>(&self, c: &CurvePair<T>) -> T {
        self.leg.pv(self.face, c) + c.df(self.redemption_t) * (self.face * self.redemption / 100.0)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Credit default swap
// ---------------------------------------------------------------------------------------------------------------

/// Single-name CDS with a flat-recovery, mid-point integration of default within each period.
/// Reference: `CreditDefaultSwap` + `MidPointCdsEngine` (accrual rebate included, upfront not modelled).
#[derive(Clone, Debug)]
pub struct Cds {
    pub notional: f64,
    pub spread: f64,
    pub recovery: f64,
    /// +1 protection buyer (pays the coupon), -1 seller.
    pub side: f64,
    pub settles_accrual: bool,
    pub pays_at_default: bool,
    pub pay_t: Vec<f64>,
    /// Effective protection start of each period (`max(accrual start, protection start)`).
    pub start_t: Vec<f64>,
    pub end_t: Vec<f64>,
    /// Mid-point default time of each period.
    pub default_t: Vec<f64>,
    /// Full-period accrual fraction (coupon amount `N * spread * tau`).
    pub tau: Vec<f64>,
    /// Accrual fraction from the coupon's accrual start to the mid-point default date.
    pub accr_tau: Vec<f64>,
    /// Accrual rebate amount (cash paid at `rebate_t`).
    pub rebate_amount: f64,
    pub rebate_t: f64,
}

impl Cds {
    /// Static derivation as in `CreditDefaultSwap::init` + `MidPointCdsEngine::calculate` (CDS-Big-Bang
    /// conventions: trade date = protection start, accrual rebate paid on `rebate_date`, Act/360 coupons).
    ///
    /// `periods` is the full coupon table (adjusted accrual start / end, payment); `rebate_date` is the
    /// cash-settlement date derived by the caller's calendar.
    #[allow(clippy::too_many_arguments)]
    pub fn from_dates(
        as_of: Serial,
        protection_start: Serial,
        periods: &[Period],
        notional: f64,
        spread: f64,
        recovery: f64,
        side: f64,
        rebate_date: Serial,
    ) -> Self {
        let mut c = Self {
            notional,
            spread,
            recovery,
            side,
            settles_accrual: true,
            pays_at_default: true,
            pay_t: vec![],
            start_t: vec![],
            end_t: vec![],
            default_t: vec![],
            tau: vec![],
            accr_tau: vec![],
            rebate_amount: 0.0,
            rebate_t: time(as_of, rebate_date),
        };
        for (i, &(acc_start, end, pay)) in periods.iter().enumerate() {
            if pay <= as_of {
                continue;
            }
            let start = if i == 0 { protection_start } else { acc_start };
            let eff = if start <= as_of && as_of <= end {
                as_of
            } else {
                start
            };
            let default = eff + (end - eff) / 2;
            c.pay_t.push(time(as_of, pay));
            c.start_t.push(time(as_of, eff));
            c.end_t.push(time(as_of, end));
            c.default_t.push(time(as_of, default));
            c.tau.push(act360(acc_start, end));
            c.accr_tau.push(act360(acc_start, default));
        }
        // accrual rebate: accrued coupon at tradeDate + 1 on the first coupon paying on / after it
        let ref_date = protection_start + 1;
        for (i, &(acc_start, end, pay)) in periods.iter().enumerate() {
            if ref_date > pay {
                continue;
            }
            c.rebate_amount = if pay == ref_date {
                if i + 1 == periods.len() {
                    notional * spread * act360(acc_start, end)
                } else {
                    0.0
                }
            } else {
                notional * spread * act360(acc_start, ref_date)
            };
            break;
        }
        c
    }

    /// `(coupon_leg, default_leg, rebate)` signed for `side` as QuantLib reports them.
    pub fn legs<T: Real>(&self, hazard: &HazardCurve<T>, disc: &ZeroCurve<T>) -> (T, T, T) {
        let (mut coupon, mut default) = (T::c(0.0), T::c(0.0));
        let claim = self.notional * (1.0 - self.recovery);
        let n_s = self.notional * self.spread;
        for i in 0..self.pay_t.len() {
            let p_pay = disc.discount(self.pay_t[i]);
            let p_def = disc.discount(self.default_t[i]);
            let surv_pay = hazard.survival(self.pay_t[i]);
            let dp = hazard.survival(self.start_t[i]) - hazard.survival(self.end_t[i]);
            coupon = coupon + surv_pay * p_pay * (n_s * self.tau[i]);
            if self.settles_accrual {
                coupon = if self.pays_at_default {
                    coupon + dp * p_def * (n_s * self.accr_tau[i])
                } else {
                    coupon + dp * p_pay * (n_s * self.tau[i])
                };
            }
            let p_claim = if self.pays_at_default { p_def } else { p_pay };
            default = default + dp * p_claim * claim;
        }
        let rebate = disc.discount(self.rebate_t) * self.rebate_amount;
        if self.side > 0.0 {
            (-coupon, default, rebate)
        } else {
            (coupon, -default, -rebate)
        }
    }

    pub fn npv<T: Real>(&self, hazard: &HazardCurve<T>, disc: &ZeroCurve<T>) -> T {
        let (c, d, r) = self.legs(hazard, disc);
        c + d + r
    }

    /// `-default * spread / (coupon + rebate)` as in `MidPointCdsEngine`.
    pub fn fair_spread<T: Real>(&self, hazard: &HazardCurve<T>, disc: &ZeroCurve<T>) -> T {
        let (c, d, r) = self.legs(hazard, disc);
        -d * self.spread / (c + r)
    }
}

#[cfg(test)]
mod tests {
    //! T1 parity against the QuantLib reference cases (`warmrisk/qlref/cases/*.json`, QuantLib 1.44, as of
    //! 2026-01-15), numbers copied in as literals. NPV tolerance 1e-9 relative, bumped Greeks 1e-6 (QuantLib's
    //! central difference `(f(+h) - f(-h)) / 2`; ours are exact forward-mode dual derivatives).
    use super::*;
    use crate::curves::act365_node_time;
    use crate::daycount::{parse_iso, thirty360_bond};
    use crate::real::Dual;

    const NPV_TOL: f64 = 1e-9;
    const GREEK_TOL: f64 = 1e-6;
    const BP: f64 = 1e-4;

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
    const USD_3M: &[(f64, f64)] = &[
        (0.0, 0.046),
        (0.08333333333333333, 0.046),
        (0.25, 0.045500000000000006),
        (0.5, 0.044500000000000005),
        (1.0, 0.043000000000000003),
        (2.0, 0.042),
        (3.0, 0.0422),
        (5.0, 0.043000000000000003),
        (7.0, 0.044000000000000004),
        (10.0, 0.045000000000000005),
        (20.0, 0.046),
        (30.0, 0.045500000000000006),
    ];
    const EUR_OIS: &[(f64, f64)] = &[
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
    ];
    const CM_NODES: &[(f64, f64)] = &[
        (0.0, 75.0),
        (0.08333333333333333, 75.4),
        (0.25, 76.2),
        (0.5, 77.0),
        (1.0, 77.5),
        (2.0, 76.5),
    ];
    const HAZ: &[(f64, f64)] = &[
        (1.0, 0.012),
        (3.0, 0.015),
        (5.0, 0.018),
        (7.0, 0.02),
        (10.0, 0.021),
    ];
    const SWAP_FIXED: &[&str] = &[
        "2026-01-20",
        "2026-01-22",
        "2026-07-22",
        "2027-01-22",
        "2027-07-22",
        "2028-01-24",
        "2028-07-24",
        "2029-01-22",
        "2029-07-23",
        "2030-01-22",
        "2030-07-22",
        "2031-01-22",
        "2031-07-22",
        "2032-01-22",
        "2032-07-22",
        "2033-01-24",
        "2033-07-22",
        "2034-01-23",
        "2034-07-24",
        "2035-01-22",
        "2035-07-23",
        "2036-01-22",
    ];
    const SWAP_FLOAT: &[&str] = &[
        "2026-01-20",
        "2026-01-22",
        "2026-04-22",
        "2026-07-22",
        "2026-10-22",
        "2027-01-22",
        "2027-04-22",
        "2027-07-22",
        "2027-10-22",
        "2028-01-24",
        "2028-04-24",
        "2028-07-24",
        "2028-10-23",
        "2029-01-22",
        "2029-04-23",
        "2029-07-23",
        "2029-10-22",
        "2030-01-22",
        "2030-04-22",
        "2030-07-22",
        "2030-10-22",
        "2031-01-22",
        "2031-04-22",
        "2031-07-22",
        "2031-10-22",
        "2032-01-22",
        "2032-04-22",
        "2032-07-22",
        "2032-10-22",
        "2033-01-24",
        "2033-04-22",
        "2033-07-22",
        "2033-10-24",
        "2034-01-23",
        "2034-04-24",
        "2034-07-24",
        "2034-10-23",
        "2035-01-22",
        "2035-04-23",
        "2035-07-23",
        "2035-10-22",
        "2036-01-22",
    ];
    const OIS_DATES: &[&str] = &[
        "2026-01-20",
        "2027-01-19",
        "2028-01-18",
        "2029-01-17",
        "2030-01-17",
        "2031-01-17",
    ];
    const CDS_DATES: &[&str] = &[
        "2025-12-22",
        "2026-03-20",
        "2026-06-22",
        "2026-09-21",
        "2026-12-21",
        "2027-03-22",
        "2027-06-21",
        "2027-09-20",
        "2027-12-20",
        "2028-03-20",
        "2028-06-20",
        "2028-09-20",
        "2028-12-20",
        "2029-03-20",
        "2029-06-20",
        "2029-09-20",
        "2029-12-20",
        "2030-03-20",
        "2030-06-20",
        "2030-09-20",
        "2030-12-20",
        "2031-03-20",
    ];
    const FIXED_BOND: &[[&str; 3]] = &[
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
    const FLOAT_BOND: &[[&str; 3]] = &[
        ["2025-12-16", "2026-01-14", "2026-01-14"],
        ["2026-01-14", "2026-04-14", "2026-04-14"],
        ["2026-04-14", "2026-07-14", "2026-07-14"],
        ["2026-07-14", "2026-10-14", "2026-10-14"],
        ["2026-10-14", "2027-01-14", "2027-01-14"],
        ["2027-01-14", "2027-04-14", "2027-04-14"],
        ["2027-04-14", "2027-07-14", "2027-07-14"],
        ["2027-07-14", "2027-10-14", "2027-10-14"],
        ["2027-10-14", "2028-01-14", "2028-01-14"],
        ["2028-01-14", "2028-04-17", "2028-04-17"],
        ["2028-04-17", "2028-07-14", "2028-07-14"],
        ["2028-07-14", "2028-10-16", "2028-10-16"],
        ["2028-10-16", "2029-01-16", "2029-01-16"],
    ];

    fn nodes_curve(n: &[(f64, f64)]) -> ZeroCurve<f64> {
        ZeroCurve::from_year_nodes(n)
    }

    fn d(s: &str) -> Serial {
        parse_iso(s).unwrap()
    }

    /// `(d[i], d[i+1], d[i+1])` periods from a schedule date list.
    fn periods(dates: &[&str]) -> Vec<Period> {
        dates
            .windows(2)
            .map(|w| (d(w[0]), d(w[1]), d(w[1])))
            .collect()
    }

    fn triples(t: &[[&str; 3]]) -> Vec<Period> {
        t.iter().map(|r| (d(r[0]), d(r[1]), d(r[2]))).collect()
    }

    fn check(case: &str, what: &str, got: f64, want: f64, tol: f64) {
        let e = (got - want).abs() / want.abs().max(1e-300);
        assert!(
            e <= tol,
            "{case} {what}: got {got}, want {want}, rel err {e:e} > {tol:e}"
        );
    }

    /// Curve lifted to duals with an additive zero-rate shift carried by dual variable `slot`.
    fn shifted<const N: usize>(c: &ZeroCurve<f64>, slot: usize) -> ZeroCurve<Dual<N>> {
        let s = Dual::<N>::var(slot, 0.0);
        c.map(|z| Dual::<N>::c(z) + s)
    }

    fn lift<const N: usize>(c: &ZeroCurve<f64>) -> ZeroCurve<Dual<N>> {
        c.map(Dual::<N>::c)
    }

    const ASOF: Serial = 46037; // 2026-01-15
    const SPOT_FX: f64 = 1.1;
    const SPOT_EQ: f64 = 100.0;
    const SPOT_CM: f64 = 75.0;
    const DIV: f64 = 0.015;

    fn fut_t(maturity: &str) -> f64 {
        f64::from(d(maturity) - ASOF) / 365.0
    }

    #[test]
    fn fx_forward_and_future_parity() {
        let (usd, eur) = (nodes_curve(USD_OIS), nodes_curve(EUR_OIS));
        let t = fut_t("2026-07-16");
        let f = FxForward {
            notional: 1_000_000.0,
            strike: 1.105,
            t,
            side: 1.0,
        };
        check(
            "fx_forward",
            "npv",
            fx_forward_npv(SPOT_FX, &eur, &usd, &f),
            5196.145320851833,
            NPV_TOL,
        );
        check(
            "fx_forward",
            "forward",
            forward_price(SPOT_FX, &eur, &usd, t),
            1.1103047901641727,
            NPV_TOL,
        );
        // dual slots: 0 spot, 1 usd shift, 2 eur shift
        let g = fx_forward_npv(
            Dual::<3>::var(0, SPOT_FX),
            &shifted::<3>(&eur, 2),
            &shifted::<3>(&usd, 1),
            &f,
        );
        check(
            "fx_forward",
            "dnpv_fx_spot_+1pct",
            g.d[0] * SPOT_FX * 0.01,
            10875.651744145112,
            GREEK_TOL,
        );
        check(
            "fx_forward",
            "dnpv_usd_+1bp",
            g.d[1] * BP,
            53.97018174708319,
            GREEK_TOL,
        );
        check(
            "fx_forward",
            "dnpv_eur_+1bp",
            g.d[2] * BP,
            -54.229277212463785,
            GREEK_TOL,
        );

        let fut = Future {
            size: 125_000.0,
            trade_price: 1.105,
            t,
            side: 1.0,
        };
        check(
            "fx_future",
            "npv",
            fx_future_npv(SPOT_FX, &eur, &usd, &fut),
            663.0987705215919,
            NPV_TOL,
        );
        let g = fx_future_npv(
            Dual::<3>::var(0, SPOT_FX),
            &shifted::<3>(&eur, 2),
            &shifted::<3>(&usd, 1),
            &fut,
        );
        check(
            "fx_future",
            "dnpv_fx_spot_+1pct",
            g.d[0] * SPOT_FX * 0.01,
            1387.880987705231,
            GREEK_TOL,
        );
        check(
            "fx_future",
            "dnpv_usd_+1bp",
            g.d[1] * BP,
            6.9203928730748885,
            GREEK_TOL,
        );
        check(
            "fx_future",
            "dnpv_eur_+1bp",
            g.d[2] * BP,
            -6.920392873061019,
            GREEK_TOL,
        );
    }

    #[test]
    fn ir_vanilla_swap_dual_curve_parity() {
        let (usd, p3m) = (nodes_curve(USD_OIS), nodes_curve(USD_3M));
        let sw = Swap {
            notional: 10_000_000.0,
            fixed_rate: 0.042,
            fixed: FixedLeg::from_dates(ASOF, &periods(SWAP_FIXED), thirty360_bond),
            float: FloatLeg::from_dates(ASOF, &periods(SWAP_FLOAT), act360, 1.0, 0.0, &|_| None),
            side: 1.0,
        };
        let pair = CurvePair::new(usd.clone(), p3m.clone());
        check(
            "ir_vanilla_swap",
            "npv",
            sw.npv(&pair),
            264771.86190730194,
            NPV_TOL,
        );
        check(
            "ir_vanilla_swap",
            "fair_rate",
            sw.fair_rate(&pair),
            0.045257556585146415,
            NPV_TOL,
        );
        check(
            "ir_vanilla_swap",
            "float_leg_npv",
            sw.float_leg_pv(&pair),
            3678501.726436069,
            NPV_TOL,
        );
        // dual slots: 0 discount (usd_ois) shift, 1 projection (usd_3m) shift
        let g = sw.npv(&CurvePair::new(
            shifted::<2>(&usd, 0),
            shifted::<2>(&p3m, 1),
        ));
        check(
            "ir_vanilla_swap",
            "dnpv_usd_all_+1bp",
            (g.d[0] + g.d[1]) * BP,
            8132.155992749846,
            GREEK_TOL,
        );
        check(
            "ir_vanilla_swap",
            "dnpv_usd_ois_only_+1bp",
            g.d[0] * BP,
            -134.1242897263728,
            GREEK_TOL,
        );
        check(
            "ir_vanilla_swap",
            "dnpv_usd_3m_only_+1bp",
            g.d[1] * BP,
            8266.279040173162,
            GREEK_TOL,
        );
    }

    #[test]
    fn ir_ois_swap_single_curve_parity() {
        let usd = nodes_curve(USD_OIS);
        let sw = Swap {
            notional: 10_000_000.0,
            fixed_rate: 0.04,
            fixed: FixedLeg::from_dates(ASOF, &periods(OIS_DATES), act360),
            float: FloatLeg::from_dates(ASOF, &periods(OIS_DATES), act360, 1.0, 0.0, &|_| None),
            side: 1.0,
        };
        let pair = CurvePair::ois(usd.clone());
        check(
            "ir_ois_swap",
            "npv",
            sw.npv(&pair),
            8875.21392750647,
            NPV_TOL,
        );
        check(
            "ir_ois_swap",
            "fair_rate",
            sw.fair_rate(&pair),
            0.04019714063889197,
            NPV_TOL,
        );
        check(
            "ir_ois_swap",
            "float_leg_npv",
            sw.float_leg_pv(&pair),
            1809663.5196547434,
            NPV_TOL,
        );
        check(
            "ir_ois_swap",
            "fixed_leg_npv",
            -sw.fixed_leg_pv(&pair),
            -1800788.305727237,
            NPV_TOL,
        );
        let g = sw.npv(&CurvePair::ois(shifted::<1>(&usd, 0)));
        check(
            "ir_ois_swap",
            "dnpv_usd_ois_+1bp",
            g.d[0] * BP,
            4612.989673249191,
            GREEK_TOL,
        );
    }

    #[test]
    fn bonds_parity() {
        let (usd, p3m) = (nodes_curve(USD_OIS), nodes_curve(USD_3M));
        // payment dates are Following-adjusted while fixed-bond accrual dates are not (see the qlref case note)
        let bond = FixedBond {
            face: 1_000_000.0,
            coupon: 0.045,
            leg: FixedLeg::from_dates(ASOF, &triples(FIXED_BOND), thirty360_bond),
            redemption: 100.0,
            redemption_t: time(ASOF, d("2031-01-14")),
        };
        check(
            "bond_fixed",
            "npv",
            bond.npv(&CurvePair::ois(usd.clone())),
            1020864.3927647031,
            NPV_TOL,
        );
        let g = bond.npv(&CurvePair::ois(shifted::<1>(&usd, 0)));
        check(
            "bond_fixed",
            "dnpv_usd_+1bp",
            g.d[0] * BP,
            -463.25492971698986,
            GREEK_TOL,
        );

        // past fixings are flat 4.50%: a coupon accruing from on / before as-of has fixed already
        let known = |s: Serial| (s <= ASOF).then_some(0.045);
        let bond = FloatBond {
            face: 1_000_000.0,
            leg: FloatLeg::from_dates(ASOF, &triples(FLOAT_BOND), act360, 1.0, 0.005, &known),
            redemption: 100.0,
            redemption_t: time(ASOF, d("2029-01-16")),
        };
        check(
            "bond_floating",
            "npv",
            bond.npv(&CurvePair::new(usd.clone(), p3m.clone())),
            1022947.444156958,
            NPV_TOL,
        );
        let g = bond.npv(&CurvePair::new(
            shifted::<1>(&usd, 0),
            shifted::<1>(&p3m, 0),
        ));
        check(
            "bond_floating",
            "dnpv_usd_all_+1bp",
            g.d[0] * BP,
            -27.842851625347976,
            GREEK_TOL,
        );
    }

    #[test]
    fn cm_eq_futures_and_cash_parity() {
        let usd = nodes_curve(USD_OIS);
        let t = fut_t("2026-07-16");

        let fut = Future {
            size: 1000.0,
            trade_price: 76.0,
            t,
            side: 1.0,
        };
        let q = convenience_yield_curve(SPOT_CM, CM_NODES, &usd);
        check(
            "cm_future",
            "npv",
            cm_future_npv(SPOT_CM, &q, &usd, &fut),
            994.6056730324813,
            NPV_TOL,
        );
        check(
            "cm_future",
            "futures_price",
            forward_price(SPOT_CM, &q, &usd, t),
            76.99460567303248,
            NPV_TOL,
        );
        // bump: spot and every forward node scaled by (1 + x), x the dual variable
        let sc = Dual::<1>::var(0, 0.0) + 1.0;
        let nodes_d: Vec<(f64, Dual<1>)> = CM_NODES.iter().map(|&(t, f)| (t, sc * f)).collect();
        let usd_d = lift::<1>(&usd);
        let spot_d = sc * SPOT_CM;
        let qd = convenience_yield_curve(spot_d, &nodes_d, &usd_d);
        let g = cm_future_npv(spot_d, &qd, &usd_d, &fut);
        check(
            "cm_future",
            "dnpv_cm_fwd_+1pct",
            g.d[0] * 0.01,
            769.9460567303263,
            GREEK_TOL,
        );

        let fut = Future {
            size: 100.0,
            trade_price: 100.5,
            t,
            side: 1.0,
        };
        let div = ZeroCurve::flat(DIV);
        check(
            "eq_future",
            "npv",
            eq_future_npv(SPOT_EQ, &div, &usd, &fut),
            83.01385342150667,
            NPV_TOL,
        );
        let g = eq_future_npv(
            Dual::<2>::var(0, SPOT_EQ),
            &lift::<2>(&div),
            &shifted::<2>(&usd, 1),
            &fut,
        );
        check(
            "eq_future",
            "dnpv_eq_spot_+1pct",
            g.d[0] * SPOT_EQ * 0.01,
            101.3301385342146,
            GREEK_TOL,
        );
        check(
            "eq_future",
            "dnpv_usd_+1bp",
            g.d[1] * BP,
            0.5052626087902468,
            GREEK_TOL,
        );

        check(
            "eq_cash",
            "npv",
            eq_cash_npv(SPOT_EQ, 1000.0),
            100000.0,
            NPV_TOL,
        );
        let g = eq_cash_npv(Dual::<1>::var(0, SPOT_EQ), 1000.0);
        check(
            "eq_cash",
            "dnpv_eq_spot_+1pct",
            g.d[0] * SPOT_EQ * 0.01,
            1000.0,
            GREEK_TOL,
        );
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

    #[test]
    fn cr_cds_midpoint_parity() {
        let usd = nodes_curve(USD_OIS);
        let hz = HazardCurve::new(
            HAZ.iter().map(|h| act365_node_time(h.0)).collect(),
            HAZ.iter().map(|h| h.1).collect::<Vec<f64>>(),
        );
        let prot = d("2026-01-16");
        // QuantLib: tradeDate = protection start (post Big Bang); cash settlement = +3 WeekendsOnly business days
        assert_eq!(advance_weekdays(prot, 3), d("2026-01-21"));
        let cds = Cds::from_dates(
            ASOF,
            prot,
            &periods(CDS_DATES),
            10_000_000.0,
            0.01,
            0.4,
            1.0,
            advance_weekdays(prot, 3),
        );
        check(
            "cr_cds",
            "npv",
            cds.npv(&hz, &usd),
            -33313.32062543341,
            NPV_TOL,
        );
        let (cp, df, _) = cds.legs(&hz, &usd);
        check(
            "cr_cds",
            "protection_leg_npv",
            df,
            421799.0000089572,
            NPV_TOL,
        );
        check("cr_cds", "premium_leg_npv", cp, -462329.4396375984, NPV_TOL);
        check(
            "cr_cds",
            "fair_spread",
            cds.fair_spread(&hz, &usd),
            0.00926801980269404,
            NPV_TOL,
        );
        // dual slots: 0 hazard shift, 1 usd shift
        let s = Dual::<2>::var(0, 0.0);
        let g = cds.npv(&hz.map(|h| Dual::<2>::c(h) + s), &shifted::<2>(&usd, 1));
        check(
            "cr_cds",
            "dnpv_hazard_+1bp",
            g.d[0] * BP,
            2708.05350694747,
            GREEK_TOL,
        );
        check(
            "cr_cds",
            "dnpv_usd_+1bp",
            g.d[1] * BP,
            5.188614915423386,
            GREEK_TOL,
        );
    }

    // ---- OIS payment lag ----
    fn weekday(s: Serial) -> bool {
        // serial 2 is a Monday, so (s - 2) mod 7 in 0..=4 are weekdays
        (s - 2).rem_euclid(7) < 5
    }

    #[test]
    fn ois_pay_date_skips_weekends() {
        let fri = 6; // serial 2 = Monday
        assert_eq!(ois_pay_date(fri, 0, &weekday), fri);
        assert_eq!(ois_pay_date(fri, 1, &weekday), 9);
        assert_eq!(ois_pay_date(fri, 2, &weekday), 10);
    }

    /// Flat continuous zero `z`; year = 365 days, business days = every day (lag in calendar days), Act/365F so the numbers are closed-form.
    #[test]
    fn ois_swap_lag_matches_the_closed_form_and_lag_zero_the_unlagged_leg() {
        let z = 0.03;
        let c = CurvePair::ois(ZeroCurve::flat(z));
        let all = |_s: Serial| true;
        let as_of = 0;
        let b: Vec<Serial> = vec![0, 365, 730];
        let rate = 0.031;
        for lag in [0u32, 2] {
            let sw = Swap::ois(
                as_of,
                1.0e6,
                rate,
                1.0,
                &ois_periods(&b, lag, &all),
                act365f,
            );
            let df = |d: f64| (-z * d / 365.0).exp();
            let mut want = 0.0;
            for k in 0..2 {
                let (s, e, p) = (
                    365.0 * k as f64,
                    365.0 * (k as f64 + 1.0),
                    365.0 * (k as f64 + 1.0) + lag as f64,
                );
                want += 1.0e6 * ((df(s) / df(e) - 1.0) - rate * 1.0) * df(p);
            }
            assert!(
                (sw.npv(&c) - want).abs() < 1e-8,
                "lag {lag}: {} vs {want}",
                sw.npv(&c)
            );
        }
        // lag 0 reproduces the pre-existing construction (pay = end)
        let per0 = ois_periods(&b, 0, &all);
        assert!(per0.iter().all(|p| p.1 == p.2));
        let old = Swap {
            notional: 1.0e6,
            fixed_rate: rate,
            fixed: FixedLeg::from_dates(as_of, &per0, act365f),
            float: FloatLeg::from_dates(as_of, &per0, act365f, 1.0, 0.0, &|_| None),
            side: 1.0,
        };
        assert_eq!(
            old.npv(&c),
            Swap::ois(as_of, 1.0e6, rate, 1.0, &per0, act365f).npv(&c)
        );
        // a lag moves value: flat positive curve discounts the lagged flows less
        let s0 = Swap::ois(as_of, 1.0e6, rate, 1.0, &per0, act365f).npv(&c);
        let s2 = Swap::ois(as_of, 1.0e6, rate, 1.0, &ois_periods(&b, 2, &all), act365f).npv(&c);
        assert!(s0 != s2);
    }

    /// Bullet (single payment at maturity, lag 0): one period; at the fair rate the swap is worth zero.
    #[test]
    fn ois_bullet_single_payment_prices_at_par() {
        let c = CurvePair::ois(ZeroCurve::flat(0.025));
        let per = ois_periods(&[0, 730], 0, &|_| true);
        assert_eq!(per.len(), 1);
        let probe = Swap::ois(0, 1.0, 0.0, 1.0, &per, act365f);
        let fair = probe.fair_rate(&c);
        let sw = Swap::ois(0, 1.0e6, fair, 1.0, &per, act365f);
        assert!(sw.npv(&c).abs() < 1e-8);
        // closed form: fair simple rate over two years = (exp(z*T) - 1) / T
        assert!((fair - ((0.025f64 * 2.0).exp() - 1.0) / 2.0).abs() < 1e-14);
    }
}
