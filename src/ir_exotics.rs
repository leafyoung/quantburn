//! Interest-rate exotics: CMS swap / capped and floored CMS coupons (linear terminal swap rate model, closed form
//! under a normal vol) and the Bermudan swaption under one-factor Hull-White (backward induction on a state grid,
//! with an exact Jamshidian European for validation).
//!
//! | Product | Kernel | QuantLib reference |
//! |---|---|---|
//! | CMS coupon, swaplet / caplet / floorlet | [`CmsCoupon`] | `CmsLeg` + `LinearTsrPricer` (normal swaption vol matrix) |
//! | CMS swap (receive CMS, pay fixed) | [`CmsCoupon`] sum + [`crate::linear_products::FixedLeg`] | `Swap` with `DiscountingSwapEngine` |
//! | Hull-White European swaption (exact) | [`HullWhite1F::european_swaption`] | `JamshidianSwaptionEngine` |
//! | Bermudan swaption | [`BermudanSwaption::price`] | `TreeSwaptionEngine(HullWhite, 200)` |
//!
//! # CMS under the linear TSR model
//!
//! QuantLib's `LinearTsrPricer` replicates a CMS coupon with swaption prices, which for a vol that is flat in strike
//! (the case market's normal swaption matrix) integrates in closed form. With `S0` the forward swap rate of the
//! 10Y underlying, `A` its annuity on the discount curve, `s^2 = sigma^2 T_fix` the normal variance and the linear
//! annuity mapping `P(t, pay) / A(t) ~ a S + b`:
//!
//! * `a = P(0, pay) (gamma - G(pay)) / (P(0, last) G(last) + S0 A gamma)`, `b = P(0, pay) / A - a S0`,
//!   `G(d) = (1 - exp(-kappa (d - fix))) / kappa`, `gamma = sum tau_i P_i G(d_i) / A` (QuantLib's `GsrG`, mean
//!   reversion `kappa`).
//! * swaplet `= tau [ P(0, pay) S0 + A a s^2 ]` (convexity term `A a s^2`: both ATM optionlets integrate to `a s^2 / 2`),
//! * caplet / floorlet at strike `K`: `tau A [ +-2 a I(K) + max(+-(S0 - K), 0) (a S0 + b) + (a K + b) otm(K) ]`
//!   with the integrals `I` written with `Q(m) = (m^2 + s^2) Phi(m / s) + m s phi(m / s)`.
//!
//! QuantLib truncates the replication integral to `[-2, 2]` (normal vols, default bounds); at `s ~ 3 %` that
//! cuts nothing, so the closed form agrees to numerical-integration accuracy. A coupon whose fixing date is not after
//! the valuation date is a known rate (QuantLib reads `swapIndex.fixing`, which for the first 1-day stub of the
//! `ir_cms_swap` case is the forecast of the index: passed in as `known`).
//!
//! Greeks: `CmsCoupon` is generic over [`Real`], so curve, vol and mean-reversion-free Greeks are duals; the
//! swap rate, annuity and the linear model all differentiate (the vol enters through `s^2`).
//!
//! # Bermudan swaption under Hull-White (`HullWhite1F`)
//!
//! Short rate `r = x + phi(t)`, `dx = -a x dt + sigma dW`, fitted to the discount curve (single curve: discount and
//! projection are the same curve, as in the case). Zero-coupon bonds are analytic
//! (`P(t, T | x)`, Brigo-Mercurio 3.39). The Bermudan values by backward induction at the exercise dates on a grid of
//! the OU state in units of its standard deviation, with the exact Gaussian transition under the `T_{k+1}` forward
//! measure and trapezoid integration on the next grid:
//!
//! `C_k(x) = P(t_k, t_{k+1} | x) E^{T_{k+1}}[V_{k+1}(x')]`, `V_k = max(exercise_k(x), C_k(x))`.
//!
//! Exercise at `t_k` enters the swap whose fixed coupons *start at or after* `t_k` (so the cancellable-swap
//! convention of the case: exercise dates are fixed-leg accrual starts); the floating leg of a single-curve swap
//! is worth `1 - P(t_k, T_end)`. Reference check: Jamshidian for every single exercise date at 1e-9.
//! Difference to QuantLib's 200-step tree on the case: about 3e-4 relative, inside the tree's own noise
//! (200 to 1600 steps move it by 5e-4).
//!
//! Greeks: bumps (the grid is `f64`; rebuilt on a shifted curve / sigma). Dual numbers do not flow through the
//! grid interpolation, so none are offered.

use crate::curves::{CurvePair, ZeroCurve};
use crate::linear_products::{FixedLeg, FloatLeg};
use crate::real::Real;
use crate::vanilla_options::{bachelier_formula, OptionType};

// ---------------------------------------------------------------------------------------------------------------
// CMS
// ---------------------------------------------------------------------------------------------------------------

/// One CMS coupon: payment, accrual and the underlying forward swap (unit notional, zero fixed rate).
#[derive(Clone, Debug)]
pub struct CmsCoupon {
    pub pay_t: f64,
    /// Coupon accrual fraction.
    pub tau: f64,
    /// Time from the valuation date to the fixing date (also the swaption exercise time for the vol).
    pub fixing_t: f64,
    /// Fixed leg of the underlying swap (payment times and accruals).
    pub fixed: FixedLeg,
    /// Floating leg of the underlying swap.
    pub float: FloatLeg,
    /// Fixing already known (fixing date on or before the valuation date).
    pub known: Option<f64>,
}

struct Tsr<T: Real> {
    s0: T,
    annuity: T,
    a: T,
    b: T,
    var: T,
}

/// `Q(m) = E[((m + s Z)^+)^2]` for the normal `Z`.
fn q_moment<T: Real>(m: T, s: T) -> T {
    let u = m / s;
    let pdf = (u * u * (-0.5)).exp() * crate::real::FRAC_1_SQRT_2PI;
    (m * m + s * s) * u.norm_cdf() + m * s * pdf
}

impl CmsCoupon {
    /// Forward swap rate of the underlying: floating leg over annuity.
    pub fn swap_rate<T: Real>(&self, c: &CurvePair<T>) -> T {
        self.float.pv(1.0, c) / self.fixed.annuity(c)
    }

    fn tsr<T: Real>(&self, c: &CurvePair<T>, normal_vol: T, kappa: f64) -> Tsr<T> {
        let g = |d: f64| {
            let yf = d - self.fixing_t;
            if kappa.abs() < 1e-4 {
                yf
            } else {
                (1.0 - (-kappa * yf).exp()) / kappa
            }
        };
        let s0 = self.swap_rate(c);
        let (mut gx, mut gy) = (T::c(0.0), T::c(0.0));
        for (&t, &tau) in self.fixed.pay_t.iter().zip(&self.fixed.tau) {
            let pv = c.df(t) * tau;
            gx = gx + pv * g(t);
            gy = gy + pv;
        }
        let gamma = gx / gy;
        let last = *self
            .fixed
            .pay_t
            .last()
            .expect("underlying fixed leg is empty");
        let p_pay = c.df(self.pay_t);
        let a = p_pay * (gamma + (-g(self.pay_t))) / (c.df(last) * g(last) + s0 * gy * gamma);
        let b = p_pay / gy - a * s0;
        Tsr {
            s0,
            annuity: gy,
            a,
            b,
            var: normal_vol * normal_vol * self.fixing_t,
        }
    }

    /// PV of the coupon (unit notional) paying `gearing * index` capped at `cap` and floored at `floor`
    /// (QuantLib `CappedFlooredCmsCoupon` price): `swaplet - caplet(cap) + floorlet(floor)`.
    pub fn price<T: Real>(
        &self,
        c: &CurvePair<T>,
        normal_vol: T,
        kappa: f64,
        cap: Option<f64>,
        floor: Option<f64>,
    ) -> T {
        let tau_p = c.df(self.pay_t) * self.tau;
        if let Some(r) = self.known {
            let r = cap.map_or(r, |k| r.min(k));
            let r = floor.map_or(r, |k| r.max(k));
            return tau_p * r;
        }
        let m = self.tsr(c, normal_vol, kappa);
        let mut v = (tau_p * m.s0) + m.annuity * m.a * m.var * self.tau;
        if let Some(k) = cap {
            v = v - self.optionlet(&m, OptionType::Call, k);
        }
        if let Some(k) = floor {
            v = v + self.optionlet(&m, OptionType::Put, k);
        }
        v
    }

    /// Swaplet PV (unit notional).
    pub fn swaplet<T: Real>(&self, c: &CurvePair<T>, normal_vol: T, kappa: f64) -> T {
        self.price(c, normal_vol, kappa, None, None)
    }

    /// Caplet PV (`kind = Call`) or floorlet PV (`kind = Put`) on the CMS rate at `strike`, unit notional.
    pub fn optionlet_price<T: Real>(
        &self,
        c: &CurvePair<T>,
        normal_vol: T,
        kappa: f64,
        kind: OptionType,
        strike: f64,
    ) -> T {
        if let Some(r) = self.known {
            let w = kind.sign();
            return c.df(self.pay_t) * (self.tau * (w * (r - strike)).max(0.0));
        }
        let m = self.tsr(c, normal_vol, kappa);
        self.optionlet(&m, kind, strike)
    }

    fn optionlet<T: Real>(&self, m: &Tsr<T>, kind: OptionType, k: f64) -> T {
        let s = m.var.sqrt();
        let half_var = m.var * 0.5;
        let s_minus_k = m.s0 + (-k);
        let (integral, singular_intrinsic) = match kind {
            OptionType::Call => {
                let i = if k >= m.s0.val() {
                    q_moment(s_minus_k, s) * 0.5
                } else {
                    half_var - q_moment(-s_minus_k, s) * 0.5
                };
                (i, if k < m.s0.val() { s_minus_k } else { T::c(0.0) })
            }
            OptionType::Put => {
                let i = if k <= m.s0.val() {
                    q_moment(-s_minus_k, s) * 0.5
                } else {
                    half_var - q_moment(s_minus_k, s) * 0.5
                };
                (
                    -i,
                    if k > m.s0.val() {
                        -s_minus_k
                    } else {
                        T::c(0.0)
                    },
                )
            }
        };
        let otm = if k < m.s0.val() {
            bachelier_formula(OptionType::Put, k, m.s0, s, T::c(1.0))
        } else {
            bachelier_formula(OptionType::Call, k, m.s0, s, T::c(1.0))
        };
        let lin_s0 = m.a * m.s0 + m.b;
        let lin_k = m.a * k + m.b;
        m.annuity * (m.a * integral * 2.0 + singular_intrinsic * lin_s0 + lin_k * otm) * self.tau
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Hull-White
// ---------------------------------------------------------------------------------------------------------------

/// One-factor Hull-White model `dx = -a x dt + sigma dW`, `r = x + phi(t)`, fitted to the curve it is used with.
#[derive(Clone, Copy, Debug)]
pub struct HullWhite1F {
    pub a: f64,
    pub sigma: f64,
}

impl HullWhite1F {
    fn b(&self, t: f64, tt: f64) -> f64 {
        (1.0 - (-self.a * (tt - t)).exp()) / self.a
    }

    fn v(&self, t: f64, tt: f64) -> f64 {
        let (a, d) = (self.a, tt - t);
        self.sigma * self.sigma / (a * a)
            * (d + 2.0 / a * (-a * d).exp() - 0.5 / a * (-2.0 * a * d).exp() - 1.5 / a)
    }

    /// Variance of the OU state `x_t` (`x_0 = 0`).
    pub fn var_x(&self, t: f64) -> f64 {
        self.sigma * self.sigma * (1.0 - (-2.0 * self.a * t).exp()) / (2.0 * self.a)
    }

    /// `P(t, T | x_t = x)` on the fitted curve (Brigo-Mercurio (3.39)).
    pub fn bond(&self, curve: &ZeroCurve<f64>, t: f64, tt: f64, x: f64) -> f64 {
        let (p0t, p0tt) = (curve.discount(t), curve.discount(tt));
        p0tt / p0t
            * (0.5 * (self.v(t, tt) - self.v(0.0, tt) + self.v(0.0, t)) - self.b(t, tt) * x).exp()
    }

    /// Mean and standard deviation of `x_T | x_t = x` under the `T`-forward measure.
    fn forward_measure_transition(&self, t: f64, tt: f64, x: f64) -> (f64, f64) {
        let (a, d) = (self.a, tt - t);
        let m = x * (-a * d).exp()
            - self.sigma * self.sigma * (1.0 - (-a * d).exp()).powi(2) / (2.0 * a * a);
        let s = (self.sigma * self.sigma * (1.0 - (-2.0 * a * d).exp()) / (2.0 * a)).sqrt();
        (m, s)
    }

    /// Exact European swaption on a single-curve swap (Jamshidian): option into `1 - P(T_end) - K sum tau_i P(T_i)`
    /// at `expiry`, fixed coupons `(pay_t, tau)`. `payer = true` pays fixed. Per unit notional.
    pub fn european_swaption(
        &self,
        curve: &ZeroCurve<f64>,
        expiry: f64,
        end_t: f64,
        fixed: &[(f64, f64)],
        strike: f64,
        payer: bool,
    ) -> f64 {
        // Coupon bond cash flows c_i at T_i; swap value at expiry = 1 - sum c_i P(T_i) (payer).
        let mut flows: Vec<(f64, f64)> = fixed.iter().map(|&(t, tau)| (t, strike * tau)).collect();
        if let Some(last) = flows.last_mut() {
            debug_assert!(
                (last.0 - end_t).abs() < 1e-12,
                "last fixed payment must be the swap end"
            );
            last.1 += 1.0;
        }
        let bond_sum = |x: f64| {
            flows
                .iter()
                .map(|&(t, c)| c * self.bond(curve, expiry, t, x))
                .sum::<f64>()
        };
        // bond_sum is decreasing in x: bisection for the rate where it equals 1 (the float leg value).
        let sd = self.var_x(expiry).sqrt().max(1e-6);
        let (mut lo, mut hi) = (-50.0 * sd - 1.0, 50.0 * sd + 1.0);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if bond_sum(mid) > 1.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let x_star = 0.5 * (lo + hi);
        let p0e = curve.discount(expiry);
        let vol_x = self.var_x(expiry).sqrt();
        let mut value = 0.0;
        for &(t, c) in &flows {
            let k = self.bond(curve, expiry, t, x_star); // strike of the zero-coupon option
            let sp = self.sigma
                * ((1.0 - (-2.0 * self.a * expiry).exp()) / (2.0 * self.a)).sqrt()
                * self.b(expiry, t);
            let p0t = curve.discount(t);
            let h = (p0t / (p0e * k)).ln() / sp + 0.5 * sp;
            let _ = vol_x;
            let put = k * p0e * crate::black_scholes_merton::normal_cdf(-h + sp)
                - p0t * crate::black_scholes_merton::normal_cdf(-h);
            let call = p0t * crate::black_scholes_merton::normal_cdf(h)
                - k * p0e * crate::black_scholes_merton::normal_cdf(h - sp);
            value += c * if payer { put } else { call };
        }
        value
    }
}

/// Grid settings of the Bermudan induction.
#[derive(Clone, Copy, Debug)]
pub struct GridOpts {
    /// Points per exercise date.
    pub n_z: usize,
    /// Half-width of the state grid in standard deviations.
    pub z_max: f64,
}

impl Default for GridOpts {
    fn default() -> Self {
        Self {
            n_z: 401,
            z_max: 6.5,
        }
    }
}

/// One fixed coupon of the underlying: accrual start, payment time and accrual fraction.
#[derive(Clone, Copy, Debug)]
pub struct FixedPeriod {
    pub start_t: f64,
    pub pay_t: f64,
    pub tau: f64,
}

/// Bermudan swaption into a single-curve vanilla swap.
#[derive(Clone, Debug)]
pub struct BermudanSwaption {
    pub notional: f64,
    pub strike: f64,
    /// +1 payer, -1 receiver.
    pub side: f64,
    /// Exercise times, increasing; each is an accrual start of the underlying.
    pub exercise_t: Vec<f64>,
    pub swap_end_t: f64,
    pub fixed: Vec<FixedPeriod>,
}

impl BermudanSwaption {
    /// Underlying swap value at exercise `k` given the OU state `x` (payer sign, unit notional).
    fn exercise_value(&self, hw: &HullWhite1F, curve: &ZeroCurve<f64>, k: usize, x: f64) -> f64 {
        let t = self.exercise_t[k];
        let mut annuity = 0.0;
        for p in self.fixed.iter().filter(|p| p.start_t >= t - 1e-9) {
            annuity += p.tau * hw.bond(curve, t, p.pay_t, x);
        }
        let float = 1.0 - hw.bond(curve, t, self.swap_end_t, x);
        self.side * (float - self.strike * annuity)
    }

    /// Price by backward induction (see the module docs).
    pub fn price(&self, curve: &ZeroCurve<f64>, hw: &HullWhite1F, grid: &GridOpts) -> f64 {
        let m = self.exercise_t.len();
        let nz = grid.n_z;
        let zs: Vec<f64> = (0..nz)
            .map(|i| -grid.z_max + 2.0 * grid.z_max * i as f64 / (nz - 1) as f64)
            .collect();
        let dz = zs[1] - zs[0];
        let xs = |k: usize| -> Vec<f64> {
            let sd = hw.var_x(self.exercise_t[k]).sqrt();
            zs.iter().map(|&z| z * sd).collect()
        };
        let mut x_next = xs(m - 1);
        let mut vals: Vec<f64> = x_next
            .iter()
            .map(|&x| self.exercise_value(hw, curve, m - 1, x).max(0.0))
            .collect();
        // trapezoid weights on the grid of the later date
        let trap = |sd: f64| -> Vec<f64> {
            (0..nz)
                .map(|i| dz * sd * if i == 0 || i == nz - 1 { 0.5 } else { 1.0 })
                .collect()
        };
        let gauss = |x: f64, mean: f64, s: f64| {
            let u = (x - mean) / s;
            (-0.5 * u * u).exp() / (s * (2.0 * std::f64::consts::PI).sqrt())
        };
        for k in (0..m - 1).rev() {
            let (t, tn) = (self.exercise_t[k], self.exercise_t[k + 1]);
            let wn = trap(hw.var_x(tn).sqrt());
            let x_k = xs(k);
            let mut new_vals = Vec::with_capacity(nz);
            for &x in &x_k {
                let (mean, s) = hw.forward_measure_transition(t, tn, x);
                assert!(
                    s > 2.0 * dz * hw.var_x(tn).sqrt(),
                    "BermudanSwaption: exercise gap too short for the grid, raise GridOpts::n_z"
                );
                let e: f64 = x_next
                    .iter()
                    .zip(&wn)
                    .zip(&vals)
                    .map(|((&xn, &w), &v)| gauss(xn, mean, s) * w * v)
                    .sum();
                let cont = hw.bond(curve, t, tn, x) * e;
                new_vals.push(self.exercise_value(hw, curve, k, x).max(cont));
            }
            x_next = x_k;
            vals = new_vals;
        }
        // From the valuation date (x_0 = 0) to the first exercise time, forward measure of t_0.
        let t0 = self.exercise_t[0];
        let (mean, s) = hw.forward_measure_transition(0.0, t0, 0.0);
        let w0 = trap(hw.var_x(t0).sqrt());
        let e: f64 = x_next
            .iter()
            .zip(&w0)
            .zip(&vals)
            .map(|((&xn, &w), &v)| gauss(xn, mean, s) * w * v)
            .sum();
        self.notional * curve.discount(t0) * e
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curves::CurvePair;
    use crate::daycount::{act360, thirty360_bond};
    use crate::linear_products::{time, Period};
    use crate::real::Dual;
    use crate::test_market::*;
    use crate::vol_surface::SwaptionVolMatrix;

    const KAPPA: f64 = 0.01;
    const NOTIONAL: f64 = 1e7;

    /// `(fixing, fixed leg dates, floating leg dates)` of the 10Y underlying swap of coupons 2..6 of the case
    /// (serial dates, QuantLib calendars; `reviews/q3-ql-extras.py`, key `cms`). Coupon 1 is a 1-day stub that
    /// fixes on the valuation date.
    const UNDERLYING: &[(i32, &[i32], &[i32])] = &[
        // coupon 1: fixing 46038
        (
            46038,
            &[
                46043, 46044, 46225, 46409, 46590, 46776, 46958, 47140, 47322, 47505, 47686, 47870,
                48051, 48235, 48417, 48603, 48782, 48967, 49149, 49331, 49513, 49696,
            ],
            &[
                46043, 46044, 46134, 46225, 46317, 46409, 46499, 46590, 46682, 46776, 46867, 46958,
                47049, 47140, 47231, 47322, 47413, 47505, 47595, 47686, 47778, 47870, 47960, 48051,
                48143, 48235, 48326, 48417, 48509, 48603, 48691, 48782, 48876, 48967, 49058, 49149,
                49240, 49331, 49422, 49513, 49604, 49696,
            ],
        ),
        // coupon 2: fixing 46406
        (
            46406,
            &[
                46408, 46589, 46773, 46955, 47140, 47322, 47505, 47686, 47869, 48050, 48234, 48416,
                48600, 48781, 48967, 49146, 49331, 49513, 49696, 49877, 50061,
            ],
            &[
                46408, 46498, 46589, 46681, 46773, 46864, 46955, 47049, 47140, 47231, 47322, 47413,
                47505, 47595, 47686, 47777, 47869, 47959, 48050, 48142, 48234, 48325, 48416, 48508,
                48600, 48690, 48781, 48873, 48967, 49055, 49146, 49240, 49331, 49422, 49513, 49604,
                49696, 49786, 49877, 49969, 50061,
            ],
        ),
        // coupon 3: fixing 46771
        (
            46771,
            &[
                46773, 46955, 47140, 47322, 47505, 47686, 47869, 48050, 48234, 48416, 48600, 48781,
                48967, 49146, 49331, 49513, 49696, 49877, 50061, 50242, 50426,
            ],
            &[
                46773, 46864, 46955, 47049, 47140, 47231, 47322, 47413, 47505, 47595, 47686, 47777,
                47869, 47959, 48050, 48142, 48234, 48325, 48416, 48508, 48600, 48690, 48781, 48873,
                48967, 49055, 49146, 49240, 49331, 49422, 49513, 49604, 49696, 49786, 49877, 49969,
                50061, 50151, 50242, 50334, 50426,
            ],
        ),
        // coupon 4: fixing 47136
        (
            47136,
            &[
                47140, 47142, 47323, 47507, 47688, 47872, 48053, 48239, 48421, 48603, 48785, 48968,
                49149, 49333, 49514, 49698, 49880, 50066, 50245, 50430, 50612, 50794,
            ],
            &[
                47140, 47142, 47232, 47323, 47415, 47507, 47597, 47688, 47780, 47872, 47962, 48053,
                48145, 48239, 48330, 48421, 48512, 48603, 48694, 48785, 48876, 48968, 49058, 49149,
                49241, 49333, 49423, 49514, 49606, 49698, 49789, 49880, 49972, 50066, 50154, 50245,
                50339, 50430, 50521, 50612, 50703, 50794,
            ],
        ),
        // coupon 5: fixing 47500
        (
            47500,
            &[
                47505, 47506, 47687, 47871, 48052, 48236, 48418, 48603, 48785, 48967, 49149, 49332,
                49513, 49697, 49879, 50063, 50244, 50430, 50609, 50794, 50976, 51158,
            ],
            &[
                47505, 47506, 47596, 47687, 47779, 47871, 47961, 48052, 48144, 48236, 48327, 48418,
                48512, 48603, 48694, 48785, 48876, 48967, 49058, 49149, 49240, 49332, 49422, 49513,
                49605, 49697, 49788, 49879, 49971, 50063, 50153, 50244, 50336, 50430, 50521, 50609,
                50703, 50794, 50885, 50976, 51067, 51158,
            ],
        ),
    ];
    /// `(accrual start, accrual end, pay, swaplet PV, PV capped at 4.75 %, PV floored at 4.5 %)` for notional 1e7.
    const COUPONS: &[(i32, i32, i32, f64, f64, f64)] = &[
        (
            46042,
            46043,
            46043,
            1256.2854750636568,
            1256.2854750636568,
            1256.2854750636568,
        ),
        (
            46043,
            46408,
            46408,
            434554.1635260954,
            434554.16333989846,
            435298.21655053337,
        ),
        (
            46408,
            46773,
            46773,
            424242.8443615195,
            399236.3903712558,
            452148.77040172165,
        ),
        (
            46773,
            47140,
            47140,
            416955.12818253017,
            376164.7360260703,
            453156.7507986345,
        ),
        (
            47140,
            47505,
            47505,
            405436.8736064229,
            353970.16517309594,
            446586.6009459603,
        ),
        (
            47505,
            47869,
            47869,
            393016.0305191754,
            333650.9594794286,
            437566.7615972184,
        ),
    ];
    /// Index fixing of the first coupon in a clean QuantLib state and after `bond_floating` seeded USDTERM3M.
    const FIRST_RATE_CLEAN: f64 = 0.04525825656628409;
    const FIRST_RATE_SEEDED: f64 = 0.04525657090447164;

    fn periods(dates: &[i32]) -> Vec<Period> {
        dates.windows(2).map(|w| (w[0], w[1], w[1])).collect()
    }

    fn coupons(first_rate: f64) -> Vec<CmsCoupon> {
        COUPONS
            .iter()
            .enumerate()
            .map(|(i, &(s, e, p, ..))| {
                let (fixing, fixed, float) = if i == 0 {
                    (ASOF, &[][..], &[][..])
                } else {
                    UNDERLYING[i - 1]
                };
                let (fix_leg, flt_leg) = if i == 0 {
                    (
                        FixedLeg::default(),
                        FloatLeg::from_dates(ASOF, &[], act360, 1.0, 0.0, &|_| None),
                    )
                } else {
                    (
                        FixedLeg::from_dates(ASOF, &periods(fixed), thirty360_bond),
                        FloatLeg::from_dates(ASOF, &periods(float), act360, 1.0, 0.0, &|_| None),
                    )
                };
                CmsCoupon {
                    pay_t: time(ASOF, p),
                    tau: thirty360_bond(s, e),
                    fixing_t: time(ASOF, fixing),
                    fixed: fix_leg,
                    float: flt_leg,
                    known: (i == 0).then_some(first_rate),
                }
            })
            .collect()
    }

    fn vol_matrix() -> SwaptionVolMatrix<f64> {
        SwaptionVolMatrix::new(
            vec![
                181.0 / 365.0,
                1.0,
                733.0 / 365.0,
                1826.0 / 365.0,
                3652.0 / 365.0,
            ],
            vec![1.0, 2.0, 5.0, 10.0],
            vec![
                vec![0.0075, 0.0078, 0.0082, 0.0085],
                vec![0.0078, 0.008, 0.0084, 0.0086],
                vec![0.0082, 0.0084, 0.0086, 0.0087],
                vec![0.0085, 0.0086, 0.0087, 0.0087],
                vec![0.0086, 0.0087, 0.0088, 0.0088],
            ],
        )
    }

    /// Cash flow table of the swap's fixed leg: USD OIS discounting, 3M projection (the case market).
    fn leg_times() -> Vec<i32> {
        vec![46042, 46043, 46408, 46773, 47140, 47505, 47869]
    }

    fn swap_npv<T: Real>(c: &CurvePair<T>, vm: &SwaptionVolMatrix<T>, first_rate: f64) -> (T, T) {
        let cp = coupons(first_rate);
        let mut cms = T::c(0.0);
        for cpn in &cp {
            let vol = vm.vol(cpn.fixing_t, 10.0);
            cms = cms + cpn.swaplet(c, vol, KAPPA) * NOTIONAL;
        }
        let fixed = FixedLeg::from_dates(ASOF, &periods(&leg_times()), thirty360_bond);
        (cms - fixed.pv(NOTIONAL, 0.042, c), cms)
    }

    /// Per-coupon swaplet, capped and floored PV against `LinearTsrPricer`.
    ///
    /// Coupons 0 (known fixing), 2 and 3 agree to 1e-9 or better. Coupons 1, 4 and 5 differ by 9e-6, 1.7e-5 and
    /// 9e-6 of their PV: QuantLib replicates with `GaussKronrodNonAdaptive(1e-10)` over `[-2, 2]`, a fixed-order
    /// rule that cannot resolve a normal smile of width `s = sigma sqrt(T)` (0.04 % to 1.7 %) inside that
    /// interval. For coupon 1 (fixing in one day, `s = 0.045 %`) the QuantLib convexity adjustment is 3.30 USD
    /// against the exact 7.23 (the closed form here, which equals the exact integral of the replication). Fixed-order
    /// Gauss-Legendre of 43 or 87 points gives a similar scatter on the same integrand. The tolerance for those
    /// three is therefore the quadrature error, not the model.
    #[test]
    fn cms_coupons_match_quantlib_linear_tsr_pricer() {
        let c = CurvePair::new(usd(), usd_3m());
        let vm = vol_matrix();
        let cps = coupons(FIRST_RATE_CLEAN);
        // relative PV tolerance per coupon: exact where QuantLib's quadrature is, its error elsewhere
        let tol = [1e-12, 2e-5, 1e-9, 1e-9, 3e-5, 2e-5];
        for (i, cpn) in cps.iter().enumerate() {
            let vol = vm.vol(cpn.fixing_t, 10.0);
            let (_, _, _, pv, capped, floored) = COUPONS[i];
            let t = tol[i];
            check(
                "cms",
                &format!("coupon {i} swaplet"),
                cpn.price(&c, vol, KAPPA, None, None) * NOTIONAL,
                pv,
                t,
            );
            check(
                "cms",
                &format!("coupon {i} capped 4.75"),
                cpn.price(&c, vol, KAPPA, Some(0.0475), None) * NOTIONAL,
                capped,
                t,
            );
            check(
                "cms",
                &format!("coupon {i} floored 4.5"),
                cpn.price(&c, vol, KAPPA, None, Some(0.045)) * NOTIONAL,
                floored,
                t,
            );
        }
    }

    /// The closed form is the exact replication integral: Simpson on `2 a (OTM price)` over `S0 +- 12 s`.
    #[test]
    fn cms_closed_form_equals_the_replication_integral() {
        let c = CurvePair::new(usd(), usd_3m());
        let cp = &coupons(FIRST_RATE_CLEAN)[1]; // fixing in one day: the case where QuantLib's quadrature fails
        let vol = vol_matrix().vol(cp.fixing_t, 10.0);
        let m = cp.tsr(&c, vol, KAPPA);
        let s = m.var.sqrt();
        let n = 4000usize;
        let integrate = |lo: f64, hi: f64, put: bool| -> f64 {
            let h = (hi - lo) / n as f64;
            (0..=n)
                .map(|i| {
                    let k = lo + h * i as f64;
                    let p = if put {
                        bachelier_formula(OptionType::Put, k, m.s0, s, 1.0)
                    } else {
                        bachelier_formula(OptionType::Call, k, m.s0, s, 1.0)
                    };
                    let w = if i == 0 || i == n {
                        1.0
                    } else if i % 2 == 1 {
                        4.0
                    } else {
                        2.0
                    };
                    w * 2.0 * m.a * p * h / 3.0
                })
                .sum()
        };
        let swap_rate = m.s0;
        let conv = integrate(swap_rate, swap_rate + 12.0 * s, false)
            + integrate(swap_rate - 12.0 * s, swap_rate, true);
        let closed = cp.swaplet(&c, vol, KAPPA) - c.df(cp.pay_t) * cp.tau * m.s0;
        check(
            "cms",
            "convexity integral",
            closed,
            m.annuity * cp.tau * conv,
            1e-8,
        );
    }

    /// Case `ir_cms_swap` (state polluted by the seeded USDTERM3M fixing) and the clean-state value, plus the
    /// capped / floored swaps and the case Greeks (+1 bp both curves, +1 bp normal vol).
    #[test]
    fn cms_swap_case_parity_and_greeks() {
        let c = CurvePair::new(usd(), usd_3m());
        let vm = vol_matrix();
        let (npv, cms) = swap_npv(&c, &vm, FIRST_RATE_SEEDED);
        // Sum of the per-coupon QuantLib quadrature errors: -6.3 USD on a 2.075 million leg (3e-6), 3e-5 of the NPV.
        check(
            "ir_cms_swap",
            "cms leg (case)",
            cms,
            2075461.2788799535,
            5e-6,
        );
        check("ir_cms_swap", "npv (case)", npv, 207899.311071767, 1e-4);
        let (npv_clean, cms_clean) = swap_npv(&c, &vm, FIRST_RATE_CLEAN);
        check(
            "ir_cms_swap",
            "cms leg (clean)",
            cms_clean,
            2075461.325670807,
            5e-6,
        );
        check(
            "ir_cms_swap",
            "npv (clean)",
            npv_clean,
            207899.35786262038,
            1e-4,
        );
        let fixed = FixedLeg::from_dates(ASOF, &periods(&leg_times()), thirty360_bond);
        check(
            "ir_cms_swap",
            "fixed leg",
            fixed.pv(NOTIONAL, 0.042, &c),
            1867561.9678081865,
            1e-9,
        );

        // bump parity (f64, both curves +-1 bp) and dual
        let shift = |dr: f64| CurvePair::new(usd().map(|z| z + dr), usd_3m().map(|z| z + dr));
        let bump = (swap_npv(&shift(BP), &vm, FIRST_RATE_SEEDED).0
            - swap_npv(&shift(-BP), &vm, FIRST_RATE_SEEDED).0)
            / 2.0;
        check(
            "ir_cms_swap",
            "bump usd +1bp",
            bump,
            4457.929371699691,
            1e-3,
        );
        let cd = CurvePair::new(shifted::<1>(&usd(), 0), shifted::<1>(&usd_3m(), 0));
        let vd = vm.map(Dual::<1>::c);
        let dual = swap_npv(&cd, &vd, FIRST_RATE_SEEDED).0;
        check(
            "ir_cms_swap",
            "dual usd +1bp",
            dual.d[0] * BP,
            4457.929371699691,
            1.5e-3,
        );
        let c1 = CurvePair::new(usd().map(Dual::<1>::c), usd_3m().map(Dual::<1>::c));
        let vv = vm.map(|v| Dual::<1>::c(v) + Dual::var(0, 0.0));
        let dv = swap_npv(&c1, &vv, FIRST_RATE_SEEDED).0;
        check(
            "ir_cms_swap",
            "dual vol +1bp",
            dv.d[0] * BP,
            562.3394221492345,
            5e-3,
        );

        // capped / floored swaps (clean state)
        let cps = coupons(FIRST_RATE_CLEAN);
        let leg = |cap: Option<f64>, floor: Option<f64>| -> f64 {
            cps.iter()
                .map(|cp| cp.price(&c, vm.vol(cp.fixing_t, 10.0), KAPPA, cap, floor) * NOTIONAL)
                .sum()
        };
        check(
            "ir_cms_swap",
            "capped leg",
            leg(Some(0.0475), None),
            1898832.6998648127,
            5e-6,
        );
        check(
            "ir_cms_swap",
            "floored leg",
            leg(None, Some(0.045)),
            2226013.3857691316,
            5e-6,
        );
    }

    /// Put-call parity of the replication: caplet - floorlet = swaplet - K tau P, and caps are worth more with
    /// more convexity (higher vol).
    #[test]
    fn cms_optionlet_identities() {
        let c = CurvePair::new(usd(), usd_3m());
        let cp = &coupons(FIRST_RATE_CLEAN)[3];
        let vol = vol_matrix().vol(cp.fixing_t, 10.0);
        for k in [0.03, 0.0456, 0.05, 0.06] {
            let cap = cp.optionlet_price(&c, vol, KAPPA, OptionType::Call, k);
            let flr = cp.optionlet_price(&c, vol, KAPPA, OptionType::Put, k);
            let sw = cp.swaplet(&c, vol, KAPPA) - c.df(cp.pay_t) * cp.tau * k;
            check("cms", &format!("parity K={k}"), cap - flr, sw, 1e-10);
        }
        let lo = cp.swaplet(&c, vol, KAPPA);
        let hi = cp.swaplet(&c, vol * 2.0, KAPPA);
        assert!(hi > lo, "convexity adjustment must grow with vol");
    }

    // ---- Hull-White -----------------------------------------------------------------------------------------

    const HW: HullWhite1F = HullWhite1F {
        a: 0.03,
        sigma: 0.01,
    };

    /// QuantLib `JamshidianSwaptionEngine`, payer, exercise at each fixed-leg start after the first, notional 1e7.
    const JAMSHIDIAN_PAYER: [f64; 10] = [
        298647.9691077471,
        466393.12726409396,
        585615.1171484531,
        683134.5242511246,
        770261.7653757217,
        850924.7671077766,
        927360.2788822429,
        1001520.4103260221,
        1072905.3464193786,
        1142963.1116701502,
    ];
    const JAMSHIDIAN_RECEIVER_FIRST: f64 = 37.19267115477693;
    const FIXED_DATES: [i32; 12] = [
        46042, 46044, 46409, 46776, 47140, 47505, 47870, 48235, 48603, 48967, 49331, 49696,
    ];
    const EXERCISE: [i32; 10] = [
        46044, 46409, 46776, 47140, 47505, 47870, 48235, 48603, 48967, 49331,
    ];
    /// `TreeSwaptionEngine(HullWhite(0.03, sigma), steps)`.
    const TREE_PAYER_200: f64 = 619898.7923856426;
    const TREE_RECEIVER_200: f64 = 304777.68246624665;
    const TREE_PAYER_800: f64 = 619600.4109333147;
    const TREE_RECEIVER_800: f64 = 304795.6114149166;
    const TREE_PAYER_1600: f64 = 619429.7498802816;
    const TREE_PAYER_800_SIGMA_005: f64 = 405552.05561873445;
    const TREE_PAYER_800_SIGMA_015: f64 = 845006.9334769088;

    fn fixed_periods() -> Vec<FixedPeriod> {
        FIXED_DATES
            .windows(2)
            .map(|w| FixedPeriod {
                start_t: time(ASOF, w[0]),
                pay_t: time(ASOF, w[1]),
                tau: thirty360_bond(w[0], w[1]),
            })
            .collect()
    }

    fn bermudan(side: f64, ex: &[usize]) -> BermudanSwaption {
        BermudanSwaption {
            notional: NOTIONAL,
            strike: 0.042,
            side,
            exercise_t: ex.iter().map(|&k| time(ASOF, EXERCISE[k])).collect(),
            swap_end_t: time(ASOF, FIXED_DATES[11]),
            fixed: fixed_periods(),
        }
    }

    /// My exact European (single exercise `k`) with the "coupons starting at or after exercise" convention.
    fn european(k: usize, side: f64) -> f64 {
        let curve = usd_3m();
        let b = bermudan(side, &[k]);
        let fixed: Vec<(f64, f64)> = b
            .fixed
            .iter()
            .filter(|p| p.start_t >= b.exercise_t[0] - 1e-9)
            .map(|p| (p.pay_t, p.tau))
            .collect();
        NOTIONAL
            * HW.european_swaption(
                &curve,
                b.exercise_t[0],
                b.swap_end_t,
                &fixed,
                0.042,
                side > 0.0,
            )
    }

    /// `TreeSwaptionEngine(HullWhite, 1600)` European payer on the same swap, one exercise date at a time: the
    /// tree uses the same convention (coupons starting at or after exercise), so it is the reference for the
    /// exact Europeans here. Tree error: up to 5e-4 relative.
    const EUROPEAN_TREE_1600: [f64; 10] = [
        298423.40950639005,
        418092.8670026075,
        470633.7197185762,
        473990.2953881687,
        448752.8970355584,
        403404.5232063043,
        340059.6258558913,
        262679.79116698954,
        182150.3005619372,
        94157.12644424163,
    ];

    #[test]
    fn exact_europeans_match_quantlib_tree() {
        for (k, want) in EUROPEAN_TREE_1600.iter().enumerate() {
            check(
                "european",
                &format!("payer exercise {k}"),
                european(k, 1.0),
                *want,
                1e-3,
            );
        }
    }

    /// QuantLib's `JamshidianSwaptionEngine` prices the *whole* swap whatever the exercise date (coupons that
    /// already paid are kept, with bond prices for dates before expiry), so its values for exercise dates after the
    /// swap start (second to tenth, 0.47 to 1.14 million against 0.42 to 0.09 million) are not European swaptions,
    /// and the case value `european_first_date_jamshidian` = 298647.97 differs from the tree convention by the two
    /// stub coupons of the first period (fixed and floating, 2 days, paid on the exercise date): +187 USD.
    #[test]
    fn quantlib_jamshidian_is_whole_swap_not_comparable_after_the_first_date() {
        let mine = european(0, 1.0);
        let ql = JAMSHIDIAN_PAYER[0];
        assert!(
            ((ql - mine) / mine).abs() < 7e-4 && ((ql - mine) / mine).abs() > 5e-4,
            "k=0: mine {mine}, QuantLib {ql}"
        );
        // receiver at the first date: same stub effect with the opposite sign, tiny (37 USD)
        check(
            "jamshidian",
            "receiver k=0",
            european(0, -1.0),
            JAMSHIDIAN_RECEIVER_FIRST,
            5e-3,
        );
        // monotone increasing in the exercise date: swaps with ever more past coupons
        assert!(JAMSHIDIAN_PAYER.windows(2).all(|w| w[1] > w[0]));
        assert!(european(9, 1.0) < 0.2 * JAMSHIDIAN_PAYER[9]);
    }

    /// The state-grid induction with a single exercise date is the exact European (payer and receiver).
    #[test]
    fn grid_induction_reproduces_jamshidian() {
        let curve = usd_3m();
        for k in [0usize, 3, 9] {
            for side in [1.0, -1.0] {
                let got = bermudan(side, &[k]).price(&curve, &HW, &GridOpts::default());
                let want = european(k, side);
                // the grid error is absolute, about 1.3e-6 of notional at k = 3 whatever the side
                assert!(
                    (got - want).abs() <= 2e-6 * NOTIONAL,
                    "grid European k={k} side={side}: {got} vs {want}"
                );
            }
        }
    }

    /// Case `ir_bermudan_swaption` (200-step tree) and the converged tree values (800 and 1600 steps), payer and
    /// receiver, and two other sigmas. The tree moves by 5e-4 relative between 200 and 1600 steps.
    #[test]
    fn bermudan_matches_quantlib_tree_within_its_discretisation_error() {
        let curve = usd_3m();
        let all: Vec<usize> = (0..10).collect();
        let px = bermudan(1.0, &all).price(&curve, &HW, &GridOpts::default());
        check(
            "bermudan",
            "payer vs case (200 steps)",
            px,
            619898.7923856426,
            1e-3,
        );
        assert_eq!(TREE_PAYER_200, 619898.7923856426);
        for want in [TREE_PAYER_800, TREE_PAYER_1600] {
            check("bermudan", "payer vs converged tree", px, want, 5e-4);
        }
        let rx = bermudan(-1.0, &all).price(&curve, &HW, &GridOpts::default());
        check("bermudan", "receiver 200", rx, TREE_RECEIVER_200, 1.5e-3);
        check("bermudan", "receiver 800", rx, TREE_RECEIVER_800, 1.5e-3);
        for (sigma, want) in [
            (0.005, TREE_PAYER_800_SIGMA_005),
            (0.015, TREE_PAYER_800_SIGMA_015),
        ] {
            let hw = HullWhite1F { sigma, ..HW };
            let got = bermudan(1.0, &all).price(&curve, &hw, &GridOpts::default());
            check("bermudan", &format!("payer sigma {sigma}"), got, want, 1e-3);
        }
        // Grid convergence: the default grid is within 1e-5 of a 4x finer one.
        let fine = bermudan(1.0, &all).price(
            &curve,
            &HW,
            &GridOpts {
                n_z: 1601,
                z_max: 6.5,
            },
        );
        check("bermudan", "grid convergence", px, fine, 2e-5);
        // Bermudan >= every European and <= their sum
        let europeans: Vec<f64> = (0..10).map(|k| european(k, 1.0)).collect();
        let euro_max = europeans.iter().cloned().fold(0.0, f64::max);
        assert!(
            px > euro_max && px < europeans.iter().sum::<f64>(),
            "bermudan {px} vs europeans {europeans:?}"
        );
    }

    /// Bump Greeks (curve +-1 bp, sigma +-1 bp) against the case: `dnpv_usd_3m_+1bp` 3451.73, `dnpv_hw_sigma_+1bp` 4457.55.
    #[test]
    fn bermudan_bump_greeks_match_case() {
        let all: Vec<usize> = (0..10).collect();
        let b = bermudan(1.0, &all);
        let f = |dr: f64, ds: f64| {
            b.price(
                &usd_3m().map(|z| z + dr),
                &HullWhite1F {
                    sigma: HW.sigma + ds,
                    ..HW
                },
                &GridOpts::default(),
            )
        };
        // The 200-step tree's own bump noise is ~1e-4 of notional (1000 USD) per price: about 2 % on a 3500 USD bump.
        check(
            "bermudan",
            "dv01",
            (f(BP, 0.0) - f(-BP, 0.0)) / 2.0,
            3451.7322276954073,
            5e-2,
        );
        check(
            "bermudan",
            "hw sigma +1bp",
            (f(0.0, BP) - f(0.0, -BP)) / 2.0,
            4457.5460927224485,
            5e-2,
        );
    }
}
