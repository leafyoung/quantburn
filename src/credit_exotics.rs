//! Credit exotics under the one-factor Gaussian copula with a homogeneous pool: CDO tranche (large-pool
//! limit and finite pool) and nth-to-default basket. **Made up**: QuantLib has `SyntheticCDO` +
//! `GaussianLHPLossModel` in C++ but no Python binding, so the reference is the deterministic numpy tranche of the
//! `cr_tranche` case. The finite-pool and basket kernels have no QuantLib reference; their tests use numbers from
//! the same copula recipe in numpy/scipy (`reviews/q3-ql-extras.py`) and analytic limits.
//!
//! # Spec
//!
//! Single-name default probability `pd(t) = 1 - S(t)` from the hazard curve; asset correlation `rho`, recovery `R`
//! for every name. Conditional on the market factor `x ~ N(0, 1)`,
//!
//! `p(t | x) = Phi((Phi^-1(pd(t)) - sqrt(rho) x) / sqrt(1 - rho))`,
//!
//! integrated with the Gauss-Hermite rule [`crate::normal_tools::normal_nodes`] (96 nodes in the case).
//!
//! * Large pool (LHP): pool loss `(1 - R) p(t | x)`, tranche loss fraction
//!   `clip(L - a, 0, d - a) / (d - a)`, expected tranche loss `ETL(t) = sum_j w_j (...)`.
//! * Finite pool of `n` names: the number of defaults is `Binomial(n, p(t | x))` given `x`; loss `(1 - R) k / n`.
//! * nth-to-default: `P(N(t) >= nth)` from the same binomial mixture.
//!
//! Legs are discretised on the premium grid `t_1 < ... < t_m` with accrual `dt_i = t_i - t_{i-1}` and
//! discount `P(t_i)` (defaults are paid at the end of the period, premium on the average outstanding notional):
//!
//! `protection = sum_i P(t_i) (E_i - E_{i-1}) * N_tr`, `premium = spread sum_i P(t_i) dt_i (1 - (E_i + E_{i-1}) / 2) N_tr`,
//!
//! `E_i` the expected tranche loss fraction (or `P(N >= nth)` for the basket) and `N_tr` the tranche notional
//! `(d - a) * pool` (or the name notional for the basket). NPV is for the protection buyer.
//!
//! Everything is generic over [`Real`]: hazards, discount curve, correlation and spread may carry dual
//! derivatives. The clip is piecewise linear, so the dual derivative is the exact pathwise derivative of the
//! quadrature sum. Greeks per product: tranche dual hazard and rate (`1bp` parallel bumps match the case within the
//! central-difference error), basket the same.

use crate::curves::{HazardCurve, ZeroCurve};
use crate::normal_tools::{norm_inv, normal_nodes};
use crate::real::Real;

/// Gauss-Hermite nodes and weights for the market factor.
#[derive(Clone, Debug)]
pub struct Quad {
    pub x: Vec<f64>,
    pub w: Vec<f64>,
}

impl Quad {
    pub fn new(n: usize) -> Self {
        let (x, w) = normal_nodes(n);
        Self { x, w }
    }
}

/// Conditional default probabilities `p(t | x_j)` at every quadrature node.
fn conditional_pd<T: Real>(pd: T, rho: T, quad: &Quad) -> Vec<T> {
    // pd <= 0 (zero hazard, or h t below machine epsilon) and pd >= 1 are limits, not inputs of the inverse CDF
    if pd.val() <= 0.0 {
        return vec![T::c(0.0); quad.x.len()];
    }
    if pd.val() >= 1.0 {
        return vec![T::c(1.0); quad.x.len()];
    }
    let c = norm_inv(pd);
    let sqrt_rho = rho.sqrt();
    let inv_sd = T::c(1.0) / (T::c(1.0) + (-rho)).sqrt();
    quad.x
        .iter()
        .map(|&x| ((c - sqrt_rho * x) * inv_sd).norm_cdf())
        .collect()
}

/// `clip(x, 0, hi)` with the dual derivative of the branch taken.
fn clip<T: Real>(x: T, hi: f64) -> T {
    if x.val() <= 0.0 {
        T::c(0.0)
    } else if x.val() >= hi {
        T::c(hi)
    } else {
        x
    }
}

/// Expected tranche loss fraction in the large-pool limit, `pd` the single-name default probability at the date.
pub fn etl_lhp<T: Real>(pd: T, rho: T, recovery: f64, attach: f64, detach: f64, quad: &Quad) -> T {
    let width = detach - attach;
    let mut e = T::c(0.0);
    for (p, &w) in conditional_pd(pd, rho, quad).into_iter().zip(&quad.w) {
        let loss = p * (1.0 - recovery);
        e = e + clip(loss + (-attach), width) * (w / width);
    }
    e
}

/// `Binomial(n, p)` mass function at `0..=n`, in log space. Nodes with `p` at the numerical 0 or 1 put all
/// their mass on `k = 0` or `k = n`.
fn binomial_pmf<T: Real>(n: usize, p: T) -> Vec<T> {
    let mut pmf = vec![T::c(0.0); n + 1];
    if p.val() < 1e-300 {
        pmf[0] = T::c(1.0);
        return pmf;
    }
    if p.val() > 1.0 - 1e-16 {
        pmf[n] = T::c(1.0);
        return pmf;
    }
    let lp = p.ln();
    let lq = (T::c(1.0) + (-p)).ln();
    let mut ln_choose = 0.0; // ln C(n, k), updated incrementally
    for (k, slot) in pmf.iter_mut().enumerate() {
        if k > 0 {
            ln_choose += ((n - k + 1) as f64).ln() - (k as f64).ln();
        }
        *slot = (lp * (k as f64) + lq * ((n - k) as f64) + ln_choose).exp();
    }
    pmf
}

/// Expected tranche loss fraction of a finite homogeneous pool of `n_names`.
pub fn etl_finite<T: Real>(
    pd: T,
    rho: T,
    recovery: f64,
    attach: f64,
    detach: f64,
    n_names: usize,
    quad: &Quad,
) -> T {
    let width = detach - attach;
    // tranche loss fraction after k defaults (constant per k)
    let tl: Vec<f64> = (0..=n_names)
        .map(|k| ((1.0 - recovery) * k as f64 / n_names as f64 - attach).clamp(0.0, width) / width)
        .collect();
    let mut e = T::c(0.0);
    for (p, &w) in conditional_pd(pd, rho, quad).into_iter().zip(&quad.w) {
        let pmf = binomial_pmf(n_names, p);
        let mut s = T::c(0.0);
        for (m, &t) in pmf.iter().zip(&tl) {
            s = s + *m * t;
        }
        e = e + s * w;
    }
    e
}

/// `P(N(t) >= nth)` among `n_names` identical names.
pub fn prob_nth_default<T: Real>(pd: T, rho: T, n_names: usize, nth: usize, quad: &Quad) -> T {
    assert!(
        nth >= 1 && nth <= n_names,
        "prob_nth_default: 1 <= nth <= n_names"
    );
    let mut e = T::c(0.0);
    for (p, &w) in conditional_pd(pd, rho, quad).into_iter().zip(&quad.w) {
        let pmf = binomial_pmf(n_names, p);
        let mut s = T::c(0.0);
        for m in &pmf[nth..] {
            s = s + *m;
        }
        e = e + s * w;
    }
    e
}

/// Protection and premium legs (both positive) and the buyer NPV.
#[derive(Clone, Copy, Debug)]
pub struct Legs<T: Real> {
    pub protection: T,
    pub premium: T,
}

impl<T: Real> Legs<T> {
    /// Protection buyer: protection minus premium.
    pub fn npv(&self) -> T {
        self.protection - self.premium
    }
}

/// Discretise the two legs on `pay_t` given the expected loss function `loss(t)` (0 at `t = 0`).
fn legs_from<T: Real>(
    pay_t: &[f64],
    notional: f64,
    spread: f64,
    disc: &ZeroCurve<T>,
    mut loss: impl FnMut(f64) -> T,
) -> Legs<T> {
    let (mut prot, mut prem) = (T::c(0.0), T::c(0.0));
    let (mut prev_t, mut prev_e) = (0.0, T::c(0.0));
    for &t in pay_t {
        let e = loss(t);
        let df = disc.discount(t);
        prot = prot + df * (e - prev_e);
        prem = prem + df * (T::c(1.0) + (e + prev_e) * (-0.5)) * (t - prev_t);
        prev_t = t;
        prev_e = e;
    }
    Legs {
        protection: prot * notional,
        premium: prem * (notional * spread),
    }
}

/// CDO tranche `[attach, detach]` on a homogeneous pool.
#[derive(Clone, Debug)]
pub struct Tranche {
    pub pool_notional: f64,
    pub attach: f64,
    pub detach: f64,
    pub running_spread: f64,
    /// Premium dates in years, e.g. quarterly `0.25, 0.5, ..., 5.0`.
    pub pay_t: Vec<f64>,
}

impl Tranche {
    /// Quarterly premium grid to `years` (the case: `linspace(0.25, 5, 20)`).
    pub fn quarterly(
        pool_notional: f64,
        attach: f64,
        detach: f64,
        running_spread: f64,
        years: f64,
    ) -> Self {
        let n = (years * 4.0) as usize;
        Self {
            pool_notional,
            attach,
            detach,
            running_spread,
            pay_t: (1..=n).map(|i| 0.25 * i as f64).collect(),
        }
    }

    fn tranche_notional(&self) -> f64 {
        (self.detach - self.attach) * self.pool_notional
    }

    /// Large-pool legs. Reference: the `cr_tranche` case generator (made-up numpy).
    pub fn legs_lhp<T: Real>(
        &self,
        hazard: &HazardCurve<T>,
        disc: &ZeroCurve<T>,
        rho: T,
        recovery: f64,
        quad: &Quad,
    ) -> Legs<T> {
        legs_from(
            &self.pay_t,
            self.tranche_notional(),
            self.running_spread,
            disc,
            |t| {
                let pd = T::c(1.0) + (-hazard.survival(t));
                etl_lhp(pd, rho, recovery, self.attach, self.detach, quad)
            },
        )
    }

    /// Finite-pool legs (`n_names` identical names).
    pub fn legs_finite<T: Real>(
        &self,
        hazard: &HazardCurve<T>,
        disc: &ZeroCurve<T>,
        rho: T,
        recovery: f64,
        n_names: usize,
        quad: &Quad,
    ) -> Legs<T> {
        legs_from(
            &self.pay_t,
            self.tranche_notional(),
            self.running_spread,
            disc,
            |t| {
                let pd = T::c(1.0) + (-hazard.survival(t));
                etl_finite(pd, rho, recovery, self.attach, self.detach, n_names, quad)
            },
        )
    }
}

/// nth-to-default basket swap on `n_names` identical names; the protection pays `(1 - R) * name_notional` at
/// the nth default, the premium accrues on `name_notional` until then.
#[derive(Clone, Debug)]
pub struct NthToDefault {
    pub name_notional: f64,
    pub n_names: usize,
    pub nth: usize,
    pub running_spread: f64,
    pub pay_t: Vec<f64>,
}

impl NthToDefault {
    pub fn legs<T: Real>(
        &self,
        hazard: &HazardCurve<T>,
        disc: &ZeroCurve<T>,
        rho: T,
        recovery: f64,
        quad: &Quad,
    ) -> Legs<T> {
        let mut l = legs_from(
            &self.pay_t,
            self.name_notional,
            self.running_spread,
            disc,
            |t| {
                let pd = T::c(1.0) + (-hazard.survival(t));
                prob_nth_default(pd, rho, self.n_names, self.nth, quad)
            },
        );
        l.protection = l.protection * (1.0 - recovery);
        l
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real::Dual;
    use crate::test_market::*;

    #[test]
    fn degenerate_default_probabilities_do_not_panic() {
        // zero hazard (pd = 0) and an absurdly high hazard (pd rounds to 1) used to hit the norm_inv_cdf assert
        let quad = Quad::new(24);
        let disc = ZeroCurve::flat(0.03_f64);
        let tr = Tranche::quarterly(1e8, 0.03, 0.07, 0.05, 2.0);
        let zero = HazardCurve::new(vec![1.0], vec![0.0_f64]);
        let l = tr.legs_lhp(&zero, &disc, 0.3, 0.4, &quad);
        assert_eq!(l.protection, 0.0);
        let l = tr.legs_finite(&zero, &disc, 0.3, 0.4, 50, &quad);
        assert_eq!(l.protection, 0.0);
        let boom = HazardCurve::new(vec![1.0], vec![1e4_f64]);
        let l = tr.legs_lhp(&boom, &disc, 0.3, 0.4, &quad);
        assert!(l.protection.is_finite() && l.protection > 0.0);
        assert!(prob_nth_default(0.0_f64, 0.3, 10, 2, &quad) == 0.0);
        assert!((prob_nth_default(1.0_f64, 0.3, 10, 2, &quad) - 1.0).abs() < 1e-12);
    }

    fn hazard() -> HazardCurve<f64> {
        HazardCurve::new(
            vec![1.0, 3.0, 5.0, 7.0, 10.0],
            vec![0.012, 0.015, 0.018, 0.02, 0.021],
        )
    }

    fn case_tranche() -> Tranche {
        Tranche::quarterly(1e7, 0.03, 0.07, 0.05, 5.0)
    }

    /// Case `cr_tranche`: NPV, protection and premium legs (numpy, 96 Hermite nodes).
    #[test]
    fn lhp_tranche_matches_the_case() {
        let q = Quad::new(96);
        let l = case_tranche().legs_lhp(&hazard(), &usd(), 0.3, 0.4, &q);
        check(
            "cr_tranche",
            "protection",
            l.protection,
            112010.91518071735,
            1e-9,
        );
        check("cr_tranche", "premium", l.premium, 79026.52643580633, 1e-9);
        check("cr_tranche", "npv", l.npv(), 32984.38874491102, 1e-9);
    }

    /// Dual hazard and USD parallel shifts reproduce the case's 1 bp central differences (O(h^2) apart).
    #[test]
    fn lhp_tranche_dual_greeks_match_case_bumps() {
        let q = Quad::new(96);
        let h = hazard();
        let hd = h.map(|x| Dual::<3>::c(x) + Dual::var(0, 0.0));
        let dd = shifted::<3>(&usd(), 1);
        let rho = Dual::<3>::var(2, 0.3);
        let npv = case_tranche().legs_lhp(&hd, &dd, rho, 0.4, &q).npv();
        check("cr_tranche", "dual npv", npv.v, 32984.38874491102, 1e-9);
        // The f64 central difference of the same kernel is the case number; the exact derivative is O(h^2) away.
        let bump = |dh: f64, dr: f64| {
            case_tranche()
                .legs_lhp(&h.map(|x| x + dh), &usd().map(|z| z + dr), 0.3, 0.4, &q)
                .npv()
        };
        check(
            "cr_tranche",
            "bump hazard",
            (bump(BP, 0.0) - bump(-BP, 0.0)) / 2.0,
            1091.5289354574998,
            1e-9,
        );
        check(
            "cr_tranche",
            "bump usd",
            (bump(0.0, BP) - bump(0.0, -BP)) / 2.0,
            -14.727382431272417,
            1e-9,
        );
        check(
            "cr_tranche",
            "dual hazard +1bp",
            npv.d[0] * BP,
            1091.5289354574998,
            2e-4,
        );
        check(
            "cr_tranche",
            "dual usd +1bp",
            npv.d[1] * BP,
            -14.727382431272417,
            2e-4,
        );
        // correlation delta against a central difference
        let f = |r: f64| case_tranche().legs_lhp(&h, &usd(), r, 0.4, &q).npv();
        let fd = (f(0.3 + 1e-5) - f(0.3 - 1e-5)) / 2e-5;
        check("cr_tranche", "dual rho", npv.d[2], fd, 1e-6);
    }

    /// `(t, LHP ETL)`, `(t, 100-name ETL)`, `(t, 125-name ETL)` from numpy / scipy with the same nodes.
    #[test]
    fn expected_tranche_loss_matches_numpy() {
        let q = Quad::new(96);
        let h = hazard();
        let pd = |t: f64| 1.0 - h.survival(t);
        check("pd", "1y", pd(1.0), 0.011928287138069482, 1e-12);
        check("pd", "3y", pd(3.0), 0.04113021942751549, 1e-12);
        check("pd", "5y", pd(5.0), 0.07503557345646072, 1e-12);
        for (t, lhp, f100, f125) in [
            (
                1.0,
                0.025482458357188698,
                0.029077559142172704,
                0.028475764031519784,
            ),
            (
                3.0,
                0.15386897244889253,
                0.15949247882895276,
                0.15878643508242454,
            ),
            (
                5.0,
                0.3156941051139543,
                0.31500625645368285,
                0.31517538087918856,
            ),
        ] {
            check(
                "etl",
                "lhp",
                etl_lhp(pd(t), 0.3, 0.4, 0.03, 0.07, &q),
                lhp,
                1e-9,
            );
            check(
                "etl",
                "100",
                etl_finite(pd(t), 0.3, 0.4, 0.03, 0.07, 100, &q),
                f100,
                1e-9,
            );
            check(
                "etl",
                "125",
                etl_finite(pd(t), 0.3, 0.4, 0.03, 0.07, 125, &q),
                f125,
                1e-9,
            );
        }
    }

    /// Tranche loss fractions of a complete capital structure add up to the pool's expected loss, and a large
    /// finite pool approaches the large-pool limit.
    #[test]
    fn structure_identities() {
        let q = Quad::new(96);
        let pd = 0.075;
        let (r, rho) = (0.4, 0.3);
        let parts = [(0.0, 0.03), (0.03, 0.07), (0.07, 1.0)];
        let total: f64 = parts
            .iter()
            .map(|&(a, d)| (d - a) * etl_lhp(pd, rho, r, a, d, &q))
            .sum();
        check("identity", "sum of tranches", total, (1.0 - r) * pd, 1e-8);
        let lhp = etl_lhp(pd, rho, r, 0.03, 0.07, &q);
        let big = etl_finite(pd, rho, r, 0.03, 0.07, 1500, &q);
        assert!((big - lhp).abs() < 3e-3, "finite 1500 {big} vs lhp {lhp}");
    }

    #[test]
    fn nth_to_default_probabilities_and_independence_limit() {
        let q = Quad::new(96);
        let h = hazard();
        let pd = |t: f64| 1.0 - h.survival(t);
        check(
            "ntd",
            "3rd of 5 at 1y",
            prob_nth_default(pd(1.0), 0.3, 5, 3, &q),
            0.0007163882738723296,
            1e-9,
        );
        check(
            "ntd",
            "3rd of 5 at 5y",
            prob_nth_default(pd(5.0), 0.3, 5, 3, &q),
            0.021008551258804967,
            1e-9,
        );
        check(
            "ntd",
            "1st of 10 at 1y",
            prob_nth_default(pd(1.0), 0.3, 10, 1, &q),
            0.09491649020574988,
            1e-9,
        );
        check(
            "ntd",
            "1st of 10 at 5y",
            prob_nth_default(pd(5.0), 0.3, 10, 1, &q),
            0.4102993899863781,
            1e-9,
        );
        // rho -> 0: first to default = 1 - (1 - pd)^n
        let indep = prob_nth_default(pd(5.0), 1e-12, 10, 1, &q);
        check(
            "ntd",
            "independence",
            indep,
            1.0 - (1.0 - pd(5.0)).powi(10),
            1e-8,
        );
        // more correlation -> fewer first defaults, more nth
        assert!(
            prob_nth_default(pd(5.0), 0.6, 10, 1, &q) < prob_nth_default(pd(5.0), 0.1, 10, 1, &q)
        );
        assert!(
            prob_nth_default(pd(5.0), 0.6, 10, 5, &q) > prob_nth_default(pd(5.0), 0.1, 10, 5, &q)
        );
    }

    #[test]
    fn basket_legs_are_consistent_and_have_dual_greeks() {
        let q = Quad::new(96);
        let b = NthToDefault {
            name_notional: 1e6,
            n_names: 5,
            nth: 1,
            running_spread: 0.05,
            pay_t: (1..=20).map(|i| 0.25 * i as f64).collect(),
        };
        let h = hazard();
        let l = b.legs(&h, &usd(), 0.3, 0.4, &q);
        assert!(l.protection > 0.0 && l.premium > 0.0);
        // Dual hazard bump against central difference (parallel).
        let hd = h.map(|x| Dual::<1>::c(x) + Dual::var(0, 0.0));
        let n = b
            .legs(&hd, &usd().map(Dual::<1>::c), Dual::c(0.3), 0.4, &q)
            .npv();
        let f = |s: f64| b.legs(&h.map(|x| x + s), &usd(), 0.3, 0.4, &q).npv();
        let fd = (f(1e-6) - f(-1e-6)) / 2e-6;
        check("ntd", "dual hazard", n.d[0], fd, 1e-6);
        // First-to-default protects more than 2nd-to-default.
        let b2 = NthToDefault {
            nth: 2,
            ..b.clone()
        };
        assert!(b2.legs(&h, &usd(), 0.3, 0.4, &q).protection < l.protection);
    }
}
