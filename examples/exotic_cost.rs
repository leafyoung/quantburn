//! Cost model of the Q3 exotic kernels: time per price (and per Monte-Carlo path) on representative contracts.
//!
//! Run in release mode, single thread:
//!
//! ```text
//! cargo run --release --example exotic_cost
//! ```
//!
//! Prints a markdown table (`product | kernel | time per price | notes`). Inputs are synthetic but sized like the
//! reference cases (10Y underlying swaps, 12 monthly fixings, 20 quarterly premium dates, 10 annual exercises).

use quantburn::{
    barrier_options::{
        barrier_option, barrier_pde, binary_barrier, digital_option, BarrierSpec, BarrierType,
        BinaryBarrierSpec, Bsm, DigitalPayout,
    },
    credit_exotics::{prob_nth_default, Quad, Tranche},
    curves::{CurvePair, HazardCurve, ZeroCurve},
    ir_exotics::{BermudanSwaption, CmsCoupon, FixedPeriod, GridOpts, HullWhite1F},
    linear_products::{FixedLeg, FloatLeg},
    mc_products::{
        asian_arithmetic_mc, autocall_mc, geometric_asian_curve, geometric_asian_quantlib,
        Autocall, LognormalMarket, McConfig,
    },
    real::{Dual, Real},
    vanilla_options::OptionType,
};
use std::hint::black_box;
use std::time::Instant;

/// Median-of-5 wall time of `f` in seconds per call, after a warm-up, with `reps` calls per sample.
fn time<R>(reps: usize, mut f: impl FnMut() -> R) -> f64 {
    for _ in 0..reps.min(3) {
        black_box(f());
    }
    let mut samples: Vec<f64> = (0..5)
        .map(|_| {
            let t0 = Instant::now();
            for _ in 0..reps {
                black_box(f());
            }
            t0.elapsed().as_secs_f64() / reps as f64
        })
        .collect();
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[2]
}

fn fmt(s: f64) -> String {
    if s < 1e-6 {
        format!("{:.0} ns", s * 1e9)
    } else if s < 1e-3 {
        format!("{:.2} us", s * 1e6)
    } else if s < 1.0 {
        format!("{:.2} ms", s * 1e3)
    } else {
        format!("{s:.2} s")
    }
}

fn row(product: &str, kernel: &str, t: f64, note: &str) {
    println!("| {product} | {kernel} | {} | {note} |", fmt(t));
}

fn curve() -> ZeroCurve<f64> {
    ZeroCurve::new(
        vec![0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0],
        vec![
            0.043, 0.0425, 0.0415, 0.04, 0.039, 0.0392, 0.04, 0.041, 0.042, 0.043, 0.0425,
        ],
    )
}

fn main() {
    println!("| Product | Kernel | Time per price | Notes |");
    println!("|---|---|---|---|");

    // ---- barrier / digital (EQ market of the cases)
    let b = Bsm {
        spot: 100.0,
        t: 1.0,
        df_r: (-0.04_f64).exp(),
        df_q: (-0.015_f64).exp(),
        vol: 0.21,
    };
    let spec = BarrierSpec {
        kind: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        strike: 100.0,
        barrier: 85.0,
        rebate: 0.0,
    };
    row(
        "EQ/FX barrier",
        "barrier_option f64",
        time(200_000, || barrier_option(&spec, &b)),
        "closed form, all 8 type/strike branches",
    );
    let bd = Bsm::<Dual<2>> {
        spot: Dual::var(0, 100.0),
        t: 1.0,
        df_r: Dual::c(b.df_r),
        df_q: Dual::c(b.df_q),
        vol: Dual::var(1, 0.21),
    };
    row(
        "EQ/FX barrier",
        "barrier_option Dual<2>",
        time(100_000, || barrier_option(&spec, &bd)),
        "price + spot and vol Greeks",
    );
    row(
        "EQ/FX barrier",
        "barrier_pde 800x400",
        time(20, || {
            barrier_pde(
                OptionType::Call,
                BarrierType::DownOut,
                100.0,
                100.0,
                85.0,
                1.0,
                0.04,
                0.015,
                0.21,
                800,
                400,
            )
        }),
        "Crank-Nicolson cross-check, not for production",
    );
    row(
        "FX/EQ digital",
        "digital_option f64",
        time(500_000, || {
            digital_option(OptionType::Call, DigitalPayout::Cash(1.0), 100.0, &b)
        }),
        "cash-or-nothing, closed form",
    );
    let bb = BinaryBarrierSpec {
        kind: OptionType::Call,
        barrier_type: BarrierType::DownIn,
        payout: DigitalPayout::Cash(1.0),
        strike: 100.0,
        barrier: 85.0,
    };
    row(
        "binary barrier",
        "binary_barrier f64",
        time(200_000, || binary_barrier(&bb, &b)),
        "payoff at expiry",
    );

    // ---- Asian / autocall
    let m = LognormalMarket {
        spot: 100.0,
        carry: ZeroCurve::flat(0.015),
        disc: curve(),
        vol: 0.21,
    };
    let times: Vec<f64> = (1..=12).map(|i| i as f64 / 12.0).collect();
    row(
        "EQ/CM Asian",
        "geometric_asian_curve",
        time(100_000, || {
            geometric_asian_curve(OptionType::Call, 100.0, &times, &m)
        }),
        "analytic, curve-consistent",
    );
    row(
        "EQ/CM Asian",
        "geometric_asian_quantlib",
        time(100_000, || {
            geometric_asian_quantlib(OptionType::Call, 100.0, &times, &m)
        }),
        "analytic, QuantLib convention",
    );
    let pairs = 1 << 14;
    let cfg = McConfig {
        pairs,
        seed: 42,
        control_variate: true,
    };
    let t_mc = time(5, || {
        asian_arithmetic_mc(OptionType::Call, 100.0, &times, &m, &cfg)
    });
    let se = asian_arithmetic_mc(OptionType::Call, 100.0, &times, &m, &cfg);
    row(
        "EQ/CM Asian",
        &format!("asian_arithmetic_mc f64, {} paths", 2 * pairs),
        t_mc,
        &format!(
            "{:.0} ns/path, SE {:.1e} ({:.1e} of price) with control variate; SE ~ 1/sqrt(paths)",
            t_mc / (2 * pairs) as f64 * 1e9,
            se.std_err,
            se.std_err / se.price
        ),
    );
    let md = LognormalMarket::<Dual<3>> {
        spot: Dual::var(0, 100.0),
        carry: ZeroCurve::flat(Dual::c(0.015)),
        disc: curve().map(|z| Dual::<3>::c(z) + Dual::var(2, 0.0)),
        vol: Dual::var(1, 0.21),
    };
    let t_mcd = time(3, || {
        asian_arithmetic_mc(OptionType::Call, 100.0, &times, &md, &cfg)
    });
    row(
        "EQ/CM Asian",
        &format!("asian_arithmetic_mc Dual<3>, {} paths", 2 * pairs),
        t_mcd,
        &format!(
            "pathwise delta, vega, rho; {:.1}x the f64 cost",
            t_mcd / t_mc
        ),
    );
    let spec_ac = Autocall {
        notional: 1e6,
        obs_t: vec![1.0, 2.0, 3.0],
        initial: 100.0,
        autocall_level: 1.0,
        coupon_per_year: 0.08,
        knock_in_level: 0.7,
    };
    let cfg_ac = McConfig {
        pairs,
        seed: 42,
        control_variate: false,
    };
    let t_ac = time(5, || autocall_mc(&spec_ac, &m, &cfg_ac));
    let r = autocall_mc(&spec_ac, &m, &cfg_ac);
    row(
        "EQ autocall",
        &format!("autocall_mc f64, {} paths", 2 * pairs),
        t_ac,
        &format!("{:.0} ns/path, SE {:.0} on 1e6 notional ({:.1e}); bump Greeks need 2 more runs per factor", t_ac / (2 * pairs) as f64 * 1e9, r.std_err, r.std_err / r.price),
    );

    // ---- IR: CMS swap (10 coupons, 10Y underlying: 20 fixed + 40 float coupons each) and Bermudan
    let cp = CurvePair::new(curve(), curve().map(|z| z + 0.003));
    let coupons: Vec<CmsCoupon> = (1..=10)
        .map(|i| {
            let f = i as f64;
            let fixed = FixedLeg {
                pay_t: (1..=20).map(|j| f + 0.5 * j as f64).collect(),
                tau: vec![0.5; 20],
            };
            let float = FloatLeg {
                pay_t: (1..=40).map(|j| f + 0.25 * j as f64).collect(),
                start_t: (0..40).map(|j| f + 0.25 * j as f64).collect(),
                end_t: (1..=40).map(|j| f + 0.25 * j as f64).collect(),
                tau: vec![0.25; 40],
                known: vec![None; 40],
                gearing: 1.0,
                spread: 0.0,
            };
            CmsCoupon {
                pay_t: f + 1.0,
                tau: 1.0,
                fixing_t: f,
                fixed,
                float,
                known: None,
            }
        })
        .collect();
    let t_cms = time(2000, || {
        coupons
            .iter()
            .map(|c| c.swaplet(&cp, 0.0085, 0.01))
            .sum::<f64>()
    });
    row(
        "IR CMS swap",
        "10 swaplets f64",
        t_cms,
        &format!(
            "{} per coupon (60-flow underlying); capped/floored adds one optionlet",
            fmt(t_cms / 10.0)
        ),
    );
    let cpd = CurvePair::new(
        curve().map(|z| Dual::<1>::c(z) + Dual::var(0, 0.0)),
        curve().map(|z| Dual::<1>::c(z + 0.003) + Dual::var(0, 0.0)),
    );
    let t_cmsd = time(1000, || {
        coupons
            .iter()
            .map(|c| c.swaplet(&cpd, Dual::<1>::c(0.0085), 0.01))
            .fold(Dual::<1>::c(0.0), |a, b| a + b)
    });
    row(
        "IR CMS swap",
        "10 swaplets Dual<1>",
        t_cmsd,
        &format!("parallel DV01 in one pass; {:.1}x", t_cmsd / t_cms),
    );

    let hw = HullWhite1F {
        a: 0.03,
        sigma: 0.01,
    };
    let berm = BermudanSwaption {
        notional: 1e7,
        strike: 0.042,
        side: 1.0,
        exercise_t: (1..=10).map(|i| i as f64).collect(),
        swap_end_t: 20.0,
        fixed: (1..=20)
            .map(|i| FixedPeriod {
                start_t: 0.5 * (i - 1) as f64 + 0.5,
                pay_t: 0.5 * i as f64 + 0.5,
                tau: 0.5,
            })
            .collect(),
    };
    let berm = BermudanSwaption {
        exercise_t: (1..=10).map(|i| i as f64).collect(),
        ..berm
    };
    let hw_curve = curve();
    let t_b = time(3, || berm.price(&hw_curve, &hw, &GridOpts::default()));
    row(
        "IR Bermudan swaption",
        "BermudanSwaption::price, 10 exercises, 401 grid",
        t_b,
        "backward induction O(n_z^2 x exercises); bump Greeks cost one more price per factor",
    );
    let t_bc = time(3, || {
        berm.price(
            &hw_curve,
            &hw,
            &GridOpts {
                n_z: 201,
                z_max: 6.0,
            },
        )
    });
    row(
        "IR Bermudan swaption",
        "same, 201 grid",
        t_bc,
        "coarser grid, not separately validated (401 is within 2e-5 of 1601)",
    );
    let fixed: Vec<(f64, f64)> = (1..=20).map(|i| (0.5 * i as f64 + 0.5, 0.5)).collect();
    row(
        "IR European swaption (HW)",
        "european_swaption (Jamshidian)",
        time(2000, || {
            hw.european_swaption(&hw_curve, 1.0, 10.5, &fixed, 0.042, true)
        }),
        "exact; 200-step bisection for the critical state",
    );

    // ---- credit
    let hazard = HazardCurve::new(
        vec![1.0, 3.0, 5.0, 7.0, 10.0],
        vec![0.012, 0.015, 0.018, 0.02, 0.021],
    );
    let tr = Tranche::quarterly(1e7, 0.03, 0.07, 0.05, 5.0);
    let quad = Quad::new(96);
    let t_tr = time(2000, || {
        tr.legs_lhp(&hazard, &curve(), 0.3, 0.4, &quad).npv()
    });
    row(
        "CR tranche (LHP)",
        "Tranche::legs_lhp f64, 96 nodes x 20 dates",
        t_tr,
        "closed-form loss distribution",
    );
    let hd = hazard.map(|x| Dual::<3>::c(x) + Dual::var(0, 0.0));
    let cd = curve().map(|z| Dual::<3>::c(z) + Dual::var(1, 0.0));
    let t_trd = time(500, || {
        tr.legs_lhp(&hd, &cd, Dual::var(2, 0.3), 0.4, &quad).npv()
    });
    row(
        "CR tranche (LHP)",
        "legs_lhp Dual<3>",
        t_trd,
        &format!(
            "hazard, rate, correlation Greeks in one pass; {:.1}x",
            t_trd / t_tr
        ),
    );
    let t_fin = time(20, || {
        tr.legs_finite(&hazard, &curve(), 0.3, 0.4, 125, &quad)
            .npv()
    });
    row(
        "CR tranche (125 names)",
        "Tranche::legs_finite",
        t_fin,
        "conditional binomial, 96 nodes x 20 dates x 126 loss states",
    );
    row(
        "CR 3rd-to-default of 5",
        "prob_nth_default",
        time(20_000, || prob_nth_default(0.05, 0.3, 5, 3, &quad)),
        "one date; a 20-date leg is 20x",
    );
}
