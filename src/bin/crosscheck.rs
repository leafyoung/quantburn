//! Cross-check runner: reads a case file (JSON) and prices every case with
//! quantcandle, emitting results as JSON on stdout.
//!
//! Case format (runtime-agnostic, shared with the cross-check suite):
//! { "cases": [ { "id": "...", "model": "<model>", "params": { ... } } ] }
//! Output:
//! { "backend": "...", "results": [ { "id", "ok", "price"? , "values"?, "error"? } ] }
//!
//! Models: bsm, binomial, heston_cf, heston_mc, vasicek_zcb, cir_zcb,
//! hull_white_zcb, black_karasinski_zcb, american_option, bermudan_option,
//! asian_option, black76, sabr_iv, sabr_price, digital_option,
//! barrier_option, lookback_option, chooser_option, bond_zero_coupon,
//! fx_forward, ir_swap, swaption, fx_option, barrier_bsm, digital_bsm, asian_mc, autocall_mc, cr_tranche, bond_coupon, bond_callable, bond_putable, greeks_european, var, es.
//!
//! Usage: crosscheck [--backend cpu|mkl] < cases.json

use quantburn::{
    american_option::american_option,
    asian_option::asian_option,
    bermudan_option::bermudan_option,
    binomial_tree_model::price_binomial_tree,
    black_scholes_merton::black_scholes_merton,
    bond_pricer::{callable_bond, coupon_bond, putable_bond, zero_coupon_bond},
    cir::zero_coupon_bond_price as cir_zcb,
    exotics,
    expected_shortfall::calculate_es,
    greeks::{
        asian_option_greeks, barrier_option_greeks, basket_option_greeks, european_option_greeks,
    },
    heston::{characteristic_function_price, monte_carlo_option_price, HestonParams},
    hull_white::HullWhiteModel,
    sabr::{
        black76_price, hagan_lognormal_implied_volatility, option_price as sabr_option_price,
        SabrParams,
    },
    var::calculate_var,
    vasicek::zero_coupon_bond_price as vasicek_zcb,
};
use quantburn::{
    barrier_options::{
        barrier_option, digital_option, BarrierSpec, BarrierType, Bsm, DigitalPayout,
    },
    credit_exotics::{Quad, Tranche},
    curves::HazardCurve,
    mc_products::{
        asian_arithmetic_mc, autocall_mc, geometric_asian_curve, Autocall, LognormalMarket,
        McConfig,
    },
};
use quantburn::{
    curves::{CurvePair, ZeroCurve},
    linear_products::{fx_forward_npv, FixedLeg, FloatLeg, FxForward, Swap},
    vanilla_options::{bsm_greeks, european_option_zero, OptionType, Swaption},
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::Read;

#[derive(Deserialize)]
struct CaseFile {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    model: String,
    params: serde_json::Value,
}

#[derive(serde::Serialize)]
struct CaseResult {
    id: String,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    price: Option<f64>,
    /// Multi-output cases (e.g. greeks); empty for scalar cases.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    values: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn scalar(price: f64) -> Result<CaseResult, String> {
    Ok(CaseResult {
        id: String::new(),
        ok: true,
        price: Some(price),
        values: BTreeMap::new(),
        error: None,
    })
}

/// Discount / projection curves and the fixed / floating legs of a swap from pre-derived cash-flow times
/// (shared by `ir_swap` and `swaption`; both curves use `curve_times`).
fn swap_legs(p: &serde_json::Value) -> Result<(CurvePair<f64>, FixedLeg, FloatLeg), String> {
    let times = array_of(p, "curve_times")?;
    let pair = CurvePair::new(
        ZeroCurve::new(times.clone(), array_of(p, "disc_zeros")?),
        ZeroCurve::new(times, array_of(p, "proj_zeros")?),
    );
    let (start_t, end_t) = (array_of(p, "float_start_t")?, array_of(p, "float_end_t")?);
    let n = start_t.len();
    let fixed = FixedLeg {
        pay_t: array_of(p, "fixed_pay_t")?,
        tau: array_of(p, "fixed_tau")?,
    };
    let float = FloatLeg {
        pay_t: end_t.clone(),
        start_t,
        end_t,
        tau: array_of(p, "float_tau")?,
        known: vec![None; n],
        gearing: 1.0,
        spread: opt_f64(p, "float_spread", 0.0),
    };
    Ok((pair, fixed, float))
}

fn option_type_of(p: &serde_json::Value) -> Result<OptionType, String> {
    match opt_str(p, "option_type", "call") {
        "call" => Ok(OptionType::Call),
        "put" => Ok(OptionType::Put),
        other => Err(format!("option_type must be call or put, got {other}")),
    }
}

fn f64_of(v: &serde_json::Value, key: &str) -> Result<f64, String> {
    v.get(key)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| format!("missing or non-numeric param '{key}'"))
}

fn usize_of(v: &serde_json::Value, key: &str) -> Result<usize, String> {
    v.get(key)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .ok_or_else(|| format!("missing or invalid integer param '{key}'"))
}

fn i64_of(v: &serde_json::Value, key: &str) -> Result<i64, String> {
    v.get(key)
        .and_then(|x| x.as_i64())
        .ok_or_else(|| format!("missing or invalid integer param '{key}'"))
}

fn str_of<'a>(v: &'a serde_json::Value, key: &str) -> Result<&'a str, String> {
    v.get(key)
        .and_then(|x| x.as_str())
        .ok_or_else(|| format!("missing or non-string param '{key}'"))
}

fn array_of(v: &serde_json::Value, key: &str) -> Result<Vec<f64>, String> {
    v.get(key)
        .and_then(|x| x.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
        .ok_or_else(|| format!("missing or non-array param '{key}'"))
}

fn opt_f64(v: &serde_json::Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(|x| x.as_f64()).unwrap_or(default)
}

fn opt_usize(v: &serde_json::Value, key: &str, default: usize) -> usize {
    v.get(key)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .unwrap_or(default)
}

fn opt_str<'a>(v: &'a serde_json::Value, key: &str, default: &'a str) -> &'a str {
    v.get(key).and_then(|x| x.as_str()).unwrap_or(default)
}

fn opt_shift(v: &serde_json::Value) -> Option<f64> {
    v.get("shift").and_then(|x| x.as_f64())
}

fn opt_seed(v: &serde_json::Value) -> u64 {
    v.get("seed").and_then(|x| x.as_u64()).unwrap_or(2007)
}

fn sabr_params(p: &serde_json::Value) -> Result<SabrParams, String> {
    Ok(SabrParams {
        alpha: f64_of(p, "alpha")?,
        beta: f64_of(p, "beta")?,
        rho: f64_of(p, "rho")?,
        nu: f64_of(p, "nu")?,
        f0: f64_of(p, "f0")?,
        shift: opt_f64(p, "shift", 0.0),
    })
}

fn price_heston_params(p: &serde_json::Value) -> Result<HestonParams, String> {
    Ok(HestonParams {
        kappa: f64_of(p, "kappa")?,
        theta: f64_of(p, "theta")?,
        sigma_v: f64_of(p, "sigma_v")?,
        rho: f64_of(p, "rho")?,
        v0: f64_of(p, "v0")?,
        mu: opt_f64(p, "mu", 0.0),
    })
}

fn price_case(model: &str, p: &serde_json::Value) -> Result<CaseResult, String> {
    match model {
        "bsm" => scalar(black_scholes_merton(
            str_of(p, "option_type")?,
            str_of(p, "option_style")?,
            f64_of(p, "spot")?,
            f64_of(p, "strike")?,
            f64_of(p, "expiry")?,
            f64_of(p, "volatility")?,
            f64_of(p, "rate")?,
            f64_of(p, "dividend")?,
        )),
        "binomial" => scalar(price_binomial_tree(
            str_of(p, "option_type")?,
            str_of(p, "option_style")?,
            f64_of(p, "spot")?,
            f64_of(p, "strike")?,
            f64_of(p, "expiry")?,
            f64_of(p, "volatility")?,
            f64_of(p, "rate")?,
            usize_of(p, "steps")?,
            None,
        )),
        "heston_cf" => {
            let params = price_heston_params(p)?;
            scalar(characteristic_function_price(
                params,
                f64_of(p, "spot")?,
                f64_of(p, "strike")?,
                f64_of(p, "expiry")?,
                f64_of(p, "rate")?,
                str_of(p, "option_type")?,
                f64_of(p, "dividend")?,
                opt_f64(p, "integration_limit", 100.0),
                opt_usize(p, "integration_points", 2000),
            ))
        }
        "heston_mc" => {
            let params = price_heston_params(p)?;
            scalar(monte_carlo_option_price(
                params,
                f64_of(p, "spot")?,
                f64_of(p, "strike")?,
                f64_of(p, "expiry")?,
                f64_of(p, "rate")?,
                str_of(p, "option_type")?,
                f64_of(p, "dividend")?,
                usize_of(p, "n_paths")?,
                usize_of(p, "steps")?,
                opt_seed(p),
            ))
        }
        "vasicek_zcb" => scalar(vasicek_zcb(
            f64_of(p, "kappa")?,
            f64_of(p, "theta")?,
            f64_of(p, "sigma")?,
            f64_of(p, "r0")?,
            f64_of(p, "maturity")?,
        )),
        "cir_zcb" => scalar(cir_zcb(
            f64_of(p, "kappa")?,
            f64_of(p, "theta")?,
            f64_of(p, "sigma")?,
            f64_of(p, "r0")?,
            f64_of(p, "maturity")?,
        )),
        "hull_white_zcb" => {
            let hw = HullWhiteModel::new(f64_of(p, "a")?, f64_of(p, "sigma")?, f64_of(p, "r0")?);
            scalar(hw.zero_coupon_bond_price(f64_of(p, "maturity")?, None))
        }
        "black_karasinski_zcb" => {
            let bk = quantburn::black_karasinski::BlackKarasinski::new(
                f64_of(p, "a")?,
                f64_of(p, "sigma")?,
                f64_of(p, "r0")?,
            );
            scalar(bk.zero_coupon_bond_price(
                f64_of(p, "maturity")?,
                None,
                opt_usize(p, "integration_steps", 100),
            ))
        }
        "american_option" => scalar(american_option(
            str_of(p, "option_type")?,
            f64_of(p, "spot")?,
            f64_of(p, "strike")?,
            f64_of(p, "expiry")?,
            f64_of(p, "volatility")?,
            f64_of(p, "rate")?,
            usize_of(p, "steps")?,
        )),
        "bermudan_option" => {
            let dates: Vec<usize> = p
                .get("exercise_dates")
                .and_then(|x| x.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_u64())
                        .map(|v| v as usize)
                        .collect()
                })
                .unwrap_or_default();
            scalar(bermudan_option(
                str_of(p, "option_type")?,
                f64_of(p, "spot")?,
                f64_of(p, "strike")?,
                f64_of(p, "expiry")?,
                f64_of(p, "volatility")?,
                f64_of(p, "rate")?,
                usize_of(p, "steps")?,
                &dates,
            ))
        }
        "asian_option" => scalar(asian_option(
            str_of(p, "option_type")?,
            f64_of(p, "spot")?,
            f64_of(p, "strike")?,
            f64_of(p, "expiry")?,
            f64_of(p, "volatility")?,
            f64_of(p, "rate")?,
            usize_of(p, "steps")?,
            opt_str(p, "average_type", "arithmetic"),
            p.get("num_paths")
                .and_then(|x| x.as_u64())
                .map(|x| x as usize),
            opt_seed(p),
        )),
        "black76" => scalar(black76_price(
            str_of(p, "option_type")?,
            f64_of(p, "forward")?,
            f64_of(p, "strike")?,
            f64_of(p, "expiry")?,
            f64_of(p, "volatility")?,
            f64_of(p, "rate")?,
        )),
        "sabr_iv" => {
            let sp = sabr_params(p)?;
            scalar(hagan_lognormal_implied_volatility(
                &sp,
                f64_of(p, "strike")?,
                f64_of(p, "expiry")?,
                p.get("forward").and_then(|x| x.as_f64()),
                opt_shift(p),
            ))
        }
        "sabr_price" => {
            let sp = sabr_params(p)?;
            scalar(sabr_option_price(
                &sp,
                f64_of(p, "strike")?,
                f64_of(p, "expiry")?,
                f64_of(p, "rate")?,
                str_of(p, "option_type")?,
                opt_f64(p, "dividend", 0.0),
                opt_str(p, "model", "hagan"),
                opt_shift(p),
            ))
        }
        "digital_option" => scalar(exotics::digital_option(
            str_of(p, "option_type")?,
            f64_of(p, "spot")?,
            f64_of(p, "strike")?,
            f64_of(p, "expiry")?,
            f64_of(p, "volatility")?,
            f64_of(p, "rate")?,
            f64_of(p, "payout")?,
            usize_of(p, "n_paths")?,
            opt_seed(p),
        )),
        "barrier_option" => scalar(exotics::barrier_option(
            str_of(p, "option_type")?,
            str_of(p, "barrier_type")?,
            f64_of(p, "spot")?,
            f64_of(p, "strike")?,
            f64_of(p, "barrier")?,
            f64_of(p, "expiry")?,
            f64_of(p, "volatility")?,
            f64_of(p, "rate")?,
            usize_of(p, "n_paths")?,
            usize_of(p, "steps")?,
            opt_seed(p),
        )),
        "lookback_option" => scalar(exotics::lookback_option(
            str_of(p, "option_type")?,
            f64_of(p, "spot")?,
            f64_of(p, "strike")?,
            f64_of(p, "expiry")?,
            f64_of(p, "volatility")?,
            f64_of(p, "rate")?,
            usize_of(p, "n_paths")?,
            opt_str(p, "strike_type", "fixed"),
            opt_seed(p),
        )),
        "chooser_option" => scalar(exotics::chooser_option(
            f64_of(p, "spot")?,
            f64_of(p, "strike")?,
            f64_of(p, "expiry")?,
            f64_of(p, "volatility")?,
            f64_of(p, "rate")?,
            f64_of(p, "choose_time")?,
        )),
        "bond_zero_coupon" => scalar(zero_coupon_bond(
            f64_of(p, "face_value")?,
            f64_of(p, "rate")?,
            f64_of(p, "maturity")?,
        )),
        "fx_forward" => {
            // NPV in target currency; flat continuously-compounded domestic / foreign zero rates
            let (r_d, r_f) = (f64_of(p, "rate_domestic")?, f64_of(p, "rate_foreign")?);
            let f = FxForward {
                notional: f64_of(p, "notional")?,
                strike: f64_of(p, "strike")?,
                t: f64_of(p, "maturity")?,
                side: opt_f64(p, "side", 1.0),
            };
            scalar(fx_forward_npv(
                f64_of(p, "spot")?,
                &ZeroCurve::flat(r_f),
                &ZeroCurve::flat(r_d),
                &f,
            ))
        }
        "ir_swap" => {
            // dual-curve swap on pre-derived cash-flow times; discount and projection zero curves share `curve_times`
            let (pair, fixed, float) = swap_legs(p)?;
            let sw = Swap {
                notional: f64_of(p, "notional")?,
                fixed_rate: f64_of(p, "fixed_rate")?,
                fixed,
                float,
                side: opt_f64(p, "side", 1.0),
            };
            scalar(sw.npv(&pair))
        }
        "swaption" => {
            // European swaption on the `ir_swap` legs; `vol_type` normal (Bachelier, default) or black (`vol_shift`)
            let (pair, fixed, float) = swap_legs(p)?;
            let s = Swaption {
                notional: f64_of(p, "notional")?,
                strike: f64_of(p, "strike")?,
                side: opt_f64(p, "side", 1.0),
                expiry_t: f64_of(p, "expiry")?,
                fixed,
                float,
            };
            let vol = f64_of(p, "volatility")?;
            match opt_str(p, "vol_type", "normal") {
                "normal" => scalar(s.npv_bachelier(&pair, vol)),
                "black" => scalar(s.npv_black(&pair, vol, opt_f64(p, "vol_shift", 0.0))),
                other => Err(format!("vol_type must be normal or black, got {other}")),
            }
        }
        "fx_option" => {
            // Garman-Kohlhagen on flat domestic / foreign zero rates; price and Greeks scaled by `notional`
            let (kind, strike, spot, t) = (
                option_type_of(p)?,
                f64_of(p, "strike")?,
                f64_of(p, "spot")?,
                f64_of(p, "expiry")?,
            );
            let (r, q, vol) = (
                f64_of(p, "rate_domestic")?,
                f64_of(p, "rate_foreign")?,
                f64_of(p, "volatility")?,
            );
            let n = opt_f64(p, "notional", 1.0);
            let g = bsm_greeks(kind, strike, spot, t, r, q, vol);
            Ok(CaseResult {
                id: String::new(),
                ok: true,
                price: Some(n * european_option_zero(kind, strike, spot, t, r, q, vol)),
                values: BTreeMap::from([
                    ("delta".into(), n * g.delta),
                    ("gamma".into(), n * g.gamma),
                    ("vega".into(), n * g.vega),
                    ("theta".into(), n * g.theta),
                    ("rho".into(), n * g.rho),
                    ("rho_foreign".into(), n * g.rho_q),
                ]),
                error: None,
            })
        }
        "barrier_bsm" => {
            // Continuous single barrier (Reiner-Rubinstein) on flat domestic / carry zero rates; vol at the strike
            let (t, r, q) = (
                f64_of(p, "expiry")?,
                f64_of(p, "rate_domestic")?,
                f64_of(p, "rate_foreign")?,
            );
            let bt = match str_of(p, "barrier_type")? {
                "down_in" => BarrierType::DownIn,
                "up_in" => BarrierType::UpIn,
                "down_out" => BarrierType::DownOut,
                "up_out" => BarrierType::UpOut,
                other => {
                    return Err(format!(
                        "barrier_type must be down_in, up_in, down_out or up_out, got {other}"
                    ))
                }
            };
            let spec = BarrierSpec {
                kind: option_type_of(p)?,
                barrier_type: bt,
                strike: f64_of(p, "strike")?,
                barrier: f64_of(p, "barrier")?,
                rebate: opt_f64(p, "rebate", 0.0),
            };
            let m = Bsm {
                spot: f64_of(p, "spot")?,
                t,
                df_r: (-r * t).exp(),
                df_q: (-q * t).exp(),
                vol: f64_of(p, "volatility")?,
            };
            scalar(opt_f64(p, "notional", 1.0) * barrier_option(&spec, &m))
        }
        "digital_bsm" => {
            // European cash-or-nothing (`payout` cash, `cash` amount) or asset-or-nothing digital, flat rates
            let (t, r, q) = (
                f64_of(p, "expiry")?,
                f64_of(p, "rate_domestic")?,
                f64_of(p, "rate_foreign")?,
            );
            let payout = match opt_str(p, "payout", "cash") {
                "cash" => DigitalPayout::Cash(opt_f64(p, "cash", 1.0)),
                "asset" => DigitalPayout::Asset,
                other => return Err(format!("payout must be cash or asset, got {other}")),
            };
            let m = Bsm {
                spot: f64_of(p, "spot")?,
                t,
                df_r: (-r * t).exp(),
                df_q: (-q * t).exp(),
                vol: f64_of(p, "volatility")?,
            };
            scalar(
                opt_f64(p, "notional", 1.0)
                    * digital_option(option_type_of(p)?, payout, f64_of(p, "strike")?, &m),
            )
        }
        "asian_mc" => {
            // Discrete arithmetic Asian by MC (antithetic, geometric control variate, shared RNG) on flat rates;
            // `values`: std_err, geometric (curve-consistent exact), z-free
            let times = array_of(p, "fixing_times")?;
            let m = LognormalMarket {
                spot: f64_of(p, "spot")?,
                carry: ZeroCurve::flat(f64_of(p, "rate_foreign")?),
                disc: ZeroCurve::flat(f64_of(p, "rate_domestic")?),
                vol: f64_of(p, "volatility")?,
            };
            let (kind, k) = (option_type_of(p)?, f64_of(p, "strike")?);
            let cfg = McConfig {
                pairs: opt_usize(p, "pairs", 1 << 16),
                seed: opt_seed(p),
                control_variate: opt_f64(p, "control_variate", 1.0) != 0.0,
            };
            let n = opt_f64(p, "notional", 1.0);
            let r = asian_arithmetic_mc(kind, k, &times, &m, &cfg);
            Ok(CaseResult {
                id: String::new(),
                ok: true,
                price: Some(n * r.price),
                values: BTreeMap::from([
                    ("std_err".into(), n * r.std_err),
                    (
                        "geometric".into(),
                        n * geometric_asian_curve(kind, k, &times, &m),
                    ),
                ]),
                error: None,
            })
        }
        "autocall_mc" => {
            // Autocallable note (made-up spec of `mc_products`), flat rates
            let m = LognormalMarket {
                spot: f64_of(p, "spot")?,
                carry: ZeroCurve::flat(f64_of(p, "rate_foreign")?),
                disc: ZeroCurve::flat(f64_of(p, "rate_domestic")?),
                vol: f64_of(p, "volatility")?,
            };
            let spec = Autocall {
                notional: opt_f64(p, "notional", 1.0),
                obs_t: array_of(p, "obs_times")?,
                initial: opt_f64(p, "initial", f64_of(p, "spot")?),
                autocall_level: opt_f64(p, "autocall_level", 1.0),
                coupon_per_year: f64_of(p, "coupon_per_year")?,
                knock_in_level: f64_of(p, "knock_in_level")?,
            };
            let cfg = McConfig {
                pairs: opt_usize(p, "pairs", 1 << 16),
                seed: opt_seed(p),
                control_variate: false,
            };
            let r = autocall_mc(&spec, &m, &cfg);
            Ok(CaseResult {
                id: String::new(),
                ok: true,
                price: Some(r.price),
                values: BTreeMap::from([("std_err".into(), r.std_err)]),
                error: None,
            })
        }
        "cr_tranche" => {
            // One-factor Gaussian copula tranche (large pool, or `n_names` > 0 for a finite pool), quarterly
            // premium to `years`; protection buyer NPV, legs in `values`
            let disc = ZeroCurve::flat(f64_of(p, "rate")?);
            let hazard = HazardCurve::new(array_of(p, "hazard_times")?, array_of(p, "hazards")?);
            let t = Tranche::quarterly(
                f64_of(p, "pool_notional")?,
                f64_of(p, "attach")?,
                f64_of(p, "detach")?,
                f64_of(p, "running_spread")?,
                f64_of(p, "years")?,
            );
            let quad = Quad::new(opt_usize(p, "nodes", 96));
            let (rho, rec) = (f64_of(p, "correlation")?, f64_of(p, "recovery")?);
            let n_names = opt_usize(p, "n_names", 0);
            let l = if n_names == 0 {
                t.legs_lhp(&hazard, &disc, rho, rec, &quad)
            } else {
                t.legs_finite(&hazard, &disc, rho, rec, n_names, &quad)
            };
            Ok(CaseResult {
                id: String::new(),
                ok: true,
                price: Some(l.npv()),
                values: BTreeMap::from([
                    ("protection".into(), l.protection),
                    ("premium".into(), l.premium),
                ]),
                error: None,
            })
        }
        "bond_coupon" => scalar(coupon_bond(
            f64_of(p, "face_value")?,
            f64_of(p, "coupon_rate")?,
            f64_of(p, "rate")?,
            i64_of(p, "periods")?,
        )),
        "bond_callable" => scalar(callable_bond(
            f64_of(p, "face_value")?,
            f64_of(p, "coupon_rate")?,
            f64_of(p, "rate")?,
            i64_of(p, "periods")?,
            f64_of(p, "call_price")?,
            i64_of(p, "call_period")?,
        )),
        "bond_putable" => scalar(putable_bond(
            f64_of(p, "face_value")?,
            f64_of(p, "coupon_rate")?,
            f64_of(p, "rate")?,
            i64_of(p, "periods")?,
            f64_of(p, "put_price")?,
            i64_of(p, "put_period")?,
        )),
        "greeks_barrier" => {
            let g = barrier_option_greeks(
                f64_of(p, "spot")?,
                f64_of(p, "strike")?,
                f64_of(p, "barrier")?,
                f64_of(p, "expiry")?,
                f64_of(p, "rate")?,
                f64_of(p, "volatility")?,
                str_of(p, "barrier_type")?,
                opt_usize(p, "n_paths", 65536),
                opt_usize(p, "steps", 64),
                opt_seed(p),
            )?;
            Ok(CaseResult {
                id: String::new(),
                ok: true,
                price: None,
                values: BTreeMap::from([
                    ("delta".into(), g.delta),
                    ("gamma".into(), g.gamma),
                    ("vega".into(), g.vega),
                ]),
                error: None,
            })
        }
        "greeks_basket" => {
            let f64_array = |key: &str| -> Result<Vec<f64>, String> {
                p.get(key)
                    .and_then(|x| x.as_array())
                    .map(|a| a.iter().filter_map(|v| v.as_f64()).collect())
                    .ok_or(format!("{key} must be an array"))
            };
            let s0 = f64_array("spots")?;
            let sigma = f64_array("volatilities")?;
            let weights = f64_array("weights")?;
            let rho: Vec<Vec<f64>> = p
                .get("corr")
                .and_then(|x| x.as_array())
                .map(|a| {
                    a.iter()
                        .map(|row| {
                            row.as_array()
                                .map(|r| r.iter().filter_map(|v| v.as_f64()).collect())
                                .unwrap_or_default()
                        })
                        .collect()
                })
                .ok_or("corr must be a 2d array")?;
            let (delta, _gamma, _vega) = basket_option_greeks(
                &s0,
                f64_of(p, "strike")?,
                f64_of(p, "expiry")?,
                f64_of(p, "rate")?,
                &sigma,
                &rho,
                &weights,
                opt_usize(p, "n_paths", 65536),
                opt_seed(p),
            );
            let mut values = BTreeMap::new();
            for (i, d) in delta.iter().enumerate() {
                values.insert(format!("delta{}", i), *d);
            }
            Ok(CaseResult {
                id: String::new(),
                ok: true,
                price: None,
                values,
                error: None,
            })
        }
        "greeks_asian" => {
            let g = asian_option_greeks(
                f64_of(p, "spot")?,
                f64_of(p, "strike")?,
                f64_of(p, "expiry")?,
                f64_of(p, "rate")?,
                f64_of(p, "volatility")?,
                opt_usize(p, "n_paths", 65536),
                opt_usize(p, "steps", 64),
                opt_seed(p),
            );
            Ok(CaseResult {
                id: String::new(),
                ok: true,
                price: None,
                values: BTreeMap::from([
                    ("delta".into(), g.delta),
                    ("gamma".into(), g.gamma),
                    ("vega".into(), g.vega),
                ]),
                error: None,
            })
        }
        "greeks_european" => {
            let g = european_option_greeks(
                f64_of(p, "spot")?,
                f64_of(p, "strike")?,
                f64_of(p, "expiry")?,
                f64_of(p, "rate")?,
                f64_of(p, "volatility")?,
                opt_usize(p, "n_paths", 65536),
                opt_seed(p),
            );
            Ok(CaseResult {
                id: String::new(),
                ok: true,
                price: None,
                values: BTreeMap::from([
                    ("delta".into(), g.delta),
                    ("gamma".into(), g.gamma),
                    ("vega".into(), g.vega),
                    ("theta".into(), g.theta),
                    ("rho".into(), g.rho),
                ]),
                error: None,
            })
        }
        "var" => scalar(calculate_var(
            &array_of(p, "returns")?,
            f64_of(p, "confidence_level")?,
        )?),
        "es" => scalar(calculate_es(
            &array_of(p, "returns")?,
            f64_of(p, "confidence_level")?,
        )?),
        other => Err(format!("unknown model '{other}'")),
    }
}

fn main() {
    let mut backend = "cpu".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--backend" {
            backend = args.next().unwrap_or_else(|| "cpu".into());
        }
    }

    let mut input = String::new();
    std::io::stdin()
        .read_to_string(&mut input)
        .expect("read stdin");
    let file: CaseFile = serde_json::from_str(&input).expect("parse case JSON");

    let results: Vec<CaseResult> = file
        .cases
        .iter()
        .map(|c| {
            let mut r = match price_case(&c.model, &c.params) {
                Ok(r) => r,
                Err(e) => CaseResult {
                    id: String::new(),
                    ok: false,
                    price: None,
                    values: BTreeMap::new(),
                    error: Some(e),
                },
            };
            r.id = c.id.clone();
            r
        })
        .collect();

    let out = serde_json::json!({ "backend": backend, "results": results });
    println!("{}", serde_json::to_string_pretty(&out).expect("serialize"));
}
