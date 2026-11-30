//! quantburn — Rust/Burn port of torchquantlib (quantorch), one module per
//! source file, with embedded parity tests against Python reference values
//! (within floating-point tolerance).

pub mod rng;

// Bond & money markets
pub mod bond_pricer;
pub mod fixed_income_forward;
pub mod future_pricer;
pub mod letsberational;

// Options
pub mod american_option;
pub mod asian_option;
pub mod bermudan_option;
pub mod black_scholes_merton;
pub mod exotics;
pub mod option_utils;
pub mod vanilla_analytics;

// Models
pub mod binomial_tree_model;
pub mod black_karasinski;
pub mod cir;
pub mod dupire_local_volatility;
pub mod gans;
pub mod heston;
pub mod hull_white;
pub mod lmm;
pub mod sabr;
pub mod stochastic_model;
pub mod vasicek;

// Risk
pub mod expected_shortfall;
pub mod greeks;
pub mod malliavin;
pub mod reduced_form_model;
pub mod scenario_analysis;
pub mod stress_testing;
pub mod structural_model;
pub mod valuation_adjustment;
pub mod var;

// Utils
pub mod yield_curve_construction;

// Product kernels: curves + linear products (QuantLib-parity tested), generic over f64 / dual numbers
pub mod curves;
pub mod daycount;
pub mod linear_products;
pub mod real;
pub mod vanilla_options;
pub mod vol_surface;

// Exotic products (Q3): barrier / digital, Monte-Carlo Asian and autocall, CMS and Bermudan swaption, credit tranche
pub mod barrier_options;
pub mod credit_exotics;
pub mod ir_exotics;
pub mod mc_products;
pub mod normal_tools;

#[cfg(test)]
mod test_market;
