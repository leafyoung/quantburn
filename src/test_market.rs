//! Test-only market data of the QuantLib reference cases (`warmrisk/qlref/cases/_market.json`), shared by the
//! exotic-product tests: rate curves, the three Black vol surfaces and the commodity forward nodes.

use crate::curves::{act365_node_time, ZeroCurve};
use crate::daycount::{parse_iso, Serial};
use crate::linear_products::time;
use crate::real::{Dual, Real};
use crate::vol_surface::BlackVarianceSurface;

pub const ASOF: Serial = 46037; // 2026-01-15
pub const BP: f64 = 1e-4;

pub const USD_OIS: &[(f64, f64)] = &[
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
pub fn usd_3m() -> ZeroCurve<f64> {
    ZeroCurve::new(
        USD_OIS.iter().map(|n| act365_node_time(n.0)).collect(),
        USD_OIS.iter().map(|n| n.1 + 0.003).collect(),
    )
}
pub fn usd() -> ZeroCurve<f64> {
    ZeroCurve::from_year_nodes(USD_OIS)
}
pub fn eur() -> ZeroCurve<f64> {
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
pub const CM_NODES: &[(f64, f64)] = &[
    (0.0, 75.0),
    (0.08333333333333333, 75.4),
    (0.25, 76.2),
    (0.5, 77.0),
    (1.0, 77.5),
    (2.0, 76.5),
];

pub fn d(s: &str) -> Serial {
    parse_iso(s).unwrap()
}
/// Act/365F time of a date from the valuation date, as QuantLib's `timeFromReference`.
pub fn t_of(s: &str) -> f64 {
    time(ASOF, d(s))
}
pub fn check(case: &str, what: &str, got: f64, want: f64, tol: f64) {
    let e = (got - want).abs() / want.abs().max(1e-300);
    assert!(
        e <= tol,
        "{case} {what}: got {got}, want {want}, rel err {e:e} > {tol:e}"
    );
}
pub fn shifted<const N: usize>(c: &ZeroCurve<f64>, slot: usize) -> ZeroCurve<Dual<N>> {
    let s = Dual::<N>::var(slot, 0.0);
    c.map(|z| Dual::<N>::c(z) + s)
}
/// `[strike][expiry]` market grids -> a surface.
pub fn surface(
    expiries: &[f64],
    strikes: &[f64],
    by_strike: &[&[f64]],
) -> BlackVarianceSurface<f64> {
    let grid = (0..expiries.len())
        .map(|j| by_strike.iter().map(|r| r[j]).collect())
        .collect();
    BlackVarianceSurface::from_year_nodes(expiries, strikes.to_vec(), grid)
}
pub fn fx_surface() -> BlackVarianceSurface<f64> {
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
pub fn eq_surface() -> BlackVarianceSurface<f64> {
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
pub fn cm_surface() -> BlackVarianceSurface<f64> {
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
