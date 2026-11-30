//! Serial dates and day counters.
//!
//! Dates are `i32` QuantLib serial numbers (`Date::serialNumber()`, Excel compatible: 1970-01-01 = 25569).
//! Only the pieces the reference cases need are implemented; calendars / schedules are out of scope.

/// QuantLib serial number of a calendar date.
pub type Serial = i32;

const UNIX_EPOCH_SERIAL: i32 = 25569;

/// Serial number of `y-m-d` (proleptic Gregorian).
pub fn serial(y: i32, m: u32, d: u32) -> Serial {
    // days-from-civil (H. Hinnant)
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = (m as i32 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i32 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468 + UNIX_EPOCH_SERIAL
}

/// `(year, month, day)` of a serial number.
pub fn ymd(s: Serial) -> (i32, u32, u32) {
    let z = s - UNIX_EPOCH_SERIAL + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i32::from(m <= 2);
    (y, m, d)
}

/// Parse `YYYY-MM-DD`.
pub fn parse_iso(s: &str) -> Option<Serial> {
    let mut it = s.split('-');
    let y = it.next()?.parse().ok()?;
    let m = it.next()?.parse().ok()?;
    let d = it.next()?.parse().ok()?;
    Some(serial(y, m, d))
}

/// `Actual360::yearFraction`.
pub fn act360(d1: Serial, d2: Serial) -> f64 {
    f64::from(d2 - d1) / 360.0
}

/// `Actual365Fixed::yearFraction`; also the time axis of every curve in the reference set.
pub fn act365f(d1: Serial, d2: Serial) -> f64 {
    f64::from(d2 - d1) / 365.0
}

/// `Thirty360(BondBasis)` (= ISMA implementation) year fraction.
pub fn thirty360_bond(d1: Serial, d2: Serial) -> f64 {
    let (y1, m1, mut dd1) = ymd(d1);
    let (y2, m2, mut dd2) = ymd(d2);
    if dd1 == 31 {
        dd1 = 30;
    }
    if dd2 == 31 && dd1 == 30 {
        dd2 = 30;
    }
    f64::from(360 * (y2 - y1) + 30 * (m2 as i32 - m1 as i32) + (dd2 as i32 - dd1 as i32)) / 360.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_round_trip_and_known_values() {
        assert_eq!(serial(1970, 1, 1), 25569);
        assert_eq!(serial(2026, 1, 15), 46037);
        for s in [25569, 36526, 46037, 51000, 60000] {
            let (y, m, d) = ymd(s);
            assert_eq!(serial(y, m, d), s);
        }
        assert_eq!(parse_iso("2026-07-16"), Some(serial(2026, 7, 16)));
        assert!((thirty360_bond(serial(2026, 1, 14), serial(2026, 7, 14)) - 0.5).abs() < 1e-15);
    }
}
