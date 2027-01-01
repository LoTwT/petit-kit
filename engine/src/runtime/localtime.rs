//! Zero-dependency local calendar date/time utilities shared by rolling file logging and
//! 06:00 game-day ledger rollovers.
//!
//! Uses OS timezone APIs (`SystemTimeToTzSpecificLocalTime` on Windows, `libc::localtime_r` on
//! Unix) with a pure-Rust Howard Hinnant civil-calendar fallback and deterministic UTC/civil
//! constructors for TZ-independent unit tests.

/// Broken-down calendar timestamp with millisecond precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct LocalDateTime {
    pub year: i32,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub millis: u16,
}

impl LocalDateTime {
    /// Convert a Unix epoch millisecond timestamp into the host's local civil time.
    /// Falls back cleanly to UTC if the OS timezone conversion fails or overflows.
    pub fn from_unix_ms_local(timestamp_ms: u64) -> Self {
        os_local_from_unix_ms(timestamp_ms).unwrap_or_else(|| Self::from_unix_ms_utc(timestamp_ms))
    }

    /// Convert a Unix epoch millisecond timestamp into UTC civil time (pure Rust, TZ-independent).
    pub fn from_unix_ms_utc(timestamp_ms: u64) -> Self {
        let total_secs = (timestamp_ms / 1000) as i64;
        let millis = (timestamp_ms % 1000) as u16;
        let days = total_secs.div_euclid(86_400);
        let secs_of_day = total_secs.rem_euclid(86_400) as u32;
        let (year, month, day) = civil_from_days(days);
        let hour = (secs_of_day / 3600) as u8;
        let minute = ((secs_of_day % 3600) / 60) as u8;
        let second = (secs_of_day % 60) as u8;
        Self {
            year,
            month,
            day,
            hour,
            minute,
            second,
            millis,
        }
    }

    /// Format civil date as `YYYY-MM-DD`.
    pub fn date_key(&self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }

    /// Format full log timestamp as `YYYY-MM-DD HH:MM:SS.mmm`.
    pub fn format_log_timestamp(&self) -> String {
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
            self.year, self.month, self.day, self.hour, self.minute, self.second, self.millis
        )
    }

    /// Compute the game-day key (`YYYY-MM-DD`) using `reset_hour` (e.g., `6` for 06:00 daily reset).
    /// Hours `0..reset_hour` belong to the previous calendar day.
    pub fn game_day_key(&self, reset_hour: u8) -> String {
        if self.hour >= reset_hour {
            return self.date_key();
        }
        let prev_days = days_from_civil(self.year, self.month, self.day) - 1;
        let (y, m, d) = civil_from_days(prev_days);
        format!("{y:04}-{m:02}-{d:02}")
    }
}

/// Convert days since Unix epoch (`1970-01-01 = 0`) to proleptic Gregorian `(year, month, day)`.
/// Howard Hinnant's exact civil-from-days algorithm.
pub fn civil_from_days(z: i64) -> (i32, u8, u8) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = (y + i64::from(m <= 2)) as i32;
    (year, m as u8, d as u8)
}

/// Convert proleptic Gregorian `(year, month, day)` to days since Unix epoch (`1970-01-01 = 0`).
/// Howard Hinnant's exact days-from-civil algorithm.
pub fn days_from_civil(year: i32, month: u8, day: u8) -> i64 {
    let y = i64::from(year) - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

#[cfg(unix)]
fn os_local_from_unix_ms(timestamp_ms: u64) -> Option<LocalDateTime> {
    let secs = i64::try_from(timestamp_ms / 1000).ok()?;
    let millis = (timestamp_ms % 1000) as u16;
    let time_t = libc::time_t::try_from(secs).ok()?;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let res = unsafe { libc::localtime_r(&time_t, &mut tm) };
    if res.is_null() {
        return None;
    }
    let year = tm.tm_year.checked_add(1900)?;
    let month = u8::try_from(tm.tm_mon.checked_add(1)?).ok()?;
    let day = u8::try_from(tm.tm_mday).ok()?;
    let hour = u8::try_from(tm.tm_hour).ok()?;
    let minute = u8::try_from(tm.tm_min).ok()?;
    let second = u8::try_from(tm.tm_sec.clamp(0, 59)).ok()?;
    Some(LocalDateTime {
        year,
        month,
        day,
        hour,
        minute,
        second,
        millis,
    })
}

#[cfg(windows)]
fn os_local_from_unix_ms(timestamp_ms: u64) -> Option<LocalDateTime> {
    use windows::Win32::Foundation::{FILETIME, SYSTEMTIME};
    use windows::Win32::System::Time::{FileTimeToSystemTime, SystemTimeToTzSpecificLocalTime};

    // Windows FILETIME counts 100-ns intervals since 1601-01-01 UTC.
    const UNIX_TO_FILETIME_100NS: u64 = 116_444_736_000_000_000;
    let ticks = timestamp_ms
        .checked_mul(10_000)?
        .checked_add(UNIX_TO_FILETIME_100NS)?;
    let ft = FILETIME {
        dwLowDateTime: (ticks & 0xFFFF_FFFF) as u32,
        dwHighDateTime: (ticks >> 32) as u32,
    };
    let mut utc_st = SYSTEMTIME::default();
    let mut local_st = SYSTEMTIME::default();
    unsafe {
        FileTimeToSystemTime(&ft, &mut utc_st).ok()?;
        SystemTimeToTzSpecificLocalTime(None, &utc_st, &mut local_st).ok()?;
    }
    Some(LocalDateTime {
        year: i32::from(local_st.wYear),
        month: u8::try_from(local_st.wMonth).ok()?,
        day: u8::try_from(local_st.wDay).ok()?,
        hour: u8::try_from(local_st.wHour).ok()?,
        minute: u8::try_from(local_st.wMinute).ok()?,
        second: u8::try_from(local_st.wSecond.min(59)).ok()?,
        millis: local_st.wMilliseconds.min(999),
    })
}

#[cfg(not(any(unix, windows)))]
fn os_local_from_unix_ms(_timestamp_ms: u64) -> Option<LocalDateTime> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_civil_conversion_handles_epoch_leap_year_and_formatting() {
        let epoch = LocalDateTime::from_unix_ms_utc(0);
        assert_eq!(epoch.date_key(), "1970-01-01");
        assert_eq!(epoch.format_log_timestamp(), "1970-01-01 00:00:00.000");

        // 2024-02-29 23:59:59.987 UTC
        let leap_ms = (days_from_civil(2024, 2, 29) as u64) * 86_400_000 + 86_399_987;
        let leap = LocalDateTime::from_unix_ms_utc(leap_ms);
        assert_eq!(leap.date_key(), "2024-02-29");
        assert_eq!(leap.format_log_timestamp(), "2024-02-29 23:59:59.987");

        // Next millisecond rolls cleanly to 2024-03-01 00:00:00.000
        let mar1 = LocalDateTime::from_unix_ms_utc(leap_ms + 13);
        assert_eq!(mar1.date_key(), "2024-03-01");
        assert_eq!(mar1.format_log_timestamp(), "2024-03-01 00:00:00.000");
    }

    #[test]
    fn game_day_key_rolls_back_across_month_and_leap_boundaries_before_reset_hour() {
        let mar1_0559 = LocalDateTime {
            year: 2024,
            month: 3,
            day: 1,
            hour: 5,
            minute: 59,
            second: 59,
            millis: 999,
        };
        assert_eq!(mar1_0559.game_day_key(6), "2024-02-29");

        let mar1_0600 = LocalDateTime {
            year: 2024,
            month: 3,
            day: 1,
            hour: 6,
            minute: 0,
            second: 0,
            millis: 0,
        };
        assert_eq!(mar1_0600.game_day_key(6), "2024-03-01");

        let jan1_0000 = LocalDateTime {
            year: 2027,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            millis: 0,
        };
        assert_eq!(jan1_0000.game_day_key(6), "2026-12-31");
    }

    #[test]
    fn os_local_conversion_produces_valid_calendar_fields() {
        let dt = LocalDateTime::from_unix_ms_local(1_767_225_600_123);
        assert!((2025..=2027).contains(&dt.year));
        assert!((1..=12).contains(&dt.month));
        assert!((1..=31).contains(&dt.day));
        assert!(dt.hour < 24 && dt.minute < 60 && dt.second < 60);
        assert_eq!(dt.millis, 123);
    }
}
