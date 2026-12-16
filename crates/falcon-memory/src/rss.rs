//! Peak-RSS measurement hooks for floor-tier checks.
//!
//! These read only this process's own peak resident set
//! size (`VmHWM` in `/proc/self/status` on Linux). They
//! touch no files, no registry and no run history, so a
//! floor check can wrap a context creation or a generation
//! in `measure_peak_rss` without any live-data risk.
//!
//! Honesty limits, stated once: peak RSS is process-wide
//! and monotonic. A delta around one call attributes
//! whatever else the process allocated in between to that
//! call, and a second identical call usually shows a zero
//! delta because the peak was already reached. The number
//! answers "how large did this process get", which is the
//! floor-tier question; it does not price one model or one
//! context. On a platform without `/proc/self/status` the
//! reading is `None`, never a guess.

/// Parse the peak RSS (`VmHWM`, in KiB in the file) out of
/// `/proc/self/status` text, as bytes. `None` when the
/// field is absent or unparseable. Pure, so the format is
/// testable without a live process.
pub fn parse_peak_rss_bytes(status_text: &str) -> Option<u64> {
    for line in status_text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

/// This process's peak RSS in bytes, when the platform
/// reports it. Linux reads `/proc/self/status`; anything
/// else, or a failed read, is `None`.
pub fn peak_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/self/status").ok()?;
        parse_peak_rss_bytes(&text)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Peak RSS before and after one measured call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeakRssMeasurement {
    /// Peak before the call, `None` when unreported.
    pub before_bytes: Option<u64>,
    /// Peak after the call, `None` when unreported.
    pub after_bytes: Option<u64>,
}

impl PeakRssMeasurement {
    /// How much the peak grew across the call. `None` when
    /// either reading is missing; saturates at 0, since a
    /// peak does not shrink and a lower second reading can
    /// only be a reporting artefact.
    pub fn delta_bytes(&self) -> Option<u64> {
        match (self.before_bytes, self.after_bytes) {
            (Some(before), Some(after)) => Some(after.saturating_sub(before)),
            _ => None,
        }
    }
}

/// Run `work`, bracketing it with peak-RSS readings, and
/// return its result with the measurement. The work runs
/// exactly once, whatever the readings say.
pub fn measure_peak_rss<T>(work: impl FnOnce() -> T) -> (T, PeakRssMeasurement) {
    let before_bytes = peak_rss_bytes();
    let result = work();
    let after_bytes = peak_rss_bytes();
    (
        result,
        PeakRssMeasurement {
            before_bytes,
            after_bytes,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // A fixture shaped like a real status file, with the
    // floor harness figure (589,924 KiB peak) as the value.
    const STATUS: &str = "Name:\tfalcon\nVmPeak:\t 7340032 kB\n\
        VmHWM:\t  589924 kB\nVmRSS:\t  500000 kB\nThreads:\t4\n";

    #[test]
    fn parses_vmhwm_from_status_text() {
        assert_eq!(parse_peak_rss_bytes(STATUS), Some(589_924 * 1024));
        // VmRSS is current size, not the peak; a file with
        // only VmRSS reports nothing rather than the wrong
        // number.
        assert_eq!(parse_peak_rss_bytes("VmRSS:\t 500000 kB\n"), None);
        assert_eq!(parse_peak_rss_bytes(""), None);
        assert_eq!(parse_peak_rss_bytes("VmHWM:\t soon kB\n"), None);
        assert_eq!(parse_peak_rss_bytes("VmHWM:\n"), None);
    }

    #[test]
    fn delta_needs_both_readings_and_never_goes_negative() {
        let m = PeakRssMeasurement {
            before_bytes: Some(100),
            after_bytes: Some(250),
        };
        assert_eq!(m.delta_bytes(), Some(150));
        let shrunk = PeakRssMeasurement {
            before_bytes: Some(250),
            after_bytes: Some(100),
        };
        assert_eq!(shrunk.delta_bytes(), Some(0));
        let missing = PeakRssMeasurement {
            before_bytes: None,
            after_bytes: Some(100),
        };
        assert_eq!(missing.delta_bytes(), None);
    }

    #[test]
    fn measure_runs_the_work_once_and_reports_the_peak() {
        // Throwaway work only: a heap allocation in this
        // test process. No files, no live data.
        let mut runs = 0;
        let (len, measurement) = measure_peak_rss(|| {
            runs += 1;
            let buffer = vec![7u8; 1024 * 1024];
            buffer.len()
        });
        assert_eq!(len, 1024 * 1024);
        assert_eq!(runs, 1);
        // On Linux both readings exist and the peak does not
        // shrink across the call; elsewhere both are None
        // and the delta is honestly unknown.
        if cfg!(target_os = "linux") {
            assert!(measurement.before_bytes.is_some());
            assert!(measurement.after_bytes >= measurement.before_bytes);
            assert!(measurement.delta_bytes().is_some());
        } else {
            assert_eq!(measurement.delta_bytes(), None);
        }
    }
}
