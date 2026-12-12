//! Minimal logging: stderr on Linux, logcat (tag `pilot`) on Android.
//!
//! Apps use `pilot::info!`, `pilot::warn!`, `pilot::error!`.

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub enum Level {
    Info,
    Warn,
    Error,
}

#[cfg(not(target_os = "android"))]
pub fn write(level: Level, msg: &str) {
    let tag = match level {
        Level::Info => "INFO",
        Level::Warn => "WARN",
        Level::Error => "ERROR",
    };
    eprintln!("[pilot {tag}] {msg}");
}

#[cfg(target_os = "android")]
pub fn write(level: Level, msg: &str) {
    use std::ffi::{CString, c_char, c_int};

    #[link(name = "log")]
    unsafe extern "C" {
        fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
    }

    // android/log.h priorities
    let prio = match level {
        Level::Info => 4,
        Level::Warn => 5,
        Level::Error => 6,
    };
    let text = CString::new(msg.replace('\0', "\\0")).unwrap_or_default();
    // SAFETY: both strings are valid NUL-terminated C strings.
    unsafe { __android_log_write(prio, c"pilot".as_ptr(), text.as_ptr()) };
}

#[macro_export]
macro_rules! info {
    ($($arg:tt)*) => { $crate::log::write($crate::log::Level::Info, &format!($($arg)*)) };
}

#[macro_export]
macro_rules! warn {
    ($($arg:tt)*) => { $crate::log::write($crate::log::Level::Warn, &format!($($arg)*)) };
}

#[macro_export]
macro_rules! error {
    ($($arg:tt)*) => { $crate::log::write($crate::log::Level::Error, &format!($($arg)*)) };
}
