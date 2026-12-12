//! Ctrl-C (SIGINT) handling on Linux without extra crates: the handler only sets a flag
//! that the engine polls, so the OpenXR session can end cleanly.

use std::ffi::c_int;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};

const SIGINT: c_int = 2;

static REQUESTED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn signal(signum: c_int, handler: extern "C" fn(c_int)) -> usize;
    fn _exit(status: c_int) -> !;
}

extern "C" fn on_sigint(_: c_int) {
    // A second Ctrl-C exits immediately in case the runtime never ends the session.
    if REQUESTED.swap(true, Ordering::Relaxed) {
        // SAFETY: _exit is async-signal-safe (unlike std::process::exit).
        unsafe { _exit(130) };
    }
}

pub fn install() {
    static ONCE: Once = Once::new();
    // SAFETY: the handler only touches an atomic (async-signal-safe) or exits.
    ONCE.call_once(|| unsafe {
        signal(SIGINT, on_sigint);
    });
}

pub fn requested() -> bool {
    REQUESTED.load(Ordering::Relaxed)
}
