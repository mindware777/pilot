//! Runtime loading of system libraries (`dlopen`), for OS facilities pilot uses without a
//! crate or a link-time dependency (libssl, FFmpeg).

use std::ffi::{CStr, c_char, c_int, c_void};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;

/// A loaded library. Never unloaded (function pointers taken from it stay valid).
pub(crate) struct Library {
    handle: *mut c_void,
    name: &'static CStr,
}

// SAFETY: dlopen handles may be used from any thread.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    /// Opens the first library in `names` that loads.
    pub fn open(names: &[&'static CStr]) -> Result<Self, String> {
        let mut last = String::new();
        for &name in names {
            let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
            if !handle.is_null() {
                return Ok(Self { handle, name });
            }
            let e = unsafe { dlerror() };
            last = if e.is_null() { format!("{} not found", name.to_string_lossy()) } else { unsafe { CStr::from_ptr(e) }.to_string_lossy().into() };
        }
        Err(last)
    }

    /// Looks up `symbol` as a function of type `F`.
    ///
    /// # Safety
    /// `F` must be the symbol's real (`extern "C"` function pointer) type.
    pub unsafe fn get<F: Copy>(&self, symbol: &CStr) -> Result<F, String> {
        assert_eq!(size_of::<F>(), size_of::<*mut c_void>());
        let p = unsafe { dlsym(self.handle, symbol.as_ptr()) };
        if p.is_null() {
            return Err(format!("{} lacks {}", self.name.to_string_lossy(), symbol.to_string_lossy()));
        }
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&p) })
    }
}
