//! Read-only app assets (fonts, textures, ...), bundled with the app.
//!
//! - Linux: files under the first existing directory of `$PILOT_ASSET_DIR`,
//!   `<executable dir>/assets`, `./assets`.
//! - Android: the APK's `assets/` (Gradle `assets.srcDirs`), via `AAssetManager`.

use crate::{Error, Result};

#[cfg(not(target_os = "android"))]
pub(crate) fn read(path: &str) -> Result<Vec<u8>> {
    use std::path::PathBuf;

    if path.split(['/', '\\']).any(|c| c == "..") || path.starts_with('/') {
        return Err(Error::Asset(format!("{path}: asset paths must be relative")));
    }
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("PILOT_ASSET_DIR") {
        roots.push(dir.into());
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.join("assets"))) {
        roots.push(dir);
    }
    roots.push("assets".into());
    for root in &roots {
        let file = root.join(path);
        if file.is_file() {
            return std::fs::read(&file).map_err(|e| Error::Asset(format!("{}: {e}", file.display())));
        }
    }
    Err(Error::Asset(format!("{path}: not found in {roots:?}")))
}

#[cfg(target_os = "android")]
pub(crate) fn read(manager: *mut std::ffi::c_void, path: &str) -> Result<Vec<u8>> {
    use std::ffi::{CString, c_char, c_int, c_void};

    #[link(name = "android")]
    unsafe extern "C" {
        fn AAssetManager_open(mgr: *mut c_void, filename: *const c_char, mode: c_int) -> *mut c_void;
        fn AAsset_getLength64(asset: *mut c_void) -> i64;
        fn AAsset_read(asset: *mut c_void, buf: *mut c_void, count: usize) -> c_int;
        fn AAsset_close(asset: *mut c_void);
    }
    const AASSET_MODE_BUFFER: c_int = 3;

    let name = CString::new(path).map_err(|_| Error::Asset(format!("{path}: contains NUL")))?;
    // SAFETY: `manager` is a live AAssetManager (its Java object is pinned by a global ref);
    // AAssetManager is thread-safe.
    unsafe {
        let asset = AAssetManager_open(manager, name.as_ptr(), AASSET_MODE_BUFFER);
        if asset.is_null() {
            return Err(Error::Asset(format!("{path}: not found in APK assets")));
        }
        let len = AAsset_getLength64(asset).max(0) as usize;
        let mut data = vec![0u8; len];
        let mut filled = 0;
        while filled < len {
            let n = AAsset_read(asset, data.as_mut_ptr().add(filled).cast(), len - filled);
            if n <= 0 {
                break;
            }
            filled += n as usize;
        }
        AAsset_close(asset);
        if filled != len {
            return Err(Error::Asset(format!("{path}: short read ({filled}/{len})")));
        }
        Ok(data)
    }
}
