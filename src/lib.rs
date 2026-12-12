//! pilot: an OpenXR + Vulkan engine.
//!
//! pilot is a library: apps own their entry points and their main loop.
//!
//! ```no_run
//! # fn main() -> pilot::Result<()> {
//! let mut engine = pilot::Engine::new()?; // Android: Engine::new_android(env, activity)
//! let mut list = pilot::DrawList::new([0.1, 0.1, 0.2, 1.0]);
//! while engine.poll_events()? {
//!     let Some(frame) = engine.begin_frame()? else { continue };
//!     list.reset([0.1, 0.1, 0.2, 1.0]);
//!     if frame.input.hands[pilot::input::RIGHT].select {
//!         list.quad(pilot::math::Mat4::IDENTITY, [1.0, 1.0, 1.0, 1.0]);
//!     }
//!     engine.end_frame(&list)?;
//! }
//! # Ok(()) }
//! ```

#[macro_use]
pub mod log;
mod assets;
mod atlas;
#[cfg(not(target_os = "android"))]
mod dl;
pub mod draw;
mod error;
mod gpu;
pub mod image;
pub mod input;
pub mod json;
pub mod math;
pub mod model;
pub mod net;
pub mod text;
pub mod ui;
pub mod video;
mod mesh;
mod renderer;
mod textures;
pub mod task;

#[cfg(target_os = "android")]
pub mod android;
#[cfg(not(target_os = "android"))]
mod interrupt;

pub use draw::DrawList;
pub use error::{Error, Result};
pub use input::{Hand, Input};
pub use renderer::Frame;

use std::sync::Arc;

use openxr as xr;
use renderer::Renderer;

pub struct Engine {
    // Drop order matters: renderer (session + Vulkan), instance, loader, then the
    // Activity the instance references.
    renderer: Renderer,
    http: Arc<dyn net::Http>,
    video: Arc<dyn video::VideoDecoder>,
    instance: xr::Instance,
    _entry: xr::Entry,
    #[cfg(target_os = "android")]
    _activity: android::Activity,
}

impl Engine {
    /// Creates the engine on Linux, using the system OpenXR runtime.
    ///
    /// Installs a Ctrl-C handler: the first Ctrl-C asks the runtime to end the session
    /// so the main loop exits cleanly.
    #[cfg(not(target_os = "android"))]
    pub fn new() -> Result<Self> {
        interrupt::install();
        let (instance, entry) = create_instance(&())?;
        let renderer = create_renderer(&instance)?;
        Ok(Self {
            renderer,
            http: Arc::new(net::linux::LinuxHttp),
            video: Arc::new(video::ffmpeg::FfmpegDecoder),
            instance,
            _entry: entry,
        })
    }

    /// Creates the engine on Android from an app's JNI entry point.
    ///
    /// The engine keeps its own global reference to `activity`, so it must be dropped
    /// on a thread attached to the JVM (e.g. from the Activity's `onDestroy`).
    /// It may be moved to and run on another thread in between.
    ///
    /// # Safety
    /// `env` must be the current thread's `JNIEnv` and `activity` a valid reference
    /// to the `android.app.Activity` that drives the XR session.
    #[cfg(target_os = "android")]
    pub unsafe fn new_android(env: android::JNIEnv, activity: android::JObject) -> Result<Self> {
        let activity = unsafe { android::Activity::new(env, activity) }.ok_or(Error::Jni)?;
        // SAFETY: called from the app's JNI entry point, so the app class loader is current.
        let http: Arc<dyn net::Http> = Arc::new(unsafe { android::http::AndroidHttp::new(env, activity.java_vm()) });
        // SAFETY: vm is the process JavaVM, obj a live global ref to the Activity.
        let platform = unsafe { xr::AndroidPlatformInfo::new(activity.vm(), activity.obj()) };
        let (instance, entry) = create_instance(&platform)?;
        let renderer = create_renderer(&instance)?;
        Ok(Self {
            renderer,
            http,
            video: Arc::new(video::NoVideo),
            instance,
            _entry: entry,
            _activity: activity,
        })
    }

    /// Processes runtime events (session start/stop etc). Returns `false` when the app should quit.
    pub fn poll_events(&mut self) -> Result<bool> {
        #[cfg(not(target_os = "android"))]
        if interrupt::requested() {
            self.renderer.request_exit()?;
        }
        self.renderer.poll_events(&self.instance, &mut xr::EventDataBuffer::new())
    }

    /// Asks the runtime to end the session; [`poll_events`](Self::poll_events) then returns
    /// `false` once it is safe to quit.
    pub fn request_exit(&mut self) -> Result<()> {
        self.renderer.request_exit()
    }

    /// Waits for the next frame (pacing the app to the headset's refresh rate) and samples
    /// input for it. Returns `None` when there is nothing to draw (session not running or
    /// the runtime skipped the frame); otherwise call [`end_frame`](Self::end_frame) next.
    pub fn begin_frame(&mut self) -> Result<Option<Frame>> {
        self.renderer.begin_frame()
    }

    /// Renders `list` to both eyes for the frame from [`begin_frame`](Self::begin_frame).
    pub fn end_frame(&mut self, list: &DrawList) -> Result<()> {
        self.renderer.end_frame(list)
    }

    /// Reads a bundled asset, e.g. `"fonts/NotoSansKR-Regular.ttf"`.
    /// See the [`assets`] module docs for where files are looked up.
    pub fn read_asset(&self, path: &str) -> Result<Vec<u8>> {
        #[cfg(not(target_os = "android"))]
        return assets::read(path);
        #[cfg(target_os = "android")]
        return assets::read(self._activity.asset_manager(), path);
    }

    /// The platform's default HTTP client (see [`net`]). Cheap to clone and usable from any thread.
    pub fn http(&self) -> Arc<dyn net::Http> {
        self.http.clone()
    }

    /// The platform's video decoder (see [`video`]), for [`video::Video::open`].
    pub fn video(&self) -> Arc<dyn video::VideoDecoder> {
        self.video.clone()
    }

    pub fn instance(&self) -> &xr::Instance {
        &self.instance
    }
}

// Apps may run the engine on a dedicated thread (required on Android).
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<Engine>();
};

fn create_instance(platform: &(impl xr::PlatformInfo + ?Sized)) -> Result<(xr::Instance, xr::Entry)> {
    // SAFETY: the loader found on the library search path is assumed to be spec-conforming.
    let entry = unsafe { xr::Entry::load(platform) }.map_err(|e| Error::Load(format!("OpenXR loader: {e}")))?;

    let available = entry.enumerate_extensions()?;
    if !available.khr_vulkan_enable2 {
        return Err(Error::MissingExtension("XR_KHR_vulkan_enable2"));
    }

    let mut extensions = xr::ExtensionSet::default();
    extensions.khr_vulkan_enable2 = true;
    #[cfg(target_os = "android")]
    {
        extensions.khr_android_create_instance = true;
    }

    let app_info = xr::ApplicationInfo {
        application_name: "pilot",
        application_version: 0,
        engine_name: "pilot",
        engine_version: 0,
        api_version: xr::Version::new(1, 0, 0),
    };
    let instance = entry.create_instance(&app_info, &extensions, &[], platform)?;

    let props = instance.properties()?;
    info!("OpenXR runtime: {} {}", props.runtime_name, props.runtime_version);

    Ok((instance, entry))
}

fn create_renderer(instance: &xr::Instance) -> Result<Renderer> {
    let system = instance.system(xr::FormFactor::HEAD_MOUNTED_DISPLAY)?;
    Renderer::new(instance, system)
}
