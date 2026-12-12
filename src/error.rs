use std::fmt;

use ash::vk;
use openxr as xr;

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug)]
pub enum Error {
    /// The OpenXR loader library could not be loaded.
    Load(String),
    /// The runtime does not offer a required OpenXR extension.
    MissingExtension(&'static str),
    /// The runtime or GPU lacks something pilot requires.
    Unsupported(String),
    /// A font file could not be parsed.
    Font(String),
    /// An asset could not be read.
    Asset(String),
    /// A network request failed.
    Net(String),
    /// An image could not be decoded.
    Image(String),
    /// The engine API was called in the wrong order.
    Usage(&'static str),
    /// A JNI call failed (Android only).
    Jni,
    Xr(xr::sys::Result),
    Vk(vk::Result),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Load(msg) => write!(f, "failed to load {msg}"),
            Error::MissingExtension(name) => write!(f, "OpenXR runtime lacks {name}"),
            Error::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            Error::Font(msg) => write!(f, "font: {msg}"),
            Error::Asset(msg) => write!(f, "asset: {msg}"),
            Error::Net(msg) => write!(f, "network: {msg}"),
            Error::Image(msg) => write!(f, "image: {msg}"),
            Error::Usage(msg) => write!(f, "API misuse: {msg}"),
            Error::Jni => f.write_str("JNI call failed"),
            Error::Xr(r) => write!(f, "OpenXR error: {r}"),
            Error::Vk(r) => write!(f, "Vulkan error: {r}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<xr::sys::Result> for Error {
    fn from(r: xr::sys::Result) -> Self {
        Error::Xr(r)
    }
}

impl From<vk::Result> for Error {
    fn from(r: vk::Result) -> Self {
        Error::Vk(r)
    }
}
