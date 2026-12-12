//! Networking slot, after GPUI's `HttpClient`: the engine defines the [`Http`] trait and ships a
//! platform default ([`Engine::http`](crate::Engine::http)); apps may plug their own.
//!
//! - Linux: HTTP/1.1 written on `std::net`; TLS through the system `libssl.so.3`, loaded at
//!   runtime (no crate, no link-time dependency).
//! - Android: Java's `HttpURLConnection` through a small Kotlin helper (`PilotHttp.kt`) the app
//!   includes from `pilot/android/kotlin`.
//!
//! Requests are blocking; run them off the frame loop with [`task::spawn`](crate::task::spawn).
//! Bodies are streams, so large downloads and media can be consumed incrementally.

#[cfg(not(target_os = "android"))]
mod http1;
#[cfg(not(target_os = "android"))]
pub(crate) mod linux;
#[cfg(not(target_os = "android"))]
mod tls;

use std::io::Read;
use std::time::Duration;

use crate::{Error, Result};

pub const USER_AGENT: &str = concat!("pilot/", env!("CARGO_PKG_VERSION"));

#[derive(Clone, Debug)]
pub struct Request {
    pub url: String,
    /// Extra headers (`Host`, `User-Agent` and `Connection` are added by the client).
    pub headers: Vec<(String, String)>,
    /// Connect and per-read timeout.
    pub timeout: Duration,
}

impl Request {
    pub fn get(url: impl Into<String>) -> Self {
        Self { url: url.into(), headers: Vec::new(), timeout: Duration::from_secs(20) }
    }

    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }
}

pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Box<dyn Read + Send>,
}

impl Response {
    /// First header named `name` (case-insensitive).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    /// Reads the whole body, failing on non-2xx status or more than `limit` bytes.
    pub fn bytes(mut self, limit: usize) -> Result<Vec<u8>> {
        if !(200..300).contains(&self.status) {
            return Err(Error::Net(format!("HTTP {}", self.status)));
        }
        let mut data = Vec::with_capacity(self.header("content-length").and_then(|v| v.parse().ok()).unwrap_or(0).min(limit));
        (&mut self.body).take(limit as u64 + 1).read_to_end(&mut data).map_err(|e| Error::Net(format!("read body: {e}")))?;
        if data.len() > limit {
            return Err(Error::Net(format!("body larger than {limit} bytes")));
        }
        Ok(data)
    }
}

impl std::fmt::Debug for Response {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Response").field("status", &self.status).field("headers", &self.headers).finish_non_exhaustive()
    }
}

/// The HTTP slot. Implementations follow redirects.
pub trait Http: Send + Sync + 'static {
    fn send(&self, request: &Request) -> Result<Response>;
}

/// Used until a real client is set: every request fails.
pub struct NoHttp;

impl Http for NoHttp {
    fn send(&self, request: &Request) -> Result<Response> {
        Err(Error::Net(format!("{}: no HTTP client set", request.url)))
    }
}

/// `http(s)://host[:port]/path?query`, the parts a client needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Url {
    pub https: bool,
    pub host: String,
    pub port: u16,
    /// Path and query, starting with `/`.
    pub target: String,
}

impl Url {
    pub fn parse(url: &str) -> Result<Self> {
        let bad = || Error::Net(format!("{url}: not an http(s) URL"));
        let (scheme, rest) = url.split_once("://").ok_or_else(bad)?;
        let https = match scheme.to_ascii_lowercase().as_str() {
            "https" => true,
            "http" => false,
            _ => return Err(bad()),
        };
        let rest = rest.split('#').next().unwrap_or_default();
        let (authority, target) = match rest.find(['/', '?']) {
            Some(i) if rest.as_bytes()[i] == b'/' => (&rest[..i], rest[i..].to_string()),
            Some(i) => (&rest[..i], format!("/{}", &rest[i..])),
            None => (rest, "/".to_string()),
        };
        let authority = authority.rsplit('@').next().unwrap_or_default();
        let (host, port) = match authority.rsplit_once(':') {
            Some((h, p)) if !h.ends_with(']') || authority.starts_with('[') => {
                (h, p.parse().map_err(|_| bad())?)
            }
            _ => (authority, if https { 443 } else { 80 }),
        };
        if host.is_empty() {
            return Err(bad());
        }
        Ok(Self { https, host: host.trim_matches(['[', ']']).to_string(), port, target })
    }

    /// Resolves a `Location` header against this URL.
    pub fn join(&self, location: &str) -> Result<Self> {
        if location.contains("://") {
            return Self::parse(location);
        }
        let scheme = if self.https { "https" } else { "http" };
        let origin = format!("{scheme}://{}:{}", self.host, self.port);
        if let Some(rest) = location.strip_prefix("//") {
            return Self::parse(&format!("{scheme}://{rest}"));
        }
        if location.starts_with('/') {
            return Self::parse(&format!("{origin}{location}"));
        }
        let path = self.target.split('?').next().unwrap_or("/");
        let dir = &path[..path.rfind('/').map_or(0, |i| i + 1)];
        Self::parse(&format!("{origin}{dir}{location}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_urls() {
        let u = Url::parse("https://example.com/a/b.png?x=1#frag").unwrap();
        assert_eq!(u, Url { https: true, host: "example.com".into(), port: 443, target: "/a/b.png?x=1".into() });
        let u = Url::parse("http://localhost:8080").unwrap();
        assert_eq!((u.host.as_str(), u.port, u.target.as_str()), ("localhost", 8080, "/"));
        let u = Url::parse("http://h?q").unwrap();
        assert_eq!(u.target, "/?q");
        assert!(Url::parse("ftp://x").is_err());
    }

    #[test]
    fn joins_redirects() {
        let base = Url::parse("https://a.com/dir/file?q").unwrap();
        assert_eq!(base.join("/x").unwrap().target, "/x");
        assert_eq!(base.join("y.png").unwrap().target, "/dir/y.png");
        assert_eq!(base.join("//b.com/z").unwrap().host, "b.com");
        assert_eq!(base.join("http://c.com/").unwrap(), Url::parse("http://c.com/").unwrap());
    }
}
