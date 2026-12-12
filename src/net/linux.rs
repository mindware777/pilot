//! Default client for desktop Linux: `std::net` + HTTP/1.1, TLS via the system libssl.

use std::net::{TcpStream, ToSocketAddrs};

use super::{Http, Request, Response, Url, http1, tls};
use crate::{Error, Result};

const MAX_REDIRECTS: usize = 5;

pub struct LinuxHttp;

impl Http for LinuxHttp {
    fn send(&self, request: &Request) -> Result<Response> {
        let mut url = Url::parse(&request.url)?;
        for _ in 0..=MAX_REDIRECTS {
            let tcp = connect(&url, request)?;
            let response = if url.https {
                http1::exchange(tls::TlsStream::connect(tcp, &url.host)?, &url, request)?
            } else {
                http1::exchange(tcp, &url, request)?
            };
            match (response.status, response.header("location")) {
                (301 | 302 | 303 | 307 | 308, Some(location)) => url = url.join(location)?,
                _ => return Ok(response),
            }
        }
        Err(Error::Net(format!("{}: too many redirects", request.url)))
    }
}

fn connect(url: &Url, request: &Request) -> Result<TcpStream> {
    let addrs = (url.host.as_str(), url.port)
        .to_socket_addrs()
        .map_err(|e| Error::Net(format!("{}: resolve: {e}", url.host)))?;
    let mut last = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, request.timeout) {
            Ok(tcp) => {
                let _ = tcp.set_read_timeout(Some(request.timeout));
                let _ = tcp.set_write_timeout(Some(request.timeout));
                let _ = tcp.set_nodelay(true);
                return Ok(tcp);
            }
            Err(e) => last = Some(e),
        }
    }
    Err(Error::Net(match last {
        Some(e) => format!("{}: connect: {e}", url.host),
        None => format!("{}: no addresses", url.host),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real network: set `PILOT_TEST_NET=1` to run.
    #[test]
    fn fetches_over_https() {
        if std::env::var_os("PILOT_TEST_NET").is_none() {
            return;
        }
        let url = "https://upload.wikimedia.org/wikipedia/commons/4/47/PNG_transparency_demonstration_1.png";
        let resp = LinuxHttp.send(&Request::get(url)).unwrap();
        assert_eq!(resp.status, 200);
        let body = resp.bytes(10 << 20).unwrap();
        assert_eq!(&body[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(body.len(), 224566);
        // Redirect (http -> https) and a bad certificate host.
        assert!(LinuxHttp.send(&Request::get("http://github.com/")).unwrap().status < 400);
        assert!(LinuxHttp.send(&Request::get("https://wrong.host.badssl.com/")).is_err());
    }
}
