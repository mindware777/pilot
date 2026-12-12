//! HTTP/1.1 over any byte stream: one request per connection (`Connection: close`).

use std::io::{BufRead, BufReader, Read, Write};

use super::{Request, Response, USER_AGENT, Url};
use crate::{Error, Result};

const MAX_HEAD: usize = 64 * 1024;

pub(crate) fn exchange<S: Read + Write + Send + 'static>(mut stream: S, url: &Url, req: &Request) -> Result<Response> {
    let net = |what: &str, e: std::io::Error| Error::Net(format!("{}: {what}: {e}", url.host));
    let default_port = if url.https { 443 } else { 80 };
    let host = if url.port == default_port { url.host.clone() } else { format!("{}:{}", url.host, url.port) };
    let mut head = format!(
        "GET {} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: {USER_AGENT}\r\nAccept: */*\r\nConnection: close\r\n",
        url.target
    );
    for (k, v) in &req.headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).map_err(|e| net("send", e))?;
    stream.flush().map_err(|e| net("send", e))?;

    let mut reader = BufReader::with_capacity(16 * 1024, stream);
    let mut read_line = |budget: &mut usize| -> Result<String> {
        let mut line = Vec::new();
        let n = (&mut reader).take(*budget as u64).read_until(b'\n', &mut line).map_err(|e| net("receive", e))?;
        if n == 0 || !line.ends_with(b"\n") {
            return Err(Error::Net(format!("{}: truncated response head", url.host)));
        }
        *budget -= n;
        Ok(String::from_utf8_lossy(&line).trim_end().to_string())
    };

    let mut budget = MAX_HEAD;
    let (status, headers) = loop {
        let status_line = read_line(&mut budget)?;
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .filter(|_| status_line.starts_with("HTTP/1."))
            .ok_or_else(|| Error::Net(format!("{}: bad status line {status_line:?}", url.host)))?;
        let mut headers = Vec::new();
        loop {
            let line = read_line(&mut budget)?;
            if line.is_empty() {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                headers.push((k.trim().to_string(), v.trim().to_string()));
            }
        }
        if !(100..200).contains(&status) {
            break (status, headers);
        }
    };

    let get = |name: &str| headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str());
    let body: Box<dyn Read + Send> = if status == 204 || status == 304 {
        Box::new(std::io::empty())
    } else if get("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked")) {
        Box::new(Chunked { inner: reader, remaining: 0, done: false })
    } else if let Some(len) = get("content-length").and_then(|v| v.parse::<u64>().ok()) {
        Box::new(reader.take(len))
    } else {
        Box::new(reader)
    };
    Ok(Response { status, headers, body })
}

/// `Transfer-Encoding: chunked` decoder.
struct Chunked<R> {
    inner: R,
    remaining: u64,
    done: bool,
}

impl<R: BufRead> Chunked<R> {
    fn line(&mut self) -> std::io::Result<String> {
        let mut line = String::new();
        (&mut self.inner).take(4096).read_line(&mut line)?;
        if !line.ends_with('\n') {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "truncated chunk header"));
        }
        Ok(line.trim_end().to_string())
    }
}

impl<R: BufRead> Read for Chunked<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        if self.remaining == 0 {
            let line = self.line()?;
            let size = line.split(';').next().unwrap_or_default().trim();
            self.remaining = u64::from_str_radix(size, 16)
                .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("bad chunk size {size:?}")))?;
            if self.remaining == 0 {
                while !self.line()?.is_empty() {} // trailers
                self.done = true;
                return Ok(0);
            }
        }
        let want = buf.len().min(self.remaining as usize);
        let n = self.inner.read(&mut buf[..want])?;
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "truncated chunk"));
        }
        self.remaining -= n as u64;
        if self.remaining == 0 {
            self.line()?; // CRLF after the data
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A fake connection: canned response, request bytes discarded.
    struct Fake(Cursor<Vec<u8>>);
    impl Read for Fake {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(b)
        }
    }
    impl Write for Fake {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn run(raw: &str) -> (u16, String) {
        let url = Url::parse("http://x/").unwrap();
        let resp = exchange(Fake(Cursor::new(raw.as_bytes().to_vec())), &url, &Request::get("http://x/")).unwrap();
        let status = resp.status;
        let mut body = String::new();
        let mut r = resp.body;
        r.read_to_string(&mut body).unwrap();
        (status, body)
    }

    #[test]
    fn content_length_and_chunked() {
        assert_eq!(run("HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhelloEXTRA"), (200, "hello".into()));
        assert_eq!(
            run("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n6;x=y\r\npedia \r\n0\r\nT: 1\r\n\r\n"),
            (200, "Wikipedia ".into())
        );
        assert_eq!(run("HTTP/1.1 100 Continue\r\n\r\nHTTP/1.0 404 Not Found\r\n\r\ngone"), (404, "gone".into()));
    }
}
