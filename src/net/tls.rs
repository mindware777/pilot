//! TLS client over the system OpenSSL (`libssl.so.3`), loaded with `dlopen` on first use.
//! Only the dozen functions a verifying client needs are bound. Certificates are checked
//! against the system CA store, including the host name.

use std::ffi::{CStr, CString, c_char, c_int, c_long, c_void};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::fd::AsRawFd;
use std::sync::OnceLock;

use crate::dl::Library;
use crate::{Error, Result};

const SSL_VERIFY_PEER: c_int = 1;
const SSL_CTRL_SET_TLSEXT_HOSTNAME: c_int = 55;
const TLSEXT_NAMETYPE_HOST_NAME: c_long = 0;
const SSL_ERROR_ZERO_RETURN: c_int = 6;

type Ptr = *mut c_void;

struct Lib {
    ctx: Ptr,
    ssl_new: unsafe extern "C" fn(Ptr) -> Ptr,
    ssl_free: unsafe extern "C" fn(Ptr),
    set_fd: unsafe extern "C" fn(Ptr, c_int) -> c_int,
    ctrl: unsafe extern "C" fn(Ptr, c_int, c_long, Ptr) -> c_long,
    set1_host: unsafe extern "C" fn(Ptr, *const c_char) -> c_int,
    connect: unsafe extern "C" fn(Ptr) -> c_int,
    read: unsafe extern "C" fn(Ptr, Ptr, c_int) -> c_int,
    write: unsafe extern "C" fn(Ptr, *const c_void, c_int) -> c_int,
    get_error: unsafe extern "C" fn(Ptr, c_int) -> c_int,
    shutdown: unsafe extern "C" fn(Ptr) -> c_int,
    verify_result: unsafe extern "C" fn(Ptr) -> c_long,
    err_get: unsafe extern "C" fn() -> std::ffi::c_ulong,
    err_string: unsafe extern "C" fn(std::ffi::c_ulong, *mut c_char, usize),
}

// SAFETY: an SSL_CTX may be shared between threads once configured; the rest are fn pointers.
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

fn lib() -> Result<&'static Lib> {
    static LIB: OnceLock<std::result::Result<Lib, String>> = OnceLock::new();
    LIB.get_or_init(load).as_ref().map_err(|e| Error::Net(format!("TLS unavailable: {e}")))
}

fn load() -> std::result::Result<Lib, String> {
    let lib = Library::open(&[c"libssl.so.3", c"libssl.so"])?;
    unsafe {
        let init: unsafe extern "C" fn(u64, Ptr) -> c_int = lib.get(c"OPENSSL_init_ssl")?;
        let method: unsafe extern "C" fn() -> Ptr = lib.get(c"TLS_client_method")?;
        let ctx_new: unsafe extern "C" fn(Ptr) -> Ptr = lib.get(c"SSL_CTX_new")?;
        let default_paths: unsafe extern "C" fn(Ptr) -> c_int = lib.get(c"SSL_CTX_set_default_verify_paths")?;
        let set_verify: unsafe extern "C" fn(Ptr, c_int, Ptr) = lib.get(c"SSL_CTX_set_verify")?;
        init(0, std::ptr::null_mut());
        let ctx = ctx_new(method());
        if ctx.is_null() {
            return Err("SSL_CTX_new failed".into());
        }
        if default_paths(ctx) != 1 {
            return Err("no system CA certificates".into());
        }
        set_verify(ctx, SSL_VERIFY_PEER, std::ptr::null_mut());
        Ok(Lib {
            ctx,
            ssl_new: lib.get(c"SSL_new")?,
            ssl_free: lib.get(c"SSL_free")?,
            set_fd: lib.get(c"SSL_set_fd")?,
            ctrl: lib.get(c"SSL_ctrl")?,
            set1_host: lib.get(c"SSL_set1_host")?,
            connect: lib.get(c"SSL_connect")?,
            read: lib.get(c"SSL_read")?,
            write: lib.get(c"SSL_write")?,
            get_error: lib.get(c"SSL_get_error")?,
            shutdown: lib.get(c"SSL_shutdown")?,
            verify_result: lib.get(c"SSL_get_verify_result")?,
            err_get: lib.get(c"ERR_get_error")?,
            err_string: lib.get(c"ERR_error_string_n")?,
        })
    }
}

impl Lib {
    /// Drains OpenSSL's thread-local error queue into a message.
    fn errors(&self) -> String {
        let mut out = Vec::new();
        loop {
            let code = unsafe { (self.err_get)() };
            if code == 0 {
                break;
            }
            let mut buf = [0 as c_char; 256];
            unsafe { (self.err_string)(code, buf.as_mut_ptr(), buf.len()) };
            out.push(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned());
        }
        out.join("; ")
    }
}

pub(crate) struct TlsStream {
    lib: &'static Lib,
    ssl: Ptr,
    // Owns the socket `ssl` reads from; dropped after `ssl` is freed.
    _tcp: TcpStream,
}

// SAFETY: the SSL object is used by one thread at a time (TlsStream is not Sync).
unsafe impl Send for TlsStream {}

impl TlsStream {
    pub fn connect(tcp: TcpStream, host: &str) -> Result<Self> {
        let lib = lib()?;
        let fail = |what: &str| Error::Net(format!("{host}: TLS {what}: {}", lib.errors()));
        let name = CString::new(host).map_err(|_| Error::Net(format!("{host}: bad host name")))?;
        unsafe {
            let ssl = (lib.ssl_new)(lib.ctx);
            if ssl.is_null() {
                return Err(fail("setup"));
            }
            let stream = Self { lib, ssl, _tcp: tcp };
            if (lib.set_fd)(ssl, stream._tcp.as_raw_fd()) != 1 {
                return Err(fail("setup"));
            }
            // SNI, then certificate host-name verification.
            (lib.ctrl)(ssl, SSL_CTRL_SET_TLSEXT_HOSTNAME, TLSEXT_NAMETYPE_HOST_NAME, name.as_ptr() as Ptr);
            if (lib.set1_host)(ssl, name.as_ptr()) != 1 {
                return Err(fail("setup"));
            }
            if (lib.connect)(ssl) != 1 {
                let verify = (lib.verify_result)(ssl);
                let detail = if verify != 0 { format!(" (certificate verify error {verify})") } else { String::new() };
                return Err(Error::Net(format!("{host}: TLS handshake failed{detail}: {}", lib.errors())));
            }
            Ok(stream)
        }
    }
}

impl Read for TlsStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let len = buf.len().min(c_int::MAX as usize) as c_int;
        let n = unsafe { (self.lib.read)(self.ssl, buf.as_mut_ptr().cast(), len) };
        if n > 0 {
            return Ok(n as usize);
        }
        match unsafe { (self.lib.get_error)(self.ssl, n) } {
            SSL_ERROR_ZERO_RETURN => Ok(0),
            code => {
                let os = std::io::Error::last_os_error();
                let detail = self.lib.errors();
                // A peer that closes without close_notify: treat as EOF (bodies are length-checked).
                if detail.is_empty() && os.raw_os_error().unwrap_or(0) == 0 {
                    return Ok(0);
                }
                Err(std::io::Error::other(format!("TLS read error {code}: {detail} {os}")))
            }
        }
    }
}

impl Write for TlsStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let len = buf.len().min(c_int::MAX as usize) as c_int;
        let n = unsafe { (self.lib.write)(self.ssl, buf.as_ptr().cast(), len) };
        if n > 0 {
            Ok(n as usize)
        } else {
            Err(std::io::Error::other(format!("TLS write failed: {}", self.lib.errors())))
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for TlsStream {
    fn drop(&mut self) {
        unsafe {
            (self.lib.shutdown)(self.ssl);
            (self.lib.ssl_free)(self.ssl);
        }
    }
}
