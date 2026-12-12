//! Android HTTP backend: forwards to the Kotlin helper `com.mindware.pilot.PilotHttp`
//! (pilot/android/kotlin), which uses `HttpURLConnection` — Android's TLS and CA store.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::io::Read;
use std::ptr;

use super::{
    JInt, JNIEnv, JObject, JavaVM, clear_exception, delete_global_ref, delete_local_ref, get_env, new_global_ref, table_fn,
};
use crate::net::{Http, Request, Response};
use crate::{Error, Result};

const CLASS: &CStr = c"com/mindware/pilot/PilotHttp";
const BUFFER: usize = 64 * 1024;

// JNINativeInterface indices
const FIND_CLASS: usize = 6;
const GET_METHOD_ID: usize = 33;
const CALL_INT_METHOD_A: usize = 51;
const CALL_VOID_METHOD_A: usize = 63;
const GET_FIELD_ID: usize = 94;
const GET_OBJECT_FIELD: usize = 95;
const GET_INT_FIELD: usize = 100;
const GET_STATIC_METHOD_ID: usize = 113;
const CALL_STATIC_OBJECT_METHOD_A: usize = 116;
const NEW_STRING_UTF: usize = 167;
const GET_STRING_UTF_CHARS: usize = 169;
const RELEASE_STRING_UTF_CHARS: usize = 170;
const NEW_BYTE_ARRAY: usize = 176;
const GET_BYTE_ARRAY_REGION: usize = 200;
// JNIInvokeInterface indices
const ATTACH_CURRENT_THREAD: usize = 4;
const DETACH_CURRENT_THREAD: usize = 5;

type Id = *mut c_void;
/// `jvalue`: a 64-bit union; objects as pointers, ints in the low 32 bits.
type JValue = u64;

macro_rules! jni {
    ($env:expr, $index:expr, fn($($arg:ty),*) -> $ret:ty, $($val:expr),*) => {{
        type F = unsafe extern "system" fn(JNIEnv, $($arg),*) -> $ret;
        std::mem::transmute::<*const c_void, F>(table_fn($env, $index))($env, $($val),*)
    }};
}

/// Detaches the thread from the JVM when it exits (ART aborts if an attached thread exits).
struct Attached(JavaVM);

impl Drop for Attached {
    fn drop(&mut self) {
        type F = unsafe extern "system" fn(JavaVM) -> JInt;
        unsafe { std::mem::transmute::<*const c_void, F>(table_fn(self.0, DETACH_CURRENT_THREAD))(self.0) };
    }
}

// Already const-initialized; clippy misreads the macro expansion.
#[allow(clippy::missing_const_for_thread_local)]
mod attached {
    use super::*;
    thread_local! {
        pub(super) static ATTACHED: RefCell<Option<Attached>> = const { RefCell::new(None) };
    }
}
use attached::ATTACHED;

/// The current thread's `JNIEnv`, attaching the thread (until it exits) if needed.
unsafe fn env(vm: JavaVM) -> Result<JNIEnv> {
    if let Some(env) = unsafe { get_env(vm) } {
        return Ok(env);
    }
    type F = unsafe extern "system" fn(JavaVM, *mut JNIEnv, *mut c_void) -> JInt;
    let mut env: JNIEnv = ptr::null();
    let r = unsafe { std::mem::transmute::<*const c_void, F>(table_fn(vm, ATTACH_CURRENT_THREAD))(vm, &mut env, ptr::null_mut()) };
    if r != 0 || env.is_null() {
        return Err(Error::Jni);
    }
    ATTACHED.with(|a| *a.borrow_mut() = Some(Attached(vm)));
    Ok(env)
}

unsafe fn new_string(env: JNIEnv, s: &str) -> Result<JObject> {
    let c = CString::new(s).map_err(|_| Error::Net("string contains NUL".into()))?;
    let j = unsafe { jni!(env, NEW_STRING_UTF, fn(*const c_char) -> JObject, c.as_ptr()) };
    if j.is_null() {
        unsafe { clear_exception(env) };
        return Err(Error::Jni);
    }
    Ok(j)
}

/// Copies a Java string to Rust and deletes the local ref.
unsafe fn take_string(env: JNIEnv, j: JObject) -> String {
    if j.is_null() {
        return String::new();
    }
    unsafe {
        let chars = jni!(env, GET_STRING_UTF_CHARS, fn(JObject, *mut u8) -> *const c_char, j, ptr::null_mut());
        let s = if chars.is_null() { String::new() } else { CStr::from_ptr(chars).to_string_lossy().into_owned() };
        if !chars.is_null() {
            jni!(env, RELEASE_STRING_UTF_CHARS, fn(JObject, *const c_char) -> (), j, chars);
        }
        delete_local_ref(env, j);
        s
    }
}

pub(crate) struct AndroidHttp {
    vm: JavaVM,
    /// Global ref to the PilotHttp class; null if the app didn't include PilotHttp.kt.
    class: JObject,
    open: Id,
    status: Id,
    headers: Id,
    error: Id,
    read: Id,
    close: Id,
}

// SAFETY: the JavaVM pointer, global refs and method/field ids are valid on every thread.
unsafe impl Send for AndroidHttp {}
unsafe impl Sync for AndroidHttp {}

impl AndroidHttp {
    /// # Safety
    /// Must run on a thread whose class loader sees the app's classes (the thread of a JNI
    /// call from the app, e.g. `nativeCreate`), with `env` being that thread's `JNIEnv`.
    pub(crate) unsafe fn new(env: JNIEnv, vm: JavaVM) -> Self {
        let mut http = Self {
            vm,
            class: ptr::null_mut(),
            open: ptr::null_mut(),
            status: ptr::null_mut(),
            headers: ptr::null_mut(),
            error: ptr::null_mut(),
            read: ptr::null_mut(),
            close: ptr::null_mut(),
        };
        unsafe {
            let local = jni!(env, FIND_CLASS, fn(*const c_char) -> JObject, CLASS.as_ptr());
            if local.is_null() {
                clear_exception(env);
                warn!("PilotHttp.kt not found in the app: HTTP disabled (include pilot/android/kotlin in Gradle)");
                return http;
            }
            let class = new_global_ref(env, local);
            delete_local_ref(env, local);
            let method = |name: &CStr, sig: &CStr| {
                jni!(env, GET_METHOD_ID, fn(JObject, *const c_char, *const c_char) -> Id, class, name.as_ptr(), sig.as_ptr())
            };
            let field = |name: &CStr, sig: &CStr| {
                jni!(env, GET_FIELD_ID, fn(JObject, *const c_char, *const c_char) -> Id, class, name.as_ptr(), sig.as_ptr())
            };
            http.open = jni!(
                env,
                GET_STATIC_METHOD_ID,
                fn(JObject, *const c_char, *const c_char) -> Id,
                class,
                c"open".as_ptr(),
                c"(Ljava/lang/String;Ljava/lang/String;I)Lcom/mindware/pilot/PilotHttp;".as_ptr()
            );
            http.status = field(c"status", c"I");
            http.headers = field(c"headers", c"Ljava/lang/String;");
            http.error = field(c"error", c"Ljava/lang/String;");
            http.read = method(c"read", c"([BI)I");
            http.close = method(c"close", c"()V");
            let ids = [http.open, http.status, http.headers, http.error, http.read, http.close];
            if clear_exception(env) || ids.iter().any(|id| id.is_null()) {
                warn!("PilotHttp.kt does not match this pilot version: HTTP disabled");
                delete_global_ref(env, class);
                return http;
            }
            http.class = class;
        }
        http
    }
}

impl Http for AndroidHttp {
    fn send(&self, request: &Request) -> Result<Response> {
        if self.class.is_null() {
            return Err(Error::Net("PilotHttp.kt is not included in the app".into()));
        }
        unsafe {
            let env = env(self.vm)?;
            let mut header_lines = format!("User-Agent: {}\n", crate::net::USER_AGENT);
            for (k, v) in &request.headers {
                header_lines.push_str(&format!("{k}: {v}\n"));
            }
            let url = new_string(env, &request.url)?;
            let headers = match new_string(env, &header_lines) {
                Ok(h) => h,
                Err(e) => {
                    delete_local_ref(env, url);
                    return Err(e);
                }
            };
            let timeout = request.timeout.as_millis().min(i32::MAX as u128) as i32;
            let args: [JValue; 3] = [url as JValue, headers as JValue, timeout as u32 as JValue];
            let obj = jni!(env, CALL_STATIC_OBJECT_METHOD_A, fn(JObject, Id, *const JValue) -> JObject, self.class, self.open, args.as_ptr());
            delete_local_ref(env, url);
            delete_local_ref(env, headers);
            if clear_exception(env) || obj.is_null() {
                return Err(Error::Net(format!("{}: PilotHttp.open threw", request.url)));
            }

            let status = jni!(env, GET_INT_FIELD, fn(JObject, Id) -> JInt, obj, self.status);
            if status < 0 {
                let msg = take_string(env, jni!(env, GET_OBJECT_FIELD, fn(JObject, Id) -> JObject, obj, self.error));
                jni!(env, CALL_VOID_METHOD_A, fn(JObject, Id, *const JValue) -> (), obj, self.close, ptr::null());
                clear_exception(env);
                delete_local_ref(env, obj);
                return Err(Error::Net(format!("{}: {msg}", request.url)));
            }
            let header_text = take_string(env, jni!(env, GET_OBJECT_FIELD, fn(JObject, Id) -> JObject, obj, self.headers));
            let headers = header_text
                .lines()
                .filter_map(|l| l.split_once(':'))
                .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                .collect();

            let buffer_local = jni!(env, NEW_BYTE_ARRAY, fn(JInt) -> JObject, BUFFER as JInt);
            let body = AndroidBody {
                vm: self.vm,
                obj: new_global_ref(env, obj),
                buffer: if buffer_local.is_null() { ptr::null_mut() } else { new_global_ref(env, buffer_local) },
                read: self.read,
                close: self.close,
            };
            delete_local_ref(env, obj);
            if !buffer_local.is_null() {
                delete_local_ref(env, buffer_local);
            }
            if clear_exception(env) || body.obj.is_null() || body.buffer.is_null() {
                return Err(Error::Jni);
            }
            Ok(Response { status: status as u16, headers, body: Box::new(body) })
        }
    }
}

impl Drop for AndroidHttp {
    fn drop(&mut self) {
        if self.class.is_null() {
            return;
        }
        if let Ok(env) = unsafe { env(self.vm) } {
            unsafe { delete_global_ref(env, self.class) };
        }
    }
}

/// Response body streamed from `PilotHttp.read`.
struct AndroidBody {
    vm: JavaVM,
    obj: JObject,
    buffer: JObject,
    read: Id,
    close: Id,
}

// SAFETY: global refs and method ids are valid on every thread; the body is used by one thread at a time.
unsafe impl Send for AndroidBody {}

impl Read for AndroidBody {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let jni_err = || std::io::Error::other("JNI failure");
        unsafe {
            let env = env(self.vm).map_err(|_| jni_err())?;
            let len = out.len().min(BUFFER) as JInt;
            let args: [JValue; 2] = [self.buffer as JValue, len as u32 as JValue];
            let n = jni!(env, CALL_INT_METHOD_A, fn(JObject, Id, *const JValue) -> JInt, self.obj, self.read, args.as_ptr());
            if clear_exception(env) {
                return Err(jni_err());
            }
            match n {
                -1 => Ok(0),
                n if n < 0 => Err(std::io::Error::other("HTTP body read failed")),
                n => {
                    jni!(env, GET_BYTE_ARRAY_REGION, fn(JObject, JInt, JInt, *mut i8) -> (), self.buffer, 0, n, out.as_mut_ptr().cast());
                    Ok(n as usize)
                }
            }
        }
    }
}

impl Drop for AndroidBody {
    fn drop(&mut self) {
        unsafe {
            let Ok(env) = env(self.vm) else { return };
            jni!(env, CALL_VOID_METHOD_A, fn(JObject, Id, *const JValue) -> (), self.obj, self.close, ptr::null());
            clear_exception(env);
            delete_global_ref(env, self.obj);
            delete_global_ref(env, self.buffer);
        }
    }
}
