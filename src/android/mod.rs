//! Android support: the minimal JNI surface an app needs to hand its Activity to the engine.
//!
//! The app owns its JNI entry points (`Java_..._nativeXxx`) and calls
//! [`Engine::new_android`](crate::Engine::new_android) from them.
//!
//! Hand-written JNI: only the few functions we call are bound, by their index in the
//! `JNINativeInterface` / `JNIInvokeInterface` tables (see the NDK's `jni.h`).

// Each JNI call transmutes a table slot to its `F` signature, declared right above it.
#![allow(clippy::missing_transmute_annotations)]

pub(crate) mod http;

use std::ffi::{CStr, c_char, c_void};
use std::ptr;

/// `JNIEnv*`: pointer to a pointer to the `JNINativeInterface` function table.
pub type JNIEnv = *const *const *const c_void;
/// `JavaVM*`: pointer to a pointer to the `JNIInvokeInterface` function table.
pub type JavaVM = *const *const *const c_void;
pub type JObject = *mut c_void;
pub type JInt = i32;
pub type JLong = i64;

pub const JNI_OK: JInt = 0;
pub const JNI_VERSION_1_6: JInt = 0x0001_0006;

// JNINativeInterface indices
const EXCEPTION_CLEAR: usize = 17;
const NEW_GLOBAL_REF: usize = 21;
const DELETE_GLOBAL_REF: usize = 22;
const DELETE_LOCAL_REF: usize = 23;
const GET_OBJECT_CLASS: usize = 31;
const GET_METHOD_ID: usize = 33;
const CALL_OBJECT_METHOD_A: usize = 36;
const GET_JAVA_VM: usize = 219;
const EXCEPTION_CHECK: usize = 228;
// JNIInvokeInterface indices
const GET_ENV: usize = 6;

pub(crate) unsafe fn table_fn(table: *const *const *const c_void, index: usize) -> *const c_void {
    // SAFETY: caller passes a valid JNIEnv/JavaVM and an index inside its function table.
    unsafe { *(*table).add(index) }
}

pub(crate) unsafe fn new_global_ref(env: JNIEnv, obj: JObject) -> JObject {
    type F = unsafe extern "system" fn(JNIEnv, JObject) -> JObject;
    unsafe { std::mem::transmute::<_, F>(table_fn(env, NEW_GLOBAL_REF))(env, obj) }
}

pub(crate) unsafe fn delete_global_ref(env: JNIEnv, obj: JObject) {
    type F = unsafe extern "system" fn(JNIEnv, JObject);
    unsafe { std::mem::transmute::<_, F>(table_fn(env, DELETE_GLOBAL_REF))(env, obj) }
}

pub(crate) unsafe fn delete_local_ref(env: JNIEnv, obj: JObject) {
    type F = unsafe extern "system" fn(JNIEnv, JObject);
    unsafe { std::mem::transmute::<_, F>(table_fn(env, DELETE_LOCAL_REF))(env, obj) }
}

/// Clears any pending Java exception; returns whether there was one.
pub(crate) unsafe fn clear_exception(env: JNIEnv) -> bool {
    type Check = unsafe extern "system" fn(JNIEnv) -> u8;
    type Clear = unsafe extern "system" fn(JNIEnv);
    unsafe {
        let pending = std::mem::transmute::<_, Check>(table_fn(env, EXCEPTION_CHECK))(env) != 0;
        if pending {
            std::mem::transmute::<_, Clear>(table_fn(env, EXCEPTION_CLEAR))(env);
        }
        pending
    }
}

/// Calls a no-argument method returning an object: `obj.name()` with JNI signature `sig`.
/// Returns a local ref (or null).
unsafe fn call_object_method(env: JNIEnv, obj: JObject, name: &CStr, sig: &CStr) -> JObject {
    type GetClass = unsafe extern "system" fn(JNIEnv, JObject) -> JObject;
    type GetMethod = unsafe extern "system" fn(JNIEnv, JObject, *const c_char, *const c_char) -> *mut c_void;
    type Call = unsafe extern "system" fn(JNIEnv, JObject, *mut c_void, *const u64) -> JObject;
    unsafe {
        let class = std::mem::transmute::<_, GetClass>(table_fn(env, GET_OBJECT_CLASS))(env, obj);
        if class.is_null() {
            return ptr::null_mut();
        }
        let method =
            std::mem::transmute::<_, GetMethod>(table_fn(env, GET_METHOD_ID))(env, class, name.as_ptr(), sig.as_ptr());
        delete_local_ref(env, class);
        if method.is_null() {
            clear_exception(env);
            return ptr::null_mut();
        }
        let result = std::mem::transmute::<_, Call>(table_fn(env, CALL_OBJECT_METHOD_A))(env, obj, method, ptr::null());
        if clear_exception(env) {
            return ptr::null_mut();
        }
        result
    }
}

unsafe fn get_java_vm(env: JNIEnv) -> Option<JavaVM> {
    type F = unsafe extern "system" fn(JNIEnv, *mut JavaVM) -> JInt;
    let mut vm: JavaVM = ptr::null();
    let r = unsafe { std::mem::transmute::<_, F>(table_fn(env, GET_JAVA_VM))(env, &mut vm) };
    (r == JNI_OK && !vm.is_null()).then_some(vm)
}

pub(crate) unsafe fn get_env(vm: JavaVM) -> Option<JNIEnv> {
    type F = unsafe extern "system" fn(JavaVM, *mut JNIEnv, JInt) -> JInt;
    let mut env: JNIEnv = ptr::null();
    let r = unsafe { std::mem::transmute::<_, F>(table_fn(vm, GET_ENV))(vm, &mut env, JNI_VERSION_1_6) };
    (r == JNI_OK && !env.is_null()).then_some(env)
}

#[link(name = "android")]
unsafe extern "C" {
    fn AAssetManager_fromJava(env: JNIEnv, asset_manager: JObject) -> *mut c_void;
}

/// A JNI global reference to the app's `android.app.Activity`, plus the process `JavaVM`
/// and the Activity's asset manager.
pub(crate) struct Activity {
    vm: JavaVM,
    obj: JObject,
    /// Global ref to the Java `AssetManager`; keeps `assets` alive.
    assets_obj: JObject,
    assets: *mut c_void,
}

// SAFETY: JavaVM pointers and JNI global refs are valid on any thread.
unsafe impl Send for Activity {}

impl Activity {
    /// # Safety
    /// `env` must be the `JNIEnv` of the current thread and `activity` a valid
    /// (local or global) reference to an `android.app.Activity`.
    pub(crate) unsafe fn new(env: JNIEnv, activity: JObject) -> Option<Self> {
        unsafe {
            let vm = get_java_vm(env)?;
            let local = call_object_method(env, activity, c"getAssets", c"()Landroid/content/res/AssetManager;");
            if local.is_null() {
                return None;
            }
            let assets_obj = new_global_ref(env, local);
            delete_local_ref(env, local);
            let obj = new_global_ref(env, activity);
            let assets = if assets_obj.is_null() { ptr::null_mut() } else { AAssetManager_fromJava(env, assets_obj) };
            if obj.is_null() || assets.is_null() {
                for r in [obj, assets_obj] {
                    if !r.is_null() {
                        delete_global_ref(env, r);
                    }
                }
                return None;
            }
            Some(Self { vm, obj, assets_obj, assets })
        }
    }

    pub(crate) fn vm(&self) -> *mut c_void {
        self.vm as *mut c_void
    }

    pub(crate) fn java_vm(&self) -> JavaVM {
        self.vm
    }

    pub(crate) fn obj(&self) -> *mut c_void {
        self.obj
    }

    pub(crate) fn asset_manager(&self) -> *mut c_void {
        self.assets
    }
}

impl Drop for Activity {
    fn drop(&mut self) {
        // SAFETY: vm is the process JavaVM; obj is a global ref we created.
        match unsafe { get_env(self.vm) } {
            Some(env) => unsafe {
                delete_global_ref(env, self.assets_obj);
                delete_global_ref(env, self.obj);
            },
            None => warn!("Activity global refs leaked: dropped on a thread not attached to the JVM"),
        }
    }
}
