//! Compiles GLSL shaders in `shaders/` to SPIR-V with `glslc` (from shaderc / the Android NDK).
//! The SPIR-V lands in OUT_DIR and is embedded with `include_bytes!`.

use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: &[&str] = &["quad.vert", "quad.frag", "mesh.vert", "mesh.frag"];

fn main() {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    println!("cargo:rerun-if-env-changed=GLSLC");

    for name in SHADERS {
        let src = Path::new("shaders").join(name);
        println!("cargo:rerun-if-changed={}", src.display());
        let dst = out_dir.join(format!("{name}.spv"));
        let status = Command::new(&glslc)
            .args(["--target-env=vulkan1.1", "-O", "-o"])
            .arg(&dst)
            .arg(&src)
            .status()
            .unwrap_or_else(|e| panic!("failed to run `{glslc}` (install shaderc's glslc or set GLSLC): {e}"));
        assert!(status.success(), "glslc failed on {}", src.display());
    }
}
