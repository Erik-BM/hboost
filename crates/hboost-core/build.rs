//! With the feature `cuda`, compiles the GPU kernel to PTX.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    const KERNEL: &str = "src/cuda/histogram.cu";
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={KERNEL}");
    for name in ["CUDA_HOME", "CUDA_PATH", "NVCC_PREPEND_FLAGS"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let home = std::env::var_os("CUDA_HOME").or_else(|| std::env::var_os("CUDA_PATH"));
    let nvcc = home.map_or("nvcc".into(), |h| PathBuf::from(h).join("bin").join("nvcc"));
    let ptx = PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("histogram.ptx");
    // Drivers compile the PTX for GPUs that are newer than Turing.
    let status = Command::new(&nvcc)
        .args(["-ptx", "-arch=compute_75", KERNEL, "-o"])
        .arg(ptx)
        .status();
    match status {
        Ok(status) if status.success() => {}
        Ok(status) => panic!("{} failed on {KERNEL}: {status}", nvcc.display()),
        Err(e) => panic!(
            "cannot run {}: {e}. The feature `cuda` needs the CUDA toolkit, on the PATH or in CUDA_HOME.",
            nvcc.display()
        ),
    }
}
