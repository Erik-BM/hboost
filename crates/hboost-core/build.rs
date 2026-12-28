//! With the feature `cuda`, compiles the GPU kernels to PTX.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    const KERNELS: [&str; 3] = ["histogram", "train", "leaves"];
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/cuda/common.h");
    for name in KERNELS {
        println!("cargo:rerun-if-changed=src/cuda/{name}.cu");
    }
    for name in ["CUDA_HOME", "CUDA_PATH", "NVCC_PREPEND_FLAGS"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let home = std::env::var_os("CUDA_HOME").or_else(|| std::env::var_os("CUDA_PATH"));
    let nvcc = home.map_or("nvcc".into(), |h| PathBuf::from(h).join("bin").join("nvcc"));
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    for name in KERNELS {
        let kernel = format!("src/cuda/{name}.cu");
        // Drivers compile the PTX for GPUs that are newer than Turing. Without merging a multiplication and
        // an addition, numbers are rounded as on the CPU.
        let status = Command::new(&nvcc)
            .args(["-ptx", "-arch=compute_75", "--fmad=false", &kernel, "-o"])
            .arg(out.join(format!("{name}.ptx")))
            .status();
        match status {
            Ok(status) if status.success() => {}
            Ok(status) => panic!("{} failed on {kernel}: {status}", nvcc.display()),
            Err(e) => panic!(
                "cannot run {}: {e}. The feature `cuda` needs the CUDA toolkit, on the PATH or in CUDA_HOME.",
                nvcc.display()
            ),
        }
    }
}
