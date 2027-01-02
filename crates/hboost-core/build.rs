//! With the feature `cuda`, compiles the GPU kernels.

use std::path::PathBuf;
use std::process::Command;

/// Machine code for Turing, Ampere, which Ada runs too, and Hopper. Drivers compile the PTX at the end for
/// newer GPUs.
const CODE: [&str; 4] = [
    "arch=compute_75,code=sm_75",
    "arch=compute_80,code=sm_80",
    "arch=compute_90,code=sm_90",
    "arch=compute_75,code=compute_75",
];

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
        // Without merging a multiplication and an addition, numbers are rounded as on the CPU.
        let status = Command::new(&nvcc)
            .args(["-fatbin", "--fmad=false"])
            .args(CODE.iter().flat_map(|code| ["-gencode", code]))
            .args([&kernel, "-o"])
            .arg(out.join(format!("{name}.fatbin")))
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
