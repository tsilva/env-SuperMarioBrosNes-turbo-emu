use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
        || env::var("PROFILE").as_deref() != Ok("release")
    {
        return;
    }

    let layout = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("scripts/x86_64-linux-text-layout.ld");
    println!("cargo:rerun-if-changed={}", layout.display());
    println!("cargo:rustc-link-arg-cdylib=-Wl,-T,{}", layout.display());
}
