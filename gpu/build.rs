// Compiles the Objective-C shim (libavcodec decode + CoreVideo/Metal texture cache) and links
// FFmpeg from pkg-config (brew) plus the Apple frameworks it uses.
use std::process::Command;

fn pkg(args: &[&str]) -> Vec<String> {
    let out = Command::new("pkg-config").args(args).output().expect("pkg-config");
    String::from_utf8(out.stdout).unwrap().split_whitespace().map(String::from).collect()
}

fn main() {
    let libs = ["libavformat", "libavcodec", "libavutil"];
    let mut build = cc::Build::new();
    build.file("src/shim.m").file("src/encode.m").file("src/remux.m").flag("-fobjc-arc").flag("-Wall");
    for f in pkg(&[&["--cflags"][..], &libs[..]].concat()) {
        build.flag(&f);
    }
    build.compile("shim");
    for f in pkg(&[&["--libs"][..], &libs[..]].concat()) {
        if let Some(p) = f.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={p}");
        } else if let Some(l) = f.strip_prefix("-l") {
            println!("cargo:rustc-link-lib=dylib={l}");
        }
    }
    for fw in ["CoreVideo", "CoreFoundation", "CoreMedia", "Metal", "Foundation", "IOSurface", "VideoToolbox"] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
    println!("cargo:rerun-if-changed=src/shim.m");
    println!("cargo:rerun-if-changed=src/encode.m");
    println!("cargo:rerun-if-changed=src/remux.m");
}
