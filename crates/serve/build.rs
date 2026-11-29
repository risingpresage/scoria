use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=SCORIA_FRONTEND_DIR");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let src_dir = env::var_os("SCORIA_FRONTEND_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("../../frontend"));

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap()).join("frontend");
    fs::create_dir_all(&out_dir).expect("create OUT_DIR/frontend");

    for file in ["index.html", "style.css", "app.js"] {
        let src = src_dir.join(file);
        println!("cargo:rerun-if-changed={}", src.display());
        let dst = out_dir.join(file);
        fs::copy(&src, &dst).unwrap_or_else(|e| {
            panic!(
                "failed to copy frontend asset {} to {}: {e}",
                src.display(),
                dst.display()
            )
        });
    }
}
