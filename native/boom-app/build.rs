// Hybrid-GPU laptops: NVIDIA Optimus and AMD PowerXpress run an executable on the discrete GPU when it exports these
// two symbols (defined in main.rs). The linker only keeps them in the export table when told to.
fn main() {
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:NvOptimusEnablement");
        println!("cargo:rustc-link-arg-bins=/EXPORT:AmdPowerXpressRequestHighPerformance");
    }
}
