fn main() {
    let dir = std::env::var("CVM_LIB_DIR").expect("use the cvm Makefile");
    println!("cargo:rerun-if-env-changed=CVM_LIB_DIR");
    for name in ["session", "cvm"] {
        println!("cargo:rerun-if-changed={dir}/lib{name}.a");
        println!("cargo:rustc-link-lib=static={name}");
    }
    println!("cargo:rustc-link-search=native={dir}");
}
