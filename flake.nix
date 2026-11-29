{
  description = "scoria — RDNA4-native LLM inference in Rust with standalone HIP kernels";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
    }:
    let
      inherit (nixpkgs) lib;
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];

      perSystem =
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ (import rust-overlay) ];
          };

          rust = pkgs.rust-bin.stable.latest.default.override {
            extensions = [
              "clippy"
              "rustfmt"
              "rust-src"
            ];
          };

          build = import ./nix/build.nix {
            inherit pkgs lib rust;
            srcRoot = ./.;
          };

          mkApp = program: description: {
            type = "app";
            inherit program;
            meta.description = description;
          };
        in
        {
          packages = {
            default = build.scoria;
            scoria = build.scoria;
            hsaco = build.hsacoBundle;
            gpu-tests = build.gpuTests;
          };

          apps = {
            default = mkApp "${build.scoria}/bin/scoria" "scoria CLI and LLM inference engine";
            scoria = mkApp "${build.scoria}/bin/scoria" "scoria CLI and LLM inference engine";
            check-gpu = mkApp "${build.gpuTests}/bin/scoria-check-gpu" "Run pre-built scoria GPU unit and adversarial tests";
          };

          checks = build.checks;

          devShells.default = pkgs.mkShell (
            build.devShellEnv
            // {
              packages = [
                rust
                pkgs.rocmPackages.llvm.clang
                pkgs.rocmPackages.llvm.lld
                pkgs.rocmPackages.llvm.llvm
              ];

              shellHook = ''
                echo "scoria: $(rustc --version)"
                echo "  prebuilt .hsaco: $SCORIA_PREBUILT_HSACO_DIR"
                echo "  LLVM tools:      $SCORIA_LLVM_BIN"
                echo "  HIP compiler:    $SCORIA_ROCM_CLANG"
              '';
            }
          );

          formatter = pkgs.nixfmt;
        };
    in
    {
      packages = lib.genAttrs systems (s: (perSystem s).packages);
      apps = lib.genAttrs systems (s: (perSystem s).apps);
      checks = lib.genAttrs systems (s: (perSystem s).checks);
      devShells = lib.genAttrs systems (s: (perSystem s).devShells);
      formatter = lib.genAttrs systems (s: (perSystem s).formatter);
    };
}
