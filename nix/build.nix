{
  pkgs,
  lib,
  srcRoot,
  rust,
}:
let
  rocmLlvm = pkgs.rocmPackages.llvm;
  clangHip = "${rocmLlvm.clang}/bin/clang++";
  rocmClr = pkgs.rocmPackages.clr;
  rocmDeviceLibs = "${pkgs.rocmPackages.rocm-device-libs}/amdgcn/bitcode";
  rocmToolPath = lib.makeBinPath [
    rocmLlvm.lld
    rocmLlvm.llvm
  ];

  allocGuardFlags = lib.optionals pkgs.stdenv.hostPlatform.isx86_64 [
    "-C"
    "link-arg=-Wl,--export-dynamic-symbol=malloc"
    "-C"
    "link-arg=-Wl,--export-dynamic-symbol=calloc"
    "-C"
    "link-arg=-Wl,--export-dynamic-symbol=realloc"
  ];

  # Narrow per-component source trees so edits to one crate or docs never
  # invalidate unrelated derivations.
  hipSrc = lib.fileset.toSource {
    root = srcRoot;
    fileset = srcRoot + "/crates/kernels/hip";
  };

  crateSrc =
    paths:
    lib.fileset.toSource {
      root = srcRoot;
      fileset = lib.fileset.unions (map (p: srcRoot + "/${p}") paths);
    };

  hipRtSrc = crateSrc [ "crates/hip-rt/src" ];
  ggufSrc = crateSrc [ "crates/gguf/src" ];
  ggufTestsSrc = crateSrc [
    "crates/gguf/src"
    "crates/gguf/tests"
  ];
  kernelsSrc = crateSrc [ "crates/kernels/src" ];
  engineSrc = crateSrc [ "crates/engine/src" ];
  engineTestsSrc = crateSrc [
    "crates/engine/src"
    "crates/engine/tests"
  ];
  serveSrc = crateSrc [ "crates/serve/src" ];
  frontendSrc = crateSrc [ "frontend" ];
  cliSrc = crateSrc [ "crates/cli/src" ];
  allRsSrc = lib.fileset.toSource {
    root = srcRoot;
    fileset = lib.fileset.fileFilter (file: file.hasExt "rs") (srcRoot + "/crates");
  };
  repoMetaSrc = lib.cleanSourceWith {
    src = srcRoot;
    filter =
      path: _type:
      let
        b = baseNameOf path;
      in
      b != "target" && b != ".git" && !(lib.hasPrefix "result" b);
  };

  # Standalone device kernel (.hsaco) builder. Never uses `hipcc --genco`.
  buildHsaco =
    {
      hipFile,
      arch,
    }:
    let
      stem = lib.removeSuffix ".hip" hipFile;
      outName = "${stem}_${arch}.hsaco";
    in
    pkgs.stdenvNoCC.mkDerivation {
      name = outName;
      src = hipSrc;
      dontUnpack = true;
      buildPhase = ''
        PATH="${rocmToolPath}:$PATH" \
        "${clangHip}" \
          -x hip \
          --offload-device-only \
          --no-gpu-bundle-output \
          --offload-arch=${arch} \
          -O3 \
          --rocm-path="${rocmClr}" \
          --rocm-device-lib-path="${rocmDeviceLibs}" \
          "$src/crates/kernels/hip/${hipFile}" \
          -o "$out"
      '';
      dontInstall = true;
    };

  hsacoSpecs = [
    {
      name = "gate_kernels_gfx1201.hsaco";
      hipFile = "gate_kernels.hip";
      arch = "gfx1201";
    }
    {
      name = "gate_kernels_gfx942.hsaco";
      hipFile = "gate_kernels.hip";
      arch = "gfx942";
    }
    {
      name = "infer_kernels_gfx1201.hsaco";
      hipFile = "infer_kernels.hip";
      arch = "gfx1201";
    }
    {
      name = "infer_kernels_gfx942.hsaco";
      hipFile = "infer_kernels.hip";
      arch = "gfx942";
    }
  ];

  hsacoFiles = map (s: {
    inherit (s) name;
    path = buildHsaco { inherit (s) hipFile arch; };
  }) hsacoSpecs;

  hsacoBundle = pkgs.linkFarm "scoria-hsaco" hsacoFiles;

  frontendBundle = pkgs.stdenvNoCC.mkDerivation {
    name = "scoria-frontend";
    src = frontendSrc;
    installPhase = ''
      mkdir -p "$out/frontend"
      cp frontend/index.html frontend/style.css frontend/app.js "$out/frontend/"
    '';
  };

  mkRust =
    {
      pname,
      crateName,
      crateType,
      src,
      entry,
      deps ? [ ],
      extraEnv ? { },
      exportAllocGuard ? false,
      testBinName ? pname,
    }:
    let
      depFlags = lib.concatMapStringsSep " " (
        d: "-L dependency=${d.drv} --extern ${d.name}=${d.drv}/lib${d.name}.rlib"
      ) deps;
      linkFlags = lib.escapeShellArgs (
        [
          "-C"
          "linker=${pkgs.stdenv.cc}/bin/cc"
        ]
        ++ lib.optionals exportAllocGuard allocGuardFlags
      );
      typeArgs =
        if crateType == "rlib" then
          "--crate-type rlib -o \"$out/lib${crateName}.rlib\""
        else if crateType == "bin" then
          "--crate-type bin -o \"$out/bin/${crateName}\""
        else if crateType == "test" then
          "--test -o \"$out/bin/${testBinName}\""
        else
          throw "unsupported crateType: ${crateType}";
      outPrep = if crateType == "rlib" then "mkdir -p \"$out\"" else "mkdir -p \"$out/bin\"";
    in
    pkgs.stdenv.mkDerivation (
      {
        inherit pname src;
        version = "0.1.0";
        dontConfigure = true;
        nativeBuildInputs = [ rust ];
        buildPhase = ''
          runHook preBuild
          ${outPrep}
          rustc \
            --edition 2024 \
            --crate-name ${crateName} \
            -C opt-level=3 \
            -C codegen-units=16 \
            -C metadata=${pname} \
            ${linkFlags} \
            ${depFlags} \
            ${typeArgs} \
            "${entry}"
          runHook postBuild
        '';
        dontInstall = true;
      }
      // extraEnv
    );

  # 5 workspace crate derivations (zero external crates).
  crateHipRt = mkRust {
    pname = "scoria-hip-rt";
    crateName = "scoria_hip_rt";
    crateType = "rlib";
    src = hipRtSrc;
    entry = "crates/hip-rt/src/lib.rs";
  };

  crateGguf = mkRust {
    pname = "scoria-gguf";
    crateName = "scoria_gguf";
    crateType = "rlib";
    src = ggufSrc;
    entry = "crates/gguf/src/lib.rs";
  };

  crateKernels = mkRust {
    pname = "scoria-kernels";
    crateName = "scoria_kernels";
    crateType = "rlib";
    src = kernelsSrc;
    entry = "crates/kernels/src/lib.rs";
    extraEnv = {
      OUT_DIR = hsacoBundle;
    };
  };

  engineDeps = [
    {
      name = "scoria_hip_rt";
      drv = crateHipRt;
    }
    {
      name = "scoria_gguf";
      drv = crateGguf;
    }
    {
      name = "scoria_kernels";
      drv = crateKernels;
    }
  ];

  crateEngine = mkRust {
    pname = "scoria-engine";
    crateName = "scoria_engine";
    crateType = "rlib";
    src = engineSrc;
    entry = "crates/engine/src/lib.rs";
    deps = engineDeps;
  };

  serveDeps = [
    {
      name = "scoria_engine";
      drv = crateEngine;
    }
    {
      name = "scoria_gguf";
      drv = crateGguf;
    }
  ]
  ++ engineDeps;

  crateServe = mkRust {
    pname = "scoria-serve";
    crateName = "scoria_serve";
    crateType = "rlib";
    src = serveSrc;
    entry = "crates/serve/src/lib.rs";
    deps = serveDeps;
    extraEnv = {
      OUT_DIR = frontendBundle;
    };
  };

  cliDeps = [
    {
      name = "scoria_serve";
      drv = crateServe;
    }
    {
      name = "scoria_engine";
      drv = crateEngine;
    }
  ]
  ++ engineDeps;

  scoria =
    (mkRust {
      pname = "scoria";
      crateName = "scoria";
      crateType = "bin";
      src = cliSrc;
      entry = "crates/cli/src/main.rs";
      deps = cliDeps;
      exportAllocGuard = true;
    }).overrideAttrs
      (old: {
        nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [ pkgs.makeWrapper ];
        postFixup = (old.postFixup or "") + ''
          wrapProgram "$out/bin/scoria" --set ROCM_PATH "${rocmClr}"
        '';
      });

  # Unit & adversarial test executables (compiled individually, cached in /nix/store).
  kernelsUnitBin = mkRust {
    pname = "scoria-kernels-unit";
    crateName = "scoria_kernels";
    crateType = "test";
    testBinName = "kernels-unit";
    src = kernelsSrc;
    entry = "crates/kernels/src/lib.rs";
    extraEnv = {
      OUT_DIR = hsacoBundle;
    };
  };

  ggufUnitBin = mkRust {
    pname = "scoria-gguf-unit";
    crateName = "scoria_gguf";
    crateType = "test";
    testBinName = "gguf-unit";
    src = ggufSrc;
    entry = "crates/gguf/src/lib.rs";
  };

  ggufAdversarialBin = mkRust {
    pname = "scoria-gguf-adversarial";
    crateName = "adversarial";
    crateType = "test";
    testBinName = "gguf-adversarial";
    src = ggufTestsSrc;
    entry = "crates/gguf/tests/adversarial.rs";
    deps = [
      {
        name = "scoria_gguf";
        drv = crateGguf;
      }
    ];
  };

  hipRtUnitBin = mkRust {
    pname = "scoria-hip-rt-unit";
    crateName = "scoria_hip_rt";
    crateType = "test";
    testBinName = "hip-rt-unit";
    src = hipRtSrc;
    entry = "crates/hip-rt/src/lib.rs";
    exportAllocGuard = true;
  };

  engineUnitBin = mkRust {
    pname = "scoria-engine-unit";
    crateName = "scoria_engine";
    crateType = "test";
    testBinName = "engine-unit";
    src = engineSrc;
    entry = "crates/engine/src/lib.rs";
    deps = engineDeps;
    exportAllocGuard = true;
  };

  serveUnitBin = mkRust {
    pname = "scoria-serve-unit";
    crateName = "scoria_serve";
    crateType = "test";
    testBinName = "serve-unit";
    src = serveSrc;
    entry = "crates/serve/src/lib.rs";
    deps = serveDeps;
    extraEnv = {
      OUT_DIR = frontendBundle;
    };
  };

  cliUnitBin = mkRust {
    pname = "scoria-cli-unit";
    crateName = "scoria";
    crateType = "test";
    testBinName = "cli-unit";
    src = cliSrc;
    entry = "crates/cli/src/main.rs";
    deps = cliDeps;
    exportAllocGuard = true;
  };

  engineIntegrationNames = [
    "inkling2_attn_gpu"
    "inkling2_gpu_gemv"
    "inkling2_gpu_iq3xxs"
    "inkling2_gpu_iq4nl"
    "inkling2_gpu_nvfp4"
    "inkling2_gpu_projections"
    "inkling2_kv_ring"
    "strata_tiered"
    "kernel_adversarial"
  ];

  mkEngineIntegration =
    testName:
    mkRust {
      pname = "scoria-test-${testName}";
      crateName = testName;
      crateType = "test";
      testBinName = testName;
      src = engineTestsSrc;
      entry = "crates/engine/tests/${testName}.rs";
      deps = cliDeps;
      exportAllocGuard = true;
    };

  engineIntegrationBins = lib.genAttrs engineIntegrationNames mkEngineIntegration;

  runSandboxedCheck =
    {
      name,
      bin,
      args ? "",
      extraEnv ? { },
    }:
    pkgs.stdenvNoCC.mkDerivation (
      {
        inherit name;
        dontUnpack = true;
        buildPhase = ''
          "${bin}" ${args}
          touch "$out"
        '';
        dontInstall = true;
      }
      // extraEnv
    );

  mkClippyCheck =
    {
      name,
      crateName,
      crateType,
      src,
      entry,
      deps ? [ ],
      extraEnv ? { },
    }:
    let
      depFlags = lib.concatMapStringsSep " " (
        d: "-L dependency=${d.drv} --extern ${d.name}=${d.drv}/lib${d.name}.rlib"
      ) deps;
      typeArg =
        if crateType == "test" then
          "--test"
        else if crateType == "bin" then
          "--crate-type bin"
        else
          "--crate-type rlib";
    in
    pkgs.stdenv.mkDerivation (
      {
        name = "clippy-${name}";
        inherit src;
        dontConfigure = true;
        nativeBuildInputs = [ rust ];
        buildPhase = ''
          clippy-driver \
            --edition 2024 \
            --crate-name ${crateName} \
            ${typeArg} \
            --emit=metadata \
            -o clippy.rmeta \
            ${depFlags} \
            "${entry}" \
            -D warnings
          touch "$out"
        '';
        dontInstall = true;
      }
      // extraEnv
    );

  clippyTargets = [
    {
      name = "hip-rt";
      crateName = "scoria_hip_rt";
      crateType = "rlib";
      src = hipRtSrc;
      entry = "crates/hip-rt/src/lib.rs";
    }
    {
      name = "hip-rt-test";
      crateName = "scoria_hip_rt";
      crateType = "test";
      src = hipRtSrc;
      entry = "crates/hip-rt/src/lib.rs";
    }
    {
      name = "gguf";
      crateName = "scoria_gguf";
      crateType = "rlib";
      src = ggufSrc;
      entry = "crates/gguf/src/lib.rs";
    }
    {
      name = "gguf-test";
      crateName = "scoria_gguf";
      crateType = "test";
      src = ggufSrc;
      entry = "crates/gguf/src/lib.rs";
    }
    {
      name = "gguf-adversarial";
      crateName = "adversarial";
      crateType = "test";
      src = ggufTestsSrc;
      entry = "crates/gguf/tests/adversarial.rs";
      deps = [
        {
          name = "scoria_gguf";
          drv = crateGguf;
        }
      ];
    }
    {
      name = "kernels";
      crateName = "scoria_kernels";
      crateType = "rlib";
      src = kernelsSrc;
      entry = "crates/kernels/src/lib.rs";
      extraEnv = {
        OUT_DIR = hsacoBundle;
      };
    }
    {
      name = "kernels-test";
      crateName = "scoria_kernels";
      crateType = "test";
      src = kernelsSrc;
      entry = "crates/kernels/src/lib.rs";
      extraEnv = {
        OUT_DIR = hsacoBundle;
      };
    }
    {
      name = "engine";
      crateName = "scoria_engine";
      crateType = "rlib";
      src = engineSrc;
      entry = "crates/engine/src/lib.rs";
      deps = engineDeps;
    }
    {
      name = "engine-test";
      crateName = "scoria_engine";
      crateType = "test";
      src = engineSrc;
      entry = "crates/engine/src/lib.rs";
      deps = engineDeps;
    }
    {
      name = "serve";
      crateName = "scoria_serve";
      crateType = "rlib";
      src = serveSrc;
      entry = "crates/serve/src/lib.rs";
      deps = serveDeps;
      extraEnv = {
        OUT_DIR = frontendBundle;
      };
    }
    {
      name = "serve-test";
      crateName = "scoria_serve";
      crateType = "test";
      src = serveSrc;
      entry = "crates/serve/src/lib.rs";
      deps = serveDeps;
      extraEnv = {
        OUT_DIR = frontendBundle;
      };
    }
    {
      name = "cli";
      crateName = "scoria";
      crateType = "bin";
      src = cliSrc;
      entry = "crates/cli/src/main.rs";
      deps = cliDeps;
    }
    {
      name = "cli-test";
      crateName = "scoria";
      crateType = "test";
      src = cliSrc;
      entry = "crates/cli/src/main.rs";
      deps = cliDeps;
    }
  ]
  ++ map (testName: {
    name = "engine-test-${testName}";
    crateName = testName;
    crateType = "test";
    src = engineTestsSrc;
    entry = "crates/engine/tests/${testName}.rs";
    deps = cliDeps;
  }) engineIntegrationNames;

  clippyAll = pkgs.linkFarm "scoria-clippy-all" (
    map (t: {
      name = t.name;
      path = mkClippyCheck t;
    }) clippyTargets
  );

  checkRunner = pkgs.writeShellScriptBin "scoria-check-gpu" ''
    set -euo pipefail
    heavy=0
    for arg in "$@"; do
      case "$arg" in
        --heavy) heavy=1 ;;
        -h|--help)
          echo "Usage: scoria-check-gpu [--heavy]"
          echo "  --heavy  Also run inkling2_kv_ring (allocates ~12.8 GiB VRAM)"
          exit 0
          ;;
        *)
          echo "Unknown argument: $arg" >&2
          exit 2
          ;;
      esac
    done

    export ROCM_PATH="${rocmClr}"
    self_dir="$(cd "$(dirname "$0")" && pwd)"
    for bin in \
      hip-rt-unit \
      cli-unit \
      engine-unit \
      inkling2_attn_gpu \
      inkling2_gpu_gemv \
      inkling2_gpu_iq3xxs \
      inkling2_gpu_iq4nl \
      inkling2_gpu_nvfp4 \
      inkling2_gpu_projections \
      strata_tiered \
      kernel_adversarial; do
      echo "=== running $bin ==="
      "$self_dir/$bin"
    done

    if [ "$heavy" -eq 1 ]; then
      echo "=== running inkling2_kv_ring ==="
      "$self_dir/inkling2_kv_ring"
    else
      echo "=== skipped inkling2_kv_ring (pass --heavy when >=13 GiB VRAM is free) ==="
    fi
  '';

  gpuTests = pkgs.symlinkJoin {
    name = "scoria-gpu-tests";
    paths = [
      hipRtUnitBin
      cliUnitBin
      engineUnitBin
      checkRunner
    ]
    ++ lib.attrValues engineIntegrationBins;
  };
in
{
  inherit
    scoria
    hsacoBundle
    gpuTests
    ;

  crates = {
    hip-rt = crateHipRt;
    gguf = crateGguf;
    kernels = crateKernels;
    engine = crateEngine;
    serve = crateServe;
    cli = scoria;
  };

  checks = {
    kernels-isa-vgpr = runSandboxedCheck {
      name = "check-kernels-isa-vgpr";
      bin = "${kernelsUnitBin}/bin/kernels-unit";
      extraEnv = {
        SCORIA_LLVM_BIN = "${rocmLlvm.llvm}/bin";
      };
    };

    gguf-unit = runSandboxedCheck {
      name = "check-gguf-unit";
      bin = "${ggufUnitBin}/bin/gguf-unit";
    };

    gguf-adversarial = runSandboxedCheck {
      name = "check-gguf-adversarial";
      bin = "${ggufAdversarialBin}/bin/gguf-adversarial";
    };

    engine-cpu = runSandboxedCheck {
      name = "check-engine-cpu";
      bin = "${engineUnitBin}/bin/engine-unit";
      args = "--skip qwen2::tests::gpu --skip qwen2::tests::probe_wmma";
    };

    serve-unit = runSandboxedCheck {
      name = "check-serve-unit";
      bin = "${serveUnitBin}/bin/serve-unit";
    };

    cli-unit = runSandboxedCheck {
      name = "check-cli-unit";
      bin = "${cliUnitBin}/bin/cli-unit";
    };

    fmt = pkgs.stdenvNoCC.mkDerivation {
      name = "check-rustfmt";
      src = allRsSrc;
      nativeBuildInputs = [ rust ];
      buildPhase = ''
        rustfmt --edition 2024 --check $(find crates -name '*.rs' | sort)
        touch "$out"
      '';
      dontInstall = true;
    };

    lint-arch = pkgs.stdenvNoCC.mkDerivation {
      name = "check-lint-arch";
      src = repoMetaSrc;
      nativeBuildInputs = [ pkgs.python3 ];
      buildPhase = ''
        bash ./scripts/lint-arch.sh
        touch "$out"
      '';
      dontInstall = true;
    };

    clippy = clippyAll;
  };

  devShellEnv = {
    SCORIA_PREBUILT_HSACO_DIR = "${hsacoBundle}";
    SCORIA_FRONTEND_DIR = "${frontendBundle}/frontend";
    SCORIA_LLVM_BIN = "${rocmLlvm.llvm}/bin";
    SCORIA_ROCM_CLANG = clangHip;
    SCORIA_ROCM_PATH = "${rocmClr}";
    SCORIA_ROCM_DEVICE_LIB = rocmDeviceLibs;
  };
}
