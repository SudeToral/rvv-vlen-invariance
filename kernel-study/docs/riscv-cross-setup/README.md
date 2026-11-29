# RISC-V cross-build and QEMU environment

Prepared 2026-10-30 for the prompt-processing matrix-path investigation
(Member 3). It builds the full pinned llama.cpp for RV64 and runs it under QEMU
user mode, so actual dispatch can be checked at different VLEN/extension
combinations before hardware arrives. QEMU proves which code runs and whether
results are correct; it does not measure RISC-V performance.

## Host

QEMU user mode (`qemu-riscv64`) is Linux-only. On macOS, use an Ubuntu 24.04 VM.
Tested on an Apple M3 (arm64) with Lima 2.0.3:

```sh
limactl create --name=riscv --vm-type=vz --cpus=6 --memory=6 --disk=50 \
  --mount=/path/to/riscv-study:w --tty=false template:ubuntu-24.04
limactl edit riscv --tty=false \
  --set '.mounts = [{"location":"/path/to/riscv-study","writable":true}]'
limactl start riscv
limactl shell riscv
```

The `edit` removes the template's default read-only home mount. Without it, the
home mount shadows the repository mount and the checkout is read-only in the VM.
On an Ubuntu 24.04 machine, skip this section.

## Packages

```sh
sudo apt-get update
sudo apt-get install build-essential cmake ninja-build git curl python3-venv \
  python3-pip patch gcc-riscv64-linux-gnu g++-riscv64-linux-gnu \
  binutils-riscv64-linux-gnu gcc-14-riscv64-linux-gnu g++-14-riscv64-linux-gnu \
  qemu-user gdb-multiarch
```

Installed versions: riscv64 GCC 13.3.0 and 14.2.0, QEMU 8.2.2, CMake 3.28.3,
Ninja 1.11.1, Python 3.12.3, gdb 15.1. GCC 13 matches the isolated IQ4 study.
The full build uses GCC 14 through [riscv64-gcc14.cmake](../../cross/riscv64-gcc14.cmake).

## QEMU CPU options

QEMU 8.2 still names Zvfh as an experimental property. `zvfh=true` is rejected;
use `x-zvfh=true`:

```sh
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
qemu-riscv64 -cpu rv64,v=true,vlen=256,zfh=true,x-zvfh=true ./program
```

Checked with small static programs: VLEN 128/256/512 report correctly, an F16
vector add runs with Zvfh enabled and raises SIGILL with `x-zvfh=false,x-zvfhmin=false`,
and a vector program raises SIGILL with `v=false`. Binaries built with Zvfh
therefore need a Zvfh-enabled QEMU CPU.

## Source and build

Fetch the pinned source as in the [root quick start](../../../README.md), into
`kernel-study/workspace/llama-upstream`. Its 11 frozen files matched
`source-manifest.json`. Then, inside the VM:

```sh
S=/path/to/riscv-study/kernel-study
mkdir -p ~/build
cmake -S $S/workspace/llama-upstream -B ~/build/rv64-default -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$S/cross/riscv64-gcc14.cmake \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_CURL=OFF -DGGML_CCACHE=OFF
cmake --build ~/build/rv64-default -j6 --target test-backend-ops llama-bench
```

The build directory is on the VM disk, not the shared mount, for speed. It took
about 1.5 minutes with six jobs. Upstream defaults produced
`-march=rv64gcv_zfh_zvfh_zicbop_zihintpause` with `GGML_CPU_REPACK`,
`GGML_LLAMAFILE` and `GGML_OPENMP` all ON. That configuration differs from the
x86 baseline, which disabled repacking.

## First check

```sh
qemu-riscv64 -cpu rv64,v=true,vlen=256,zfh=true,x-zvfh=true \
  ~/build/rv64-default/bin/test-backend-ops -b CPU -o MUL_MAT -p "type_a=q4_0"
```

Result: 48/48 Q4_0 MUL_MAT cases passed. On CPU, test mode compares against a
second CPU backend with `ggml_backend_cpu_set_use_ref` enabled. Whether that
reference uses different kernels, and whether these cases reach repacked
weights at all, is unverified. That is part of the investigation's coverage
question, not a setup result.

## Not yet covered

- Builds without Zvfh or with repack OFF, needed for the dispatch table.
- Confirming executed kernels (gdb breakpoints or temporary instrumentation).
- Python tooling (`baseline.py`, tests) inside the VM.
- Any performance measurement; that waits for native hardware.
