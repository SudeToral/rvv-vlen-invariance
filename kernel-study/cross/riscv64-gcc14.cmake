# CMake toolchain file: cross-compile llama.cpp for RV64 Linux on an Ubuntu 24.04 host.
# Requires: gcc-14-riscv64-linux-gnu g++-14-riscv64-linux-gnu (apt).
# GCC 14 is used because GCC 13 lacks some RVV intrinsics used upstream (e.g. vcreate).
# Run the results with qemu-riscv64 and QEMU_LD_PREFIX=/usr/riscv64-linux-gnu.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)

set(CMAKE_C_COMPILER   riscv64-linux-gnu-gcc-14)
set(CMAKE_CXX_COMPILER riscv64-linux-gnu-g++-14)

set(CMAKE_FIND_ROOT_PATH /usr/riscv64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
