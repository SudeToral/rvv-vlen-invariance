# CMake toolchain file: cross-compile llama.cpp for RV64 Linux with clang 19 (Ubuntu 24.04 host),
# for the compiler sensitivity check of R2 (GCC 14 register copies). Uses GCC 14's cross sysroot
# and libstdc++. Requires: clang-19 lld-19 + the packages of riscv64-gcc14.cmake.
# No riscv64 libomp in Ubuntu: configure with -DGGML_OPENMP=OFF.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)

set(CMAKE_C_COMPILER   clang-19)
set(CMAKE_CXX_COMPILER clang++-19)
set(CMAKE_C_COMPILER_TARGET   riscv64-linux-gnu)
set(CMAKE_CXX_COMPILER_TARGET riscv64-linux-gnu)
set(CMAKE_EXE_LINKER_FLAGS_INIT "-fuse-ld=lld")
# upstream inline asm (arch/riscv/quants.c) writes vsetivli without ta/ma, which GNU as accepts and
# clang's integrated assembler rejects: assemble with GNU as (code generation unchanged)
set(CMAKE_C_FLAGS_INIT   "-fno-integrated-as")
set(CMAKE_CXX_FLAGS_INIT "-fno-integrated-as")

set(CMAKE_FIND_ROOT_PATH /usr/riscv64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
