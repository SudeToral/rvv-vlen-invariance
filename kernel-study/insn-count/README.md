# Dynamic instruction counts (kcount)

Counts the instructions executed inside chosen functions under QEMU user mode, split into
scalar, vsetvl, vector memory and other vector instructions. Counts are not timing.

## One-time setup (inside the Lima VM)

Ubuntu's qemu-user 8.2.2 is built without TCG plugin support. Build the same version, from
Ubuntu's source package, with plugins (riscv64 user mode only):

```sh
sudo sed -i 's/^Types: deb$/Types: deb deb-src/' /etc/apt/sources.list.d/ubuntu.sources
sudo apt-get update && sudo apt-get install -y libglib2.0-dev flex bison pkg-config dpkg-dev meson
mkdir -p ~/src/qemu-plugins && cd ~/src/qemu-plugins
apt-get source qemu=1:8.2.2+ds-0ubuntu1.18
cd qemu-8.2.2+ds && mkdir build && cd build
../configure --target-list=riscv64-linux-user --enable-plugins --disable-docs --disable-werror \
  --disable-install-blobs --disable-system
ninja qemu-riscv64          # ~1 min
```

Pitfalls: QEMU's configure wants meson 1.2.3 from PyPI offline -> install Ubuntu's meson; the
"+ds" source has no firmware blobs -> `--disable-install-blobs`.

### QEMU 10.1.2 for the datapath plugin (kdp, R2)

kdp.c needs the plugin register API (QEMU >= 9.0) to read vl/vtype; the 8.2 build stays for kcount/csim.

```sh
mkdir -p ~/src/qemu-new && cd ~/src/qemu-new
curl -sSfO https://download.qemu.org/qemu-10.1.2.tar.xz && curl -sSfO https://download.qemu.org/qemu-10.1.2.tar.xz.sig
gpg --keyserver hkps://keyserver.ubuntu.com --recv-keys CEACC9E15534EBABB82D3FA03353C9CEF108B584
gpg --verify qemu-10.1.2.tar.xz.sig qemu-10.1.2.tar.xz
tar xf qemu-10.1.2.tar.xz && cd qemu-10.1.2 && mkdir build && cd build
../configure --target-list=riscv64-linux-user --enable-plugins --disable-docs --disable-werror
ninja -j6                   # ~1 min on 6 cores
```

Then `build.sh` also builds libkdp.so, and `PLUGIN=kdp ./insn-count/run-counts.sh` writes
results/datapath/<UTC>/datapath.csv; table + check vs kcount: `python3 insn-count/dp_table.py DATAPATH.csv COUNTS.csv`.
Pitfall: in QEMU >= 9 the CPU property is `zvfh=true` (no `x-` prefix).

## Use

```sh
./insn-count/build.sh rv64-default      # plugin + driver
./insn-count/run-counts.sh              # matrix -> results/insn-count/<UTC>/counts.csv
```

`driver KERNEL ROWS K TOKENS [SEED]` runs one kernel the way llama.cpp calls it (gemm per 4
tokens + gemv for the rest; vec_dot per row x token). Only kernel symbols are counted: data
preparation, quantization, repack and llama.cpp's caller loop around vec_dot are not.
