#!/usr/bin/env bash
# Assemble the hardware bundle (run on the host Mac; copies the binary out of the Lima VM).
# Output: workspace/hw-bundle/  -> copy to the cluster with:  scp -r workspace/hw-bundle storal@ssh.hca.bsc.es:~/
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ks=$here/..
b=$ks/workspace/hw-bundle
mkdir -p "$b"
limactl shell riscv -- cp /home/sudetoral.linux/build/vla-int-abl/logit-dump "$b/logit-dump"
cp "$ks/workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf" "$b/"
cp "$ks/results/determinism/20261112T182525Z-fz-base-fa0/prompt.txt" "$b/prompt.txt"
cp "$here/run-native.sh" "$here/expected.txt" "$b/"
chmod +x "$b/run-native.sh" "$b/logit-dump"
( cd "$b" && shasum -a 256 logit-dump prompt.txt *.gguf > SHA256SUMS && cat SHA256SUMS )
du -sh "$b"
