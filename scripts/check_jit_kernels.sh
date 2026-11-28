#!/usr/bin/env bash
# Compile every kernel in tests/jit_kernels/ with the nvcc flags recorded on its first line.
# The sources are JIT output copied by scripts/harvest_jit_kernels.py; refresh them, never edit them.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
nvcc=${CUDA_HOME:+$CUDA_HOME/bin/}nvcc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export root nvcc tmp

compile() {
    local name flags
    name=$(basename "$(dirname "$1")").$(basename "$1" .cu)
    flags=$(sed -n '1s|^// nvcc ||p' "$1")
    # shellcheck disable=SC2086
    if "$nvcc" "$1" --cubin -o "$tmp/$name.cubin" $flags \
        --include-path "$root/deep_gemm/include" --include-path "$root/third-party/cutlass/include" \
        > "$tmp/$name.log" 2>&1; then
        echo "PASS $name"
    else
        echo "FAIL $name"
        cat "$tmp/$name.log"
        return 1
    fi
}
export -f compile

find "$root/tests/jit_kernels" -name '*.cu' | sort | xargs -P "$(nproc)" -n1 bash -c 'compile "$@"' _
