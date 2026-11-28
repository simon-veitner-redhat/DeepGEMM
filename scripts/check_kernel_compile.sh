#!/usr/bin/env bash
# Compile each kernel header include-only for every arch the JIT targets, so arch-specific breaks fail
# without a GPU. No kernel template is instantiated, so this only catches errors outside templates.
# Needs nvcc on PATH or in $CUDA_HOME/bin.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
nvcc=${CUDA_HOME:+$CUDA_HOME/bin/}nvcc
export root tmp nvcc

# Copy of the JIT flags in third-party/deep_jit/include/deep_jit/backend/cuda/options.hpp and csrc/runtime/jit.hpp
compile() {
    local name=${1%.cuh}.sm_$2
    echo "#include <deep_gemm/impls/$1>" > "$tmp/$name.cu"
    if "$nvcc" "$tmp/$name.cu" --cubin -o "$tmp/$name.cubin" --gpu-architecture="sm_$2" \
        -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 \
        -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts \
        --expt-relaxed-constexpr --expt-extended-lambda \
        --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi \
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

# deep_jit uses `<cc>a` below SM100 and `<cc>f` from SM100 on; csrc/runtime/jit.hpp maps SM107 to 100f
cd "$root/deep_gemm/include/deep_gemm/impls"
for header in *.cuh; do
    case $header in
        sm90_*)  archs="90a" ;;
        sm100_*) archs="100f 103f" ;;
        sm120_*) archs="120f 121f" ;;
        smxx_*)  archs="90a 100f 103f 120f 121f" ;;
        *) echo "No target arch for $header" >&2; exit 1 ;;
    esac
    for arch in $archs; do
        echo "$header $arch"
    done
done | xargs -P "$(nproc)" -L1 bash -c 'compile "$@"' _
