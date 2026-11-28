#!/usr/bin/env bash
# Regenerate tests/jit_kernels/ on any CUDA GPU: run the tests with DG_JIT_DRY_RUN=1 once per arch
# while scripts/fake_arch.c fakes the device and a stub replaces nvcc, then harvest what the
# generators emitted. Test failures are expected; only the emitted sources matter.
set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
nvcc=${CUDA_HOME:+$CUDA_HOME/bin/}nvcc

gcc -shared -fPIC -I"${CUDA_HOME:?}/include" "$root/scripts/fake_arch.c" -o "$work/fake_arch.so" -ldl || exit 1
cat > "$work/nvcc" <<STUB
#!/usr/bin/env bash
[ "\$1" = --version ] && exec "$nvcc" --version
while [ \$# -gt 1 ]; do
    [ "\$1" = --output-file ] && { echo stub > "\$2"; exit 0; }
    shift
done
STUB
chmod +x "$work/nvcc"

cd "$root/tests"
for arch in 90 100 103 120 121; do
    for test in test_*.py; do
        DG_JIT_DRY_RUN=1 DG_JIT_CACHE_DIR="$work/$arch" DG_JIT_NVCC_COMPILER="$work/nvcc" \
            FAKE_ARCH=$arch LD_PRELOAD="$work/fake_arch.so" timeout 600 python "$test" > /dev/null 2>&1
    done
    python "$root/scripts/harvest_jit_kernels.py" "$work/$arch" "${1:-2}"
done
