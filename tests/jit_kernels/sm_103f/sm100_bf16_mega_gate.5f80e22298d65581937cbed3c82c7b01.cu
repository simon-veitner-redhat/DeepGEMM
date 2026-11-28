// nvcc --gpu-architecture=sm_103f -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi

#include <deep_gemm/impls/sm100_bf16_mega_gate.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_bf16_mega_gate_impl<
        4096, 384,
        896,
        2, 2, 3,
        6,
        false, true, false, false, false, false, true, false
    >);
};
