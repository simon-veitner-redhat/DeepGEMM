// nvcc --gpu-architecture=sm_121f -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi

#include <deep_gemm/impls/sm120_bf16_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm120_bf16_gemm_impl<
        0, 4096, 2048,
        8,
        128, 128, 32,
        64, 128,
        128,
        4,
        128, 256,
        170,
        GemmType::MGroupedContiguous, false,
        cutlass::bfloat16_t,
        epilogue::operators::Identity,
        false,
        1
    >);
};
