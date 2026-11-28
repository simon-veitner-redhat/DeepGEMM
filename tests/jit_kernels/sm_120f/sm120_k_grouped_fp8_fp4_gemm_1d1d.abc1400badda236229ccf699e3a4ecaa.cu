// nvcc --gpu-architecture=sm_120f -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi

#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm120_fp8_fp4_gemm_1d1d_impl<
        768, 2048, 0,
        32, 32,
        8,
        128, 128, 128,
        128, 128,
        128,
        2,
        128, 256,
        170,
        GemmType::KGroupedContiguous, true,
        float,
        epilogue::operators::Identity,
        false,
        false,
        false,
        true,
        true,
        64,
        1
    >);
};
