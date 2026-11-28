// nvcc --gpu-architecture=sm_121f -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi

#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm120_fp8_fp4_gemm_1d1d_impl<
        0, 1, 7168,
        128, 128,
        1,
        128, 16, 64,
        64, 64,
        0,
        10,
        128, 256,
        170,
        GemmType::Normal, false,
        cutlass::bfloat16_t,
        epilogue::operators::Identity,
        false,
        false,
        false,
        true,
        false,
        128,
        7
    >);
};
