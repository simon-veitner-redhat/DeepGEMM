// nvcc --gpu-architecture=sm_103f -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi

#include <deep_gemm/impls/sm100_fp4_fp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp4_fp4_mega_moe_impl<
        1920,
        6144, 2048,
        256, 0,
        8,
        240, 128, 256,
        40,
        256, 128,
        30720,
        245760,
        5,
        3072, 1,
        128, 128, 256,
        148, 4,
        0x1.4p+3f,
        false,
        false,
        false
    >);
};
