// nvcc --gpu-architecture=sm_100f -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi

#include <deep_gemm/impls/sm100_bf16_mega_moe_inference.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_bf16_mega_moe_inference_impl<
        9600,
        4096, 4096,
        256, 0,
        8, 240, 128,
        64,
        40,
        165120,
        6,
        4096,
        1,
        128, 128, 256,
        148, 4,
        cute::numeric_limits<float>::infinity(), false,
        0x1p+0f,
        0x0p+0f,
        true,
        true,
        false
    >);
};
