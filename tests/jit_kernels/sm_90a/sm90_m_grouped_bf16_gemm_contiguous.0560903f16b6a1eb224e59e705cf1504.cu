// nvcc --gpu-architecture=sm_90a -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi

#include <deep_gemm/impls/sm90_bf16_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm90_bf16_gemm_impl<
        cute::UMMA::Major::K, cute::UMMA::Major::K,
        0, 7168, 3072,
        32,
        128, 256, 64,
        128, 128, 128,
        3,
        128, 256,
        2, false,
        132,
        GemmType::MGroupedContiguousWithPsumLayout, false,
        cutlass::bfloat16_t
    >);
};
