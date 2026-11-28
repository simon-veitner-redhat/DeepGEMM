// nvcc --gpu-architecture=sm_103a -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi

#include <deep_gemm/impls/sm100_bf16_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_bf16_gemm_impl<
        cute::UMMA::Major::MN, cute::UMMA::Major::MN,
        768, 2048, 0,
        256, 128, 64,
        8,
        128, 128, 128,
        6,
        128, 128,
        2, true,
        148,
        128,
        1, true,
        GemmType::KGroupedContiguous, false, cutlass::bfloat16_t,
        epilogue::operators::StochasticRoundToBF16,
        100, 2
    >);
};
