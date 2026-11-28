// nvcc --gpu-architecture=sm_100f -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi

#include <deep_gemm/impls/sm100_mega_mhc_inference.cuh>

using namespace deep_gemm::mega_mhc_inference;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_mega_mhc_impl<
        7168, 28, 148,
        true, true, 224, 14
    >);
};
