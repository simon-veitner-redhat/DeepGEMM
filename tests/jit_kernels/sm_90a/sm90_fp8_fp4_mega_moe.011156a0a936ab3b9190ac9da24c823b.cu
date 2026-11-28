// nvcc --gpu-architecture=sm_90a -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi

#define DG_NO_DEVICE_PRINTF
// __builtin_unreachable tells ptxas the trap never returns, avoiding spills
#define DG_DEVICE_ASSERT(cond) do { if (not (cond)) { asm("trap;"); __builtin_unreachable(); } } while (0)
#include <deep_gemm/impls/sm90_fp8_fp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_fp4_mega_moe_impl<
        3840,
        1536, 1536,
        256, 0,
        16,
        128, 128, 128,
        32,
        128,
        140160,
        2242560,
        6,
        1536,
        128, 128, 256,
        132, 4,
        0x1.4p+3f,
        false,
        0x1p+0f,
        0x0p+0f,
        true,
        false,
        true
    >);
};
