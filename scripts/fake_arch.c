#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <cuda_runtime_api.h>

cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp* prop, int device) {
    cudaError_t (*real)(struct cudaDeviceProp*, int) = dlsym(RTLD_NEXT, "cudaGetDeviceProperties");
    const cudaError_t error = real(prop, device);
    const char* arch = getenv("FAKE_ARCH");
    if (error == cudaSuccess && arch != NULL) {
        const int number = atoi(arch);
        prop->major = number / 10;
        prop->minor = number % 10;
        prop->multiProcessorCount = prop->major == 12 ? 170 : prop->major == 10 ? 148 : 132;
        prop->sharedMemPerBlockOptin = prop->major == 12 ? 101376 : 232448;
    }
    return error;
}
