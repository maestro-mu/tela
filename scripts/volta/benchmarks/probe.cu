#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

thread_local std::string error;

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(message ? message : "CUDA driver error");
  }
}
void check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS status " + std::to_string(int(status)));
}

struct Plan {
  cublasLtHandle_t handle = nullptr;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t x = nullptr, w = nullptr, y = nullptr;
  cublasLtMatmulPreference_t preference = nullptr;
  cublasLtMatmulHeuristicResult_t algorithm{};
  Plan() = default;
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;
  ~Plan() noexcept {
    if (preference) cublasLtMatmulPreferenceDestroy(preference);
    if (y) cublasLtMatrixLayoutDestroy(y);
    if (w) cublasLtMatrixLayoutDestroy(w);
    if (x) cublasLtMatrixLayoutDestroy(x);
    if (op) cublasLtMatmulDescDestroy(op);
    if (handle) cublasLtDestroy(handle);
  }
};

struct Mapping {
  CUdeviceptr address = 0;
  CUmemGenericAllocationHandle handle = 0;
  std::size_t bytes = 0;
  bool mapped = false;
  Mapping() = default;
  Mapping(const Mapping&) = delete;
  Mapping& operator=(const Mapping&) = delete;
  ~Mapping() noexcept {
    if (mapped) cuMemUnmap(address, bytes);
    if (handle) cuMemRelease(handle);
    if (address) cuMemAddressFree(address, bytes);
  }
};

__global__ void shared_probe(int* __restrict__ output, int bytes) {
  extern __shared__ unsigned char scratch[];
  for (int i = threadIdx.x; i < bytes; i += blockDim.x) scratch[i] = i % 251;
  __syncthreads();
  if (threadIdx.x == 0) *output = scratch[bytes - 1];
}

}  // namespace

extern "C" const char* volta_error() { return error.c_str(); }

extern "C" void* volta_plan(int m, int n, int k, int input_stride) {
  try {
    if (m <= 0 || n <= 0 || k <= 0 || input_stride < k)
      throw std::runtime_error("invalid GEMM dimensions/stride");
    auto p = std::make_unique<Plan>();
    check(cublasLtCreate(&p->handle));
    check(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t transpose = CUBLAS_OP_T;
    check(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &transpose, sizeof(transpose)));
    check(cublasLtMatrixLayoutCreate(&p->x, CUDA_R_16F, m, k, input_stride));
    check(cublasLtMatrixLayoutCreate(&p->w, CUDA_R_16F, n, k, input_stride));
    check(cublasLtMatrixLayoutCreate(&p->y, CUDA_R_32F, m, n, n));
    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    for (auto layout : {p->x, p->w, p->y})
      check(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    check(cublasLtMatmulPreferenceCreate(&p->preference));
    std::size_t workspace_bytes = 32 * 1024 * 1024;
    check(cublasLtMatmulPreferenceSetAttribute(p->preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &workspace_bytes, sizeof(workspace_bytes)));
    int returned = 0;
    check(cublasLtMatmulAlgoGetHeuristic(p->handle, p->op, p->x, p->w, p->y, p->y,
                                        p->preference, 1, &p->algorithm, &returned));
    if (returned != 1 || p->algorithm.state != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("no cuBLASLt algorithm");
    return p.release();
  } catch (const std::exception& exc) { error = exc.what(); return nullptr; }
}

extern "C" void volta_destroy(void* plan) { delete static_cast<Plan*>(plan); }

extern "C" int volta_algorithm(void* plan) {
  auto& p = *static_cast<Plan*>(plan);
  int id = -1;
  std::size_t written = 0;
  const auto status = cublasLtMatmulAlgoConfigGetAttribute(&p.algorithm.algo, CUBLASLT_ALGO_CONFIG_ID,
                                                         &id, sizeof(id), &written);
  if (status != CUBLAS_STATUS_SUCCESS) { error = "algorithm attribute query failed"; return -1; }
  return id;
}

extern "C" int volta_gemm(void* plan, const void* x, const void* w, float* y,
                           void* workspace, cudaStream_t stream) {
  try {
    auto& p = *static_cast<Plan*>(plan);
    const float alpha = 1, beta = 0;
    check(cublasLtMatmul(p.handle, p.op, &alpha, x, p.x, w, p.w, &beta,
                         y, p.y, y, p.y, &p.algorithm.algo, workspace, 32 * 1024 * 1024, stream));
    return 0;
  } catch (const std::exception& exc) { error = exc.what(); return 1; }
}

extern "C" int volta_foundation(int* device_output, int* host_output) {
  try {
    check(cuInit(0));
    CUdevice device;
    check(cuDeviceGet(&device, 0));
    int supported = 0;
    check(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, device));
    if (!supported) throw std::runtime_error("VMM unsupported");
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
    Mapping map;
    check(cuMemGetAllocationGranularity(&map.bytes, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    check(cuMemAddressReserve(&map.address, map.bytes, 0, 0, 0));
    check(cuMemCreate(&map.handle, map.bytes, &prop, 0));
    check(cuMemMap(map.address, map.bytes, 0, map.handle, 0));
    map.mapped = true;
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check(cuMemSetAccess(map.address, map.bytes, &access, 1));
    unsigned int written = 0x1234abcd, read = 0;
    check(cuMemcpyHtoD(map.address, &written, sizeof(written)));
    check(cuMemcpyDtoH(&read, map.address, sizeof(read)));
    if (read != written) throw std::runtime_error("VMM readback mismatch");
    check(cuMemUnmap(map.address, map.bytes));
    map.mapped = false;
    check(cuMemRelease(map.handle));
    map.handle = 0;
    check(cuMemAddressFree(map.address, map.bytes));
    map.address = 0;
    int default_bytes = 0, optin_bytes = 0;
    check(cudaDeviceGetAttribute(&default_bytes, cudaDevAttrMaxSharedMemoryPerBlock, 0));
    check(cudaDeviceGetAttribute(&optin_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    check(cudaFuncSetAttribute(shared_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, optin_bytes));
    shared_probe<<<1, 256, optin_bytes>>>(device_output, optin_bytes);
    check(cudaGetLastError());
    check(cudaMemcpy(&read, device_output, sizeof(read), cudaMemcpyDeviceToHost));
    if (read != static_cast<unsigned>((optin_bytes - 1) % 251)) throw std::runtime_error("SMEM readback mismatch");
    host_output[0] = supported;
    host_output[1] = default_bytes;
    host_output[2] = optin_bytes;
    host_output[3] = int(map.bytes);
    host_output[4] = int(cublasLtGetVersion());
    check(cudaRuntimeGetVersion(&host_output[5]));
    host_output[6] = CUDART_VERSION;
    check(cudaDriverGetVersion(&host_output[7]));
    return 0;
  } catch (const std::exception& exc) { error = exc.what(); return 1; }
}
