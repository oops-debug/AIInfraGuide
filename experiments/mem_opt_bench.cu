// ============================================================
// 练习 2.2：内存访问优化实验（mem_opt_bench.cu）
//
// A. 矩阵转置：Bank Conflict 三版对比（对应 2.2 文档 3.3~3.5）
//      naive   : tile[32][32]，读取列时 32-way conflict
//      padding : tile[32][33]，多一列打破 32 对齐
//      swizzle : tile[32][32]，索引 XOR 变换打散 Bank
//
// B. 向量化加载（对应 4 节）
//      scalar  : y[i] = a*x[i] + y[i]
//      float4  : 一次 128-bit 读写，指令数降到 1/4
//
// C. AoS vs SoA（对应 2.4 节）
//      AoS : struct{x,y,z,w}[N]，只取 x，步长 16B
//      SoA : float x[N]，连续访问
//
// 编译:  cd ~/AIInfraGuide/experiments && make mem_opt_bench
// 运行:  ./mem_opt_bench
// ============================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define CHECK(call) do {                                                    \
    cudaError_t _e = (call);                                                \
    if (_e != cudaSuccess) {                                                \
        fprintf(stderr, "CUDA error %s:%d: %s\n",                          \
                __FILE__, __LINE__, cudaGetErrorString(_e));                 \
        exit(1);                                                            \
    }                                                                       \
} while (0)

#define REPS 20
#define WARM 3

// ---------------- A. 矩阵转置 ----------------
#define TN    4096
#define TILE  32

template <int PAD>
__global__ void transposePadKernel(const float* in, float* out, int n) {
    __shared__ float tile[TILE][TILE + PAD];
    int tx = threadIdx.x, ty = threadIdx.y;
    int x = blockIdx.x * TILE + tx;
    int y = blockIdx.y * TILE + ty;

    tile[ty][tx] = in[y * n + x];
    __syncthreads();

    x = blockIdx.y * TILE + tx;
    y = blockIdx.x * TILE + ty;
    out[y * n + x] = tile[tx][ty];
}

__global__ void transposeSwizzleKernel(const float* in, float* out, int n) {
    __shared__ float tile[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int x = blockIdx.x * TILE + tx;
    int y = blockIdx.y * TILE + ty;

    tile[ty][tx ^ ty] = in[y * n + x];      // 写入时按 row 异或列号
    __syncthreads();

    x = blockIdx.y * TILE + tx;
    y = blockIdx.x * TILE + ty;
    out[y * n + x] = tile[tx][ty ^ tx];     // 读取时同样异或，取回原值
}

// ---------------- B. 向量化 saxpy ----------------
#define VN (1 << 24)     // 16M floats

__global__ void saxpyScalar(const float* x, float* y, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

__global__ void saxpyVec4(const float4* x, float4* y, float a, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 xv = x[i], yv = y[i];
        yv.x = a * xv.x + yv.x;
        yv.y = a * xv.y + yv.y;
        yv.z = a * xv.z + yv.z;
        yv.w = a * xv.w + yv.w;
        y[i] = yv;
    }
}

// ---------------- C. AoS vs SoA ----------------
struct Particle { float x, y, z, w; };
#define CN (1 << 24)     // 16M 个粒子 = 256MB AoS

__global__ void aosKernel(const Particle* p, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = p[i].x;             // 步长 16B，128B line 只用 4B
}

__global__ void soaKernel(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i];               // 步长 4B，完全合并
}

// ---------------- 计时 ----------------
template <typename F>
float timeKernel(F launch) {
    for (int i = 0; i < WARM; i++) launch();
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    CHECK(cudaEventRecord(a));
    for (int r = 0; r < REPS; r++) launch();
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    return ms / REPS;
}

int main() {
    // ================= A. 转置 =================
    size_t tCount = (size_t)TN * TN;
    size_t tBytes = tCount * sizeof(float);
    float* h_in  = (float*)malloc(tBytes);
    float* h_out = (float*)malloc(tBytes);
    for (size_t i = 0; i < tCount; i++) h_in[i] = (float)(i % 997);

    float *d_tin, *d_tout;
    CHECK(cudaMalloc(&d_tin, tBytes));
    CHECK(cudaMalloc(&d_tout, tBytes));
    CHECK(cudaMemcpy(d_tin, h_in, tBytes, cudaMemcpyHostToDevice));

    dim3 tBlock(TILE, TILE);
    dim3 tGrid(TN / TILE, TN / TILE);

    float tNaive = timeKernel([&] { transposePadKernel<0><<<tGrid, tBlock>>>(d_tin, d_tout, TN); });
    CHECK(cudaMemcpy(h_out, d_tout, tBytes, cudaMemcpyDeviceToHost));
    int badNaive = 0;
    for (int y = 0; y < TN; y++)
        for (int x = 0; x < TN; x++)
            if (h_out[x * TN + y] != h_in[y * TN + x]) badNaive++;

    float tPad = timeKernel([&] { transposePadKernel<1><<<tGrid, tBlock>>>(d_tin, d_tout, TN); });
    CHECK(cudaMemcpy(h_out, d_tout, tBytes, cudaMemcpyDeviceToHost));
    int badPad = 0;
    for (int y = 0; y < TN; y++)
        for (int x = 0; x < TN; x++)
            if (h_out[x * TN + y] != h_in[y * TN + x]) badPad++;

    float tSwz = timeKernel([&] { transposeSwizzleKernel<<<tGrid, tBlock>>>(d_tin, d_tout, TN); });
    CHECK(cudaMemcpy(h_out, d_tout, tBytes, cudaMemcpyDeviceToHost));
    int badSwz = 0;
    for (int y = 0; y < TN; y++)
        for (int x = 0; x < TN; x++)
            if (h_out[x * TN + y] != h_in[y * TN + x]) badSwz++;

    // ================= B. 向量化 =================
    size_t vBytes = (size_t)VN * sizeof(float);
    float* h_x = (float*)malloc(vBytes);
    float* h_y = (float*)malloc(vBytes);
    float* h_ref = (float*)malloc(vBytes);
    for (int i = 0; i < VN; i++) { h_x[i] = (float)(i % 17) * 0.25f; h_y[i] = 1.0f; }

    float *d_x, *d_y;
    CHECK(cudaMalloc(&d_x, vBytes));
    CHECK(cudaMalloc(&d_y, vBytes));
    CHECK(cudaMemcpy(d_x, h_x, vBytes, cudaMemcpyHostToDevice));

    float a = 2.0f;
    CHECK(cudaMemcpy(d_y, h_y, vBytes, cudaMemcpyHostToDevice));
    float tScalar = timeKernel([&] {
        saxpyScalar<<<(VN + 255) / 256, 256>>>(d_x, d_y, a, VN);
    });
    CHECK(cudaMemcpy(h_ref, d_y, vBytes, cudaMemcpyDeviceToHost));

    CHECK(cudaMemcpy(d_y, h_y, vBytes, cudaMemcpyHostToDevice));
    int n4 = VN / 4;
    float tVec4 = timeKernel([&] {
        saxpyVec4<<<(n4 + 255) / 256, 256>>>((const float4*)d_x, (float4*)d_y, a, n4);
    });
    CHECK(cudaMemcpy(h_y, d_y, vBytes, cudaMemcpyDeviceToHost));

    double maxDiff = 0.0;
    for (int i = 0; i < VN; i++) {
        double d = fabs((double)h_y[i] - (double)h_ref[i]);
        if (d > maxDiff) maxDiff = d;
    }

    // ================= C. AoS vs SoA =================
    size_t cBytes = (size_t)CN * sizeof(float);
    Particle* h_p = (Particle*)malloc((size_t)CN * sizeof(Particle));
    float* h_sx = (float*)malloc(cBytes);
    float* h_o1 = (float*)malloc(cBytes);
    float* h_o2 = (float*)malloc(cBytes);
    for (int i = 0; i < CN; i++) {
        float v = (float)(i % 997) * 0.5f;
        h_p[i].x = v; h_p[i].y = v + 1; h_p[i].z = v + 2; h_p[i].w = v + 3;
        h_sx[i] = v;
    }

    Particle* d_p;
    float *d_sx, *d_o1, *d_o2;
    CHECK(cudaMalloc(&d_p, (size_t)CN * sizeof(Particle)));
    CHECK(cudaMalloc(&d_sx, cBytes));
    CHECK(cudaMalloc(&d_o1, cBytes));
    CHECK(cudaMalloc(&d_o2, cBytes));
    CHECK(cudaMemcpy(d_p, h_p, (size_t)CN * sizeof(Particle), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_sx, h_sx, cBytes, cudaMemcpyHostToDevice));

    int cGrid = (CN + 255) / 256;
    float tAos = timeKernel([&] { aosKernel<<<cGrid, 256>>>(d_p, d_o1, CN); });
    float tSoa = timeKernel([&] { soaKernel<<<cGrid, 256>>>(d_sx, d_o2, CN); });
    CHECK(cudaMemcpy(h_o1, d_o1, cBytes, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_o2, d_o2, cBytes, cudaMemcpyDeviceToHost));

    int badC = 0;
    for (int i = 0; i < CN; i++) if (h_o1[i] != h_o2[i]) badC++;

    // ================= 输出 =================
    double tBytesIO = 2.0 * tBytes;                 // 读 + 写
    double vBytesIO = 3.0 * vBytes;                 // 读 x、读 y、写 y
    double cAosTouched = (double)CN * 20.0;         // 16B 粒子 + 4B 写出
    double cSoaIO      = (double)CN * 8.0;          // 4B 读 + 4B 写

    printf("=== A. transpose %dx%d, TILE=%d (REPS=%d) ===\n", TN, TN, TILE, REPS);
    printf("%-18s %10s %9s %14s %6s\n", "kernel", "time(ms)", "speedup", "GB/s(IO)", "check");
    printf("%-18s %10.4f %8.2fx %14.1f %6s\n", "naive[32][32]", tNaive, 1.0,
           tBytesIO / (tNaive * 1e6), badNaive ? "FAIL" : "PASS");
    printf("%-18s %10.4f %8.2fx %14.1f %6s\n", "padding[32][33]", tPad, tNaive / tPad,
           tBytesIO / (tPad * 1e6), badPad ? "FAIL" : "PASS");
    printf("%-18s %10.4f %8.2fx %14.1f %6s\n", "swizzle XOR", tSwz, tNaive / tSwz,
           tBytesIO / (tSwz * 1e6), badSwz ? "FAIL" : "PASS");

    printf("\n=== B. saxpy N=%d (%.0f MB/array) ===\n", VN, (double)vBytes / (1024 * 1024));
    printf("%-18s %10s %9s %14s\n", "kernel", "time(ms)", "speedup", "GB/s(IO)");
    printf("%-18s %10.4f %8.2fx %14.1f\n", "scalar", tScalar, 1.0, vBytesIO / (tScalar * 1e6));
    printf("%-18s %10.4f %8.2fx %14.1f\n", "float4", tVec4, tScalar / tVec4, vBytesIO / (tVec4 * 1e6));
    printf("maxDiff(scalar vs float4) = %.6f  %s\n", maxDiff, (maxDiff < 1e-5) ? "PASS" : "FAIL");

    printf("\n=== C. AoS vs SoA N=%d (read .x only) ===\n", CN);
    printf("%-18s %10s %9s %14s %6s\n", "kernel", "time(ms)", "speedup", "GB/s", "check");
    printf("%-18s %10.4f %8.2fx %14.1f %6s\n", "AoS (stride 16B)", tAos, 1.0,
           cAosTouched / (tAos * 1e6), badC ? "FAIL" : "PASS");
    printf("%-18s %10.4f %8.2fx %14.1f %6s\n", "SoA (stride 4B)", tSoa, tAos / tSoa,
           cSoaIO / (tSoa * 1e6), badC ? "FAIL" : "PASS");
    printf("GB/s: AoS 按实际触及的 16B/元素计，SoA 按 8B（读 4 + 写 4）计\n");

    CHECK(cudaFree(d_tin)); CHECK(cudaFree(d_tout));
    CHECK(cudaFree(d_x));   CHECK(cudaFree(d_y));
    CHECK(cudaFree(d_p));   CHECK(cudaFree(d_sx));
    CHECK(cudaFree(d_o1));  CHECK(cudaFree(d_o2));
    free(h_in); free(h_out); free(h_x); free(h_y); free(h_ref);
    free(h_p); free(h_sx); free(h_o1); free(h_o2);
    return 0;
}
