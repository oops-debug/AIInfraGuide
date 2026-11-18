// ============================================================
// 练习 2.2：内存访问优化实验（mem_opt_bench.cu）
//
// A. 矩阵转置：Bank Conflict 四版对比（对应 2.2 文档 3.3~3.5 / 5.1）
//      naive      : tile[32][32]，读取列时 32-way conflict
//      padding    : tile[32][33]，多一列打破 32 对齐
//      swizzle    : tile[32][32]，索引 XOR 变换打散 Bank
//      blockrows  : TILE=32 / BLOCK_ROWS=8，每线程处理 4 行（教程 5.1 高性能变体）
//
// B. 向量化加载（对应 4 节）
//      scalar : y[i] = a*x[i] + y[i]
//      float4 : 一次 128-bit 读写，指令数降到 1/4
//      校验：scalar 和 float4 在相同初始状态下对比单次结果
//
// C. AoS vs SoA（对应 2.4 节）
//      AoS : struct{x,y,z,w}[N]，只取 x，步长 16B
//      SoA : float x[N]，连续访问
//      带宽口径统一为"实际读写字节"
//
// D. stride 访问实验（对应 2.2 节表格）
//      stride = 1/2/4/8/32：对应事务放大倍数的直接实测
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
#define TN         4096
#define TILE       32
#define BLOCK_ROWS 8    // 教程 5.1 变体：每个 block 只有 8 行线程，每线程处理 4 行

// 版本 1 & 2：PAD=0 → naive，PAD=1 → padding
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

// 版本 3：swizzle XOR 索引，不浪费共享内存
__global__ void transposeSwizzleKernel(const float* in, float* out, int n) {
    __shared__ float tile[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int x = blockIdx.x * TILE + tx;
    int y = blockIdx.y * TILE + ty;

    tile[ty][tx ^ ty] = in[y * n + x];
    __syncthreads();

    x = blockIdx.y * TILE + tx;
    y = blockIdx.x * TILE + ty;
    out[y * n + x] = tile[tx][ty ^ tx];
}

// 版本 4：BLOCK_ROWS=8，每线程处理 TILE/BLOCK_ROWS=4 行（教程 5.1 高性能变体）
// block 为 (TILE, BLOCK_ROWS)=32×8，每线程循环 4 次搬数据，共享内存带宽压力更均匀
__global__ void transposeBlockRowsKernel(const float* in, float* out, int n) {
    __shared__ float tile[TILE][TILE + 1];  // +1 padding 消除 bank conflict

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * n + x];
    }
    __syncthreads();

    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;

    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        out[(y + j) * n + x] = tile[threadIdx.x][threadIdx.y + j];
    }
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
#define CN (1 << 24)     // 16M 粒子，AoS = 256MB

__global__ void aosKernel(const Particle* p, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = p[i].x;   // 步长 16B，128B cache line 只用 4B
}

__global__ void soaKernel(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i];     // 步长 4B，完全合并
}

// ---------------- D. stride 访问 ----------------
#define SN (1 << 24)     // 16M floats

// 连续线程各自以 stride 步长访问，模拟教程 2.2 节的事务放大场景
__global__ void strideKernel(const float* in, float* out, int n, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int src = i * stride;
    if (src < n) out[i] = in[src];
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
    dim3 brBlock(TILE, BLOCK_ROWS);   // blockrows 变体用 32×8 block

    auto checkTranspose = [&]() -> int {
        CHECK(cudaMemcpy(h_out, d_tout, tBytes, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int y = 0; y < TN; y++)
            for (int x = 0; x < TN; x++)
                if (h_out[x * TN + y] != h_in[y * TN + x]) bad++;
        return bad;
    };

    float tNaive = timeKernel([&] { transposePadKernel<0><<<tGrid, tBlock>>>(d_tin, d_tout, TN); });
    int badNaive = checkTranspose();

    float tPad = timeKernel([&] { transposePadKernel<1><<<tGrid, tBlock>>>(d_tin, d_tout, TN); });
    int badPad = checkTranspose();

    float tSwz = timeKernel([&] { transposeSwizzleKernel<<<tGrid, tBlock>>>(d_tin, d_tout, TN); });
    int badSwz = checkTranspose();

    float tBR = timeKernel([&] { transposeBlockRowsKernel<<<tGrid, brBlock>>>(d_tin, d_tout, TN); });
    int badBR = checkTranspose();

    // ================= B. 向量化 =================
    size_t vBytes = (size_t)VN * sizeof(float);
    float* h_x   = (float*)malloc(vBytes);
    float* h_y0  = (float*)malloc(vBytes);   // 初始值，每次重置用
    float* h_ref = (float*)malloc(vBytes);   // scalar 单次结果
    float* h_v4  = (float*)malloc(vBytes);   // float4 单次结果

    for (int i = 0; i < VN; i++) { h_x[i] = (float)(i % 17) * 0.25f; h_y0[i] = 1.0f; }

    float *d_x, *d_y;
    CHECK(cudaMalloc(&d_x, vBytes));
    CHECK(cudaMalloc(&d_y, vBytes));
    CHECK(cudaMemcpy(d_x, h_x, vBytes, cudaMemcpyHostToDevice));

    float saxA = 2.0f;
    int   n4   = VN / 4;

    // --- scalar 计时：每次 reset d_y，计时多次取平均（累计效应不影响时间测量）
    CHECK(cudaMemcpy(d_y, h_y0, vBytes, cudaMemcpyHostToDevice));
    float tScalar = timeKernel([&] {
        saxpyScalar<<<(VN + 255) / 256, 256>>>(d_x, d_y, saxA, VN);
    });

    // --- 单次 scalar 结果用于校验（在干净初始状态下跑一次）
    CHECK(cudaMemcpy(d_y, h_y0, vBytes, cudaMemcpyHostToDevice));
    saxpyScalar<<<(VN + 255) / 256, 256>>>(d_x, d_y, saxA, VN);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_ref, d_y, vBytes, cudaMemcpyDeviceToHost));

    // --- float4 计时：同样 reset d_y
    CHECK(cudaMemcpy(d_y, h_y0, vBytes, cudaMemcpyHostToDevice));
    float tVec4 = timeKernel([&] {
        saxpyVec4<<<(n4 + 255) / 256, 256>>>((const float4*)d_x, (float4*)d_y, saxA, n4);
    });

    // --- 单次 float4 结果用于校验
    CHECK(cudaMemcpy(d_y, h_y0, vBytes, cudaMemcpyHostToDevice));
    saxpyVec4<<<(n4 + 255) / 256, 256>>>((const float4*)d_x, (float4*)d_y, saxA, n4);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_v4, d_y, vBytes, cudaMemcpyDeviceToHost));

    double maxDiff = 0.0;
    for (int i = 0; i < VN; i++) {
        double d = fabs((double)h_v4[i] - (double)h_ref[i]);
        if (d > maxDiff) maxDiff = d;
    }

    // ================= C. AoS vs SoA =================
    size_t cBytes = (size_t)CN * sizeof(float);
    Particle* h_p  = (Particle*)malloc((size_t)CN * sizeof(Particle));
    float*    h_sx = (float*)malloc(cBytes);
    float*    h_o1 = (float*)malloc(cBytes);
    float*    h_o2 = (float*)malloc(cBytes);
    for (int i = 0; i < CN; i++) {
        float v = (float)(i % 997) * 0.5f;
        h_p[i].x = v; h_p[i].y = v + 1; h_p[i].z = v + 2; h_p[i].w = v + 3;
        h_sx[i] = v;
    }

    Particle* d_p;
    float *d_sx, *d_o1, *d_o2;
    CHECK(cudaMalloc(&d_p,  (size_t)CN * sizeof(Particle)));
    CHECK(cudaMalloc(&d_sx, cBytes));
    CHECK(cudaMalloc(&d_o1, cBytes));
    CHECK(cudaMalloc(&d_o2, cBytes));
    CHECK(cudaMemcpy(d_p,  h_p,  (size_t)CN * sizeof(Particle), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_sx, h_sx, cBytes, cudaMemcpyHostToDevice));

    int cGrid = (CN + 255) / 256;
    float tAos = timeKernel([&] { aosKernel<<<cGrid, 256>>>(d_p, d_o1, CN); });
    float tSoa = timeKernel([&] { soaKernel<<<cGrid, 256>>>(d_sx, d_o2, CN); });

    CHECK(cudaMemcpy(h_o1, d_o1, cBytes, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_o2, d_o2, cBytes, cudaMemcpyDeviceToHost));
    int badC = 0;
    for (int i = 0; i < CN; i++) if (h_o1[i] != h_o2[i]) badC++;

    // ================= D. stride 访问 =================
    // 只用前 SN 个元素；stride>1 时线程数按 SN/stride 计，访问不超出边界
    size_t sBytes = (size_t)SN * sizeof(float);
    float *d_si, *d_so;
    CHECK(cudaMalloc(&d_si, sBytes));
    CHECK(cudaMalloc(&d_so, sBytes));

    // 初始化输入（device 侧，用 scalar copy kernel 填充）
    {
        float* h_si = (float*)malloc(sBytes);
        for (int i = 0; i < SN; i++) h_si[i] = (float)(i % 1009);
        CHECK(cudaMemcpy(d_si, h_si, sBytes, cudaMemcpyHostToDevice));
        free(h_si);
    }

    const int strides[] = {1, 2, 4, 8, 32};
    float tStride[5];
    for (int s = 0; s < 5; s++) {
        int stride = strides[s];
        int threads = SN / stride;   // 有效线程数，保证 src < SN
        int grid = (threads + 255) / 256;
        tStride[s] = timeKernel([&] {
            strideKernel<<<grid, 256>>>(d_si, d_so, SN, stride);
        });
    }

    // ================= 输出 =================
    double tBytesIO = 2.0 * tBytes;          // 读 + 写
    double vBytesIO = 3.0 * vBytes;          // 读 x、读 y、写 y
    // C 组统一口径：AoS 实际触及 16B/元素（读） + 4B（写）= 20B；SoA 4B（读）+ 4B（写）= 8B
    double cAosIO = (double)CN * 20.0;
    double cSoaIO = (double)CN *  8.0;

    printf("=== A. transpose %dx%d, TILE=%d (REPS=%d) ===\n", TN, TN, TILE, REPS);
    printf("%-20s %10s %9s %14s %6s\n", "kernel", "time(ms)", "speedup", "GB/s(IO)", "check");
    printf("%-20s %10.4f %8.2fx %14.1f %6s\n", "naive[32][32]",   tNaive, 1.0,
           tBytesIO / (tNaive * 1e6), badNaive ? "FAIL" : "PASS");
    printf("%-20s %10.4f %8.2fx %14.1f %6s\n", "padding[32][33]", tPad,   tNaive / tPad,
           tBytesIO / (tPad   * 1e6), badPad   ? "FAIL" : "PASS");
    printf("%-20s %10.4f %8.2fx %14.1f %6s\n", "swizzle XOR",     tSwz,   tNaive / tSwz,
           tBytesIO / (tSwz   * 1e6), badSwz   ? "FAIL" : "PASS");
    printf("%-20s %10.4f %8.2fx %14.1f %6s\n", "blockrows(8row)", tBR,    tNaive / tBR,
           tBytesIO / (tBR    * 1e6), badBR    ? "FAIL" : "PASS");
    printf("  注：padding/swizzle/blockrows 均无 bank conflict；"
           "blockrows 每线程处理 %d 行，占用更少寄存器压力\n", TILE / BLOCK_ROWS);

    printf("\n=== B. saxpy N=%d (%.0f MB/array) ===\n", VN, (double)vBytes / (1024 * 1024));
    printf("%-18s %10s %9s %14s\n", "kernel", "time(ms)", "speedup", "GB/s(IO)");
    printf("%-18s %10.4f %8.2fx %14.1f\n", "scalar", tScalar, 1.0,
           vBytesIO / (tScalar * 1e6));
    printf("%-18s %10.4f %8.2fx %14.1f\n", "float4", tVec4,   tScalar / tVec4,
           vBytesIO / (tVec4   * 1e6));
    printf("  maxDiff(单次 scalar vs float4) = %.6f  %s\n",
           maxDiff, (maxDiff < 1e-5) ? "PASS" : "FAIL");
    printf("  注：saxpy 是纯 memory-bound，标量访问本来就合并，"
           "float4 只减指令数不减带宽，收益在噪声内\n");

    printf("\n=== C. AoS vs SoA N=%d (read .x only) ===\n", CN);
    printf("  带宽口径：AoS=触及 16B(读)+4B(写)=20B/元素；SoA=4B(读)+4B(写)=8B/元素\n");
    printf("%-20s %10s %9s %14s %6s\n", "kernel", "time(ms)", "speedup", "GB/s(IO)", "check");
    printf("%-20s %10.4f %8.2fx %14.1f %6s\n", "AoS (stride 16B)", tAos, 1.0,
           cAosIO / (tAos * 1e6), badC ? "FAIL" : "PASS");
    printf("%-20s %10.4f %8.2fx %14.1f %6s\n", "SoA (stride  4B)", tSoa, tAos / tSoa,
           cSoaIO / (tSoa * 1e6), badC ? "FAIL" : "PASS");

    printf("\n=== D. stride access N=%d (REPS=%d) ===\n", SN, REPS);
    printf("  每线程以给定步长跳跃读取，模拟事务放大（对应教程 2.2 节表格）\n");
    printf("%-12s %10s %9s %14s\n", "stride", "time(ms)", "vs s=1", "GB/s(读)");
    for (int s = 0; s < 5; s++) {
        int stride = strides[s];
        int threads = SN / stride;
        // 每线程读 1 个 float（4B）；有效读字节 = threads * 4B
        double readBytes = (double)threads * 4.0;
        char label[16];
        snprintf(label, sizeof(label), "stride=%d", stride);
        printf("%-12s %10.4f %8.2fx %14.1f\n",
               label, tStride[s], tStride[0] / tStride[s],
               readBytes / (tStride[s] * 1e6));
    }
    printf("  注：stride 增大 → 合并度降低 → 事务数增多 → 有效带宽下降\n");

    // 释放
    CHECK(cudaFree(d_tin)); CHECK(cudaFree(d_tout));
    CHECK(cudaFree(d_x));   CHECK(cudaFree(d_y));
    CHECK(cudaFree(d_p));   CHECK(cudaFree(d_sx));
    CHECK(cudaFree(d_o1));  CHECK(cudaFree(d_o2));
    CHECK(cudaFree(d_si));  CHECK(cudaFree(d_so));
    free(h_in);  free(h_out);
    free(h_x);   free(h_y0);  free(h_ref);  free(h_v4);
    free(h_p);   free(h_sx);  free(h_o1);   free(h_o2);
    return 0;
}
