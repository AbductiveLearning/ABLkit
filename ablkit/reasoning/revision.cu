// Native kernels for the optional CUDA backend. All launches use the caller's stream.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <limits.h>

namespace {
using I = int64_t;

__global__ void expand_kernel(int total, int width, int m, const I* pred,
                              const void* edits, int mode, I* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int pos = i % (width * m);
    I base = pred[(i / (width * m)) * m + i % m];
    if (mode == 0) {
        out[i] = base ^ static_cast<const bool*>(edits)[pos];
    } else {
        I rank = static_cast<const I*>(edits)[pos] - 1;
        out[i] = rank < 0 ? base : rank + (mode == 1 && rank >= base);
    }
}

struct Winner { float cost; int idx; };

__device__ __forceinline__ Winner merge(Winner a, Winner b) {
    return b.cost < a.cost || (b.cost == a.cost && b.idx < a.idx) ? b : a;
}

__device__ __forceinline__ Winner warp_min(Winner w) {
    #pragma unroll
    for (int offset = 16; offset; offset /= 2) {
        Winner other = {__shfl_down_sync(0xffffffff, w.cost, offset),
                        __shfl_down_sync(0xffffffff, w.idx, offset)};
        w = merge(w, other);
    }
    return w;
}

// 0: Hamming, 1: product confidence (also fixed-length rejection),
// 2: average confidence, 3: binary negative log likelihood.
template<int mode>
__device__ float score(const I* labels, const float* p, int m, int c) {
    float v = mode == 1 ? 1.f : 0.f;
    float lanes[8] = {};
    for (int j = 0; j < m; ++j) {
        I k = labels[j];
        if (k < 0 || k >= c) return CUDART_INF_F;
        float x = p[j*c + k];
        if (mode == 1) v *= x;
        else if (mode == 3 && j < (m/8)*8) {
            // Match NumPy's short-axis summation order.
            lanes[j%8] += x;
            if (j+1 == (m/8)*8)
                v = ((lanes[0]+lanes[1])+(lanes[2]+lanes[3])) +
                    ((lanes[4]+lanes[5])+(lanes[6]+lanes[7]));
        } else v += x;
    }
    if (mode == 3) return v;
    return 1.f - (mode == 2 ? v / m : v);
}

template<int mode>
__global__ void choose_kernel(int n, int m, int c, const I* labels, const bool* valid,
                              const float* p, const I* distance, I* out) {
    int row = blockIdx.x, t = threadIdx.x;
    __shared__ Winner winners[8];
    __shared__ int best;
    Winner w = {CUDART_INF_F, INT_MAX};
    for (int k = t; k < n; k += blockDim.x) {
        int i = row*n+k;
        if (!valid[i]) continue;
        float s = mode == 0 ? float(distance[i]) :
                  score<mode>(labels+i*m, p+row*m*c, m, c);
        if (s < CUDART_INF_F) w = merge(w, {s, k});
    }
    w = warp_min(w);
    if (t%32 == 0) winners[t/32] = w;
    __syncthreads();
    if (t < 32) {
        w = t < blockDim.x/32 ? winners[t] : Winner{CUDART_INF_F, INT_MAX};
        w = warp_min(w);
        if (t == 0) best = w.idx;
    }
    __syncthreads();
    for (int j = t; j < m; j += blockDim.x)
        out[row*m+j] = best == INT_MAX ? -1 : labels[(row*n+best)*m+j];
}
} // namespace

extern "C" int expand_plan(int total, int n, int m, int mode, const I* pred,
                           const void* edits, I* out, cudaStream_t stream) {
    expand_kernel<<<(total+255)/256,256,0,stream>>>(total,n,m,pred,edits,mode,out);
    return cudaGetLastError();
}

extern "C" int choose(int b, int n, int m, int c, int mode, const I* labels,
                      const bool* valid, const float* p, const I* distance, I* out,
                      cudaStream_t stream) {
    int threads = n <= 32 ? 32 : (n <= 128 ? 128 : 256);
    #define RUN(K) choose_kernel<K><<<b,threads,0,stream>>>(n,m,c,labels,valid,p,distance,out)
    switch (mode) {
        case 0: RUN(0); break;
        case 1: RUN(1); break;
        case 2: RUN(2); break;
        case 3: RUN(3); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// Accumulate pair costs directly instead of broadcasting [B,N,M,M].
__global__ void similarity_kernel(int size, int n, int m, const I* labels,
                                  const double* sim, double* out) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= size) return;
    const I* x = labels + i*m;
    const double* s = sim + (i/n)*m*m;
    double same = 0., diff = 0.;
    int a = 0, b = 0;
    for (int j = 0; j < m; ++j)
        for (int k = j+1; k < m; ++k) {
            if (x[j] == x[k]) { same += s[j*m+k]; ++a; }
            else { diff += s[j*m+k]; ++b; }
        }
    out[i] = (b ? diff/b : 0.) - (a ? same/a : 0.);
}

extern "C" int similarity(int size, int n, int m, const I* labels,
                          const double* sim, double* out, cudaStream_t stream) {
    similarity_kernel<<<(size+255)/256,256,0,stream>>>(size,n,m,labels,sim,out);
    return cudaGetLastError();
}
