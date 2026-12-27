// Appended to revision.cu only for a compiled integer rule.
namespace {
constexpr int M = @M@, C = @C@, D = @D@, MODE = @MODE@;
__device__ __forceinline__ I decode(const I* base, unsigned long long code, int j) {
    if constexpr (C == 2) return base[j] ^ ((code >> j) & 1ull);
    int rank = int((code >> (4*j)) & 15ull) - 1;
    return rank < 0 ? base[j] : rank + (rank >= base[j]);
}
__device__ __forceinline__ bool match(const I* x, const I* y) {
    @RULE@
}

__global__ void fused_kernel(int n, int extra, const I* pred, const I* codes,
                             const I* depths, const I* target, const float* prob, I* out) {
    const int row = blockIdx.x, t = threadIdx.x;
    const I* base = pred + row*M;
    __shared__ Winner partial[8];
    __shared__ int best, nearest;
    extern __shared__ float scores[];
    // A negative extra means the full correction radius is admissible.
    if (extra >= 0) {
        if (!t) nearest = M+1;
        __syncthreads();
    }
    Winner w = {CUDART_INF_F, INT_MAX};
    int min_depth = M+1;
    for (int k=t; k<n; k+=blockDim.x) {
        I x[M];
        unsigned long long code = codes[k];
        #pragma unroll
        for (int j=0; j<M; ++j) x[j] = decode(base,code,j);
        float v = CUDART_INF_F;
        if (match(x, target + row*D)) {
            int d = int(depths[k]);
            min_depth = min(min_depth,d);
            if constexpr (MODE == 0) v = float(d);
            else v = score<MODE>(x,prob+row*M*C,M,C);
        }
        if (extra >= 0) scores[k] = v;
        else if (v < CUDART_INF_F) w = merge(w, {v,k});
    }
    if (extra >= 0) {
        if (min_depth <= M) atomicMin(&nearest,min_depth);
        __syncthreads();
        for (int k=t; k<n; k+=blockDim.x)
            if (depths[k] <= nearest + extra && scores[k] < CUDART_INF_F)
                w = merge(w, {scores[k],k});
    }
    w = warp_min(w);
    if (t%32 == 0) partial[t/32] = w;
    __syncthreads();
    if (t < 32) {
        w = t < blockDim.x/32 ? partial[t] : Winner{CUDART_INF_F, INT_MAX};
        w = warp_min(w);
        if (!t) best = w.idx;
    }
    __syncthreads();
    if (t<M) out[row*M+t] = best == INT_MAX ? -1 : decode(base,codes[best],t);
}
} // namespace
extern "C" int fused_search(int b, int n, int extra, const I* pred, const I* codes,
                             const I* depth, const I* y, const float* prob, I* out,
                             cudaStream_t stream) {
    int threads = n<=32 ? 32 : (n<=128 ? 128 : 256);
    fused_kernel<<<b,threads,extra<0 ? 0 : sizeof(float)*n,stream>>>(
        n,extra,pred,codes,depth,y,prob,out);
    return cudaGetLastError();
}
