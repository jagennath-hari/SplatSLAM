// Detect missing contrast, not just large image gradients. Neighbours with
// inconsistent metric depth cannot vote for texture on the central surface.
__device__ inline float contrast(float4 a, float4 b) {
    return (fabsf(a.x-b.x) + fabsf(a.y-b.y) + fabsf(a.z-b.z)) / 3.f;
}

__global__ void detail_kernel(int h, int w, const float4 *target, const float4 *render,
                              const float *alpha, float4 *result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h*w) return;
    const int x = i % w, y = i / w;
    const float4 a = target[i], b = render[i];
    if (x < 2 || x >= w-2 || y < 2 || y >= h-2 || !(alpha[i] >= 0.5f) ||
        !(a.w > 0.f && isfinite(a.w) && fabsf(b.w/alpha[i] - a.w) < 0.05f+0.1f*a.w)) return;
    float peak = 0.f;
    const int offsets[8] = {-1,1,-w,w,-2,2,-2*w,2*w};
    #pragma unroll
    for (int k=0; k<8; ++k) {
        const int j = i + offsets[k];
        const float4 other = target[j];
        if (!(other.w > 0.f && fabsf(a.w-other.w) < 0.03f+0.04f*a.w && alpha[j] >= 0.5f &&
              fabsf(render[j].w/alpha[j]-other.w) < 0.05f+0.1f*other.w)) continue;
        const float missing = contrast(a,other) - contrast(b,render[j]);
        peak = fmaxf(peak, missing * (k < 4 ? 1.f : 0.7f));
    }
    // Discount noise and edges already represented at the correct contrast.
    const float strength = fminf(0.5f, fmaxf(0.f, peak-0.02f));
    result[i] = make_float4(strength, contrast(a,b), 0.f, a.w);
}

Tensor detail_pixels(const Tensor &target, const Tensor &render, const Tensor &alpha) {
    check(target,target,at::kFloat,16);
    check(render,target,at::kFloat,16);
    check(alpha,target,at::kFloat);
    TORCH_CHECK(target.dim()==3 && target.size(2)==4 && target.sizes()==render.sizes() &&
                alpha.dim()==2 && target.size(0)==alpha.size(0) && target.size(1)==alpha.size(1) &&
                alpha.numel() <= INT_MAX-threads, "Expected HxWx4 RGB-D and HxW opacity");
    c10::cuda::CUDAGuard guard(target.device());
    Tensor result = at::zeros_like(target);
    if (!alpha.numel()) return result;
    const int blocks = (alpha.numel()+threads-1)/threads;
    detail_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        alpha.size(0), alpha.size(1), reinterpret_cast<const float4*>(target.data_ptr<float>()),
        reinterpret_cast<const float4*>(render.data_ptr<float>()), alpha.data_ptr<float>(),
        reinterpret_cast<float4*>(result.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}
