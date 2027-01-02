// A ray's opacity-normalized variance equals the sum over unordered
// contributor pairs of p_i * p_j * (z_i - z_j)^2, p_i = weight_i / alpha.
// Reuse the rasterizer's two moments, without materializing pairs or sorting again.
__global__ void distortion_kernel(int h, int w, const float *image, const float *alpha,
        const float *second, const float *depth, float *loss, float4 *di, float *da, float *dm) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h*w) return;
    const float z = depth[i], a = alpha[i];
    float value = 0.f, dz = 0.f, d_alpha = 0.f, d_moment = 0.f;
    // Skip silhouettes and invalid observations. The depth gate is fixed
    // supervision, so competing layers cannot lower this cost by moving the edge.
    if (i >= w && i < (h-1)*w && i%w > 0 && i%w < w-1 &&
        a >= 0.85f && z > 0.01f && isfinite(z)) {
        const float limit = 0.02f + 0.04f*z;
        const int offsets[4] = {-1, 1, -w, w};
        bool interior = true;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float other = depth[i+offsets[k]];
            interior &= other > 0.01f && fabsf(other-z) < limit;
        }
        if (interior) {
            const float mu = image[4*i+3] / a;
            const float m2 = second[i] / a;
            const float variance = m2 - mu*mu;
            // A single layer should carry no force despite fp32 roundoff.
            if (variance > 4.f*FLT_EPSILON*m2) {
                const float scale = 0.01f + 0.02f*z;
                const float weight = 0.015f * scale / (h*w);
                value = weight * log1pf(variance / (scale*scale));
                d_moment = weight / ((scale*scale + variance) * a);
                dz = -2.f * mu * d_moment;
                d_alpha = (2.f * mu*mu - m2) * d_moment;
            }
        }
    }
    loss[i] = value;
    di[i] = make_float4(0.f, 0.f, 0.f, dz);
    da[i] = d_alpha;
    dm[i] = d_moment;
}

std::vector<Tensor> ray_distortion(const Tensor &image, const Tensor &alpha,
                                  const Tensor &second, const Tensor &depth) {
    check(image, image, at::kFloat);
    check(alpha, image, at::kFloat);
    check(second, image, at::kFloat);
    check(depth, image, at::kFloat);
    TORCH_CHECK(alpha.dim()==2 && alpha.numel()>0 && alpha.numel()<=INT_MAX/4 &&
                image.dim()==3 && image.size(0)==alpha.size(0) && image.size(1)==alpha.size(1) &&
                image.size(2)==4 && second.sizes()==alpha.sizes() && depth.sizes()==alpha.sizes(),
                "Expected HxWx4 RGBZ, HxW opacity, second moment and depth");
    c10::cuda::CUDAGuard guard(image.device());
    auto loss = at::empty_like(alpha), di = at::empty_like(image);
    auto da = at::empty_like(alpha), dm = at::empty_like(alpha);
    const int blocks = (alpha.numel()+threads-1)/threads;
    distortion_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        alpha.size(0), alpha.size(1), image.data_ptr<float>(), alpha.data_ptr<float>(),
        second.data_ptr<float>(), depth.data_ptr<float>(), loss.data_ptr<float>(),
        reinterpret_cast<float4 *>(di.data_ptr<float>()), da.data_ptr<float>(), dm.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {loss.sum(), di, da, dm};
}
