// Included by tracking.cu. Compute the photometric scalar and its RGB
// derivative together so autograd only needs to retain the final gradient.
// Symmetric 11-tap Gaussian (sigma 1.5), normalized over valid samples.
__device__ __constant__ float ssim_kernel[11] = {
    0.0010283801f, 0.0075987581f, 0.035994513f, 0.10936069f, 0.21300554f,
    0.26601172f,
    0.21300554f, 0.10936069f, 0.035994513f, 0.0075987581f, 0.0010283801f
};

// Forward filters (x, y, support, x², y², xy). The adjoint filters the
// coefficients of (1, x, y) using the same symmetric window. Each output
// pixel owns its gradient, including contributions from neighboring windows.
template<bool adjoint>
__global__ void ssim_pass(int h, int w, const float *image, const float *target,
        const bool *lit, const float *weights, float3 *coefficients, float *output) {
    constexpr int extent = side + 10;
    constexpr int fields = adjoint ? 3 : 6;
    __shared__ float3 tile[extent][extent];
    __shared__ float horizontal[fields][extent][side];
    const int lane = threadIdx.x;
    const int x0 = blockIdx.x * side, y0 = blockIdx.y * side;
    const int c = blockIdx.z;
    for (int i = lane; i < extent * extent; i += threads) {
        const int x = x0 + i % extent - 5, y = y0 + i / extent - 5;
        float3 value = {0.f, 0.f, 0.f};
        if (x >= 0 && x < w && y >= 0 && y < h && lit[y*w+x]) {
            const int k = (y*w+x)*3 + c;
            value = adjoint ? coefficients[k] : make_float3(image[k], target[k], 1.f);
        }
        tile[i/extent][i%extent] = value;
    }
    __syncthreads();
    for (int i = lane; i < extent * side; i += threads) {
        const int row = i / side, col = i % side;
        float acc[fields] = {};
        #pragma unroll
        for (int j = 0; j < 11; ++j) {
            const float3 v = tile[row][col+j];
            const float b = ssim_kernel[j];
            acc[0] += b * v.x;
            acc[1] += b * v.y;
            acc[2] += b * v.z;
            if constexpr (!adjoint) {
                acc[3] += b * (v.x * v.x);
                acc[4] += b * (v.y * v.y);
                acc[5] += b * (v.x * v.y);
            }
        }
        #pragma unroll
        for (int f = 0; f < fields; ++f) horizontal[f][row][col] = acc[f];
    }
    __syncthreads();

    const int row = lane / side, col = lane % side;
    const int x = x0 + col, y = y0 + row;
    if (x >= w || y >= h) return;
    const int pixel = y*w+x, k = 3*pixel+c;
    if (!lit[pixel]) {
        output[k] = 0.f;
        return;
    }
    float m[fields] = {};
    #pragma unroll
    for (int j = 0; j < 11; ++j) {
        #pragma unroll
        for (int f = 0; f < fields; ++f)
            m[f] += ssim_kernel[j] * horizontal[f][row+j][col];
    }
    const float residual = image[k] - target[k];
    const float weight = weights ? weights[pixel] : 1.f;
    if constexpr (adjoint) {
        const float sign = float(residual > 0.f) - float(residual < 0.f);
        const float ds = m[0] + image[k]*m[1] + target[k]*m[2];
        output[k] = (0.8f * weight * sign - 0.2f * ds) / float(3*h*w);
    } else {
        // A lit center always supplies support, even for a 1x1 image.
        const float inv = 1.f / m[2];
        const float u = m[0] * inv, v = m[1] * inv;
        const float vx = m[3] * inv - u*u, vy = m[4] * inv - v*v;
        const float cov = m[5] * inv - u*v;
        const float a = u*u + v*v + 0.0001f, b = vx + vy + 0.0009f;
        const float luminance = (2.f*u*v + 0.0001f) / a;
        const float contrast = (2.f*cov + 0.0009f) / b;
        output[k] = weight * (0.8f * fabsf(residual) + 0.2f * (1.f - luminance * contrast));
        const float dc = 2.f * weight * inv * luminance / b;
        const float dl = 2.f * weight * inv * contrast * (v - luminance*u) / a;
        coefficients[k] = {dl + dc * (contrast*u - v), -dc * contrast, dc};
    }
}

std::vector<Tensor> ssim_loss(const Tensor &image, const Tensor &target,
        const Tensor &lit, const Tensor &weights) {
    check(image, image, at::kFloat);
    check(target, image, at::kFloat);
    check(lit, image, at::kBool, 1);
    check(weights, image, at::kFloat);
    TORCH_CHECK(image.dim() == 3 && image.size(2) == 3 && image.numel() > 0 &&
                image.numel() <= INT_MAX && image.sizes() == target.sizes() &&
                lit.numel() == image.numel()/3 &&
                (weights.numel() == 0 || weights.numel() == lit.numel()), "Invalid SSIM inputs");
    c10::cuda::CUDAGuard guard(image.device());
    const int h = image.size(0), w = image.size(1);
    const dim3 grid((w + side - 1) / side, (h + side - 1) / side, 3);
    TORCH_CHECK(grid.y <= 65535, "SSIM image too tall");
    Tensor scratch = at::empty({image.numel(), 3}, image.options());
    Tensor output = at::empty_like(image);
    auto coeff = reinterpret_cast<float3 *>(scratch.data_ptr<float>());
    const float *weight = weights.numel() ? weights.data_ptr<float>() : nullptr;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    ssim_pass<false><<<grid, threads, 0, stream>>>(
        h, w, image.data_ptr<float>(), target.data_ptr<float>(), lit.data_ptr<bool>(),
        weight, coeff, output.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    Tensor loss = output.mean();
    ssim_pass<true><<<grid, threads, 0, stream>>>(
        h, w, image.data_ptr<float>(), target.data_ptr<float>(), lit.data_ptr<bool>(),
        weight, coeff, output.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {loss, output};
}
