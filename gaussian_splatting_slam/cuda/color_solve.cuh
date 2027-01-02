// Included inside tracking.cu. Accumulate one block of the color normal
// equations per Gaussian without materializing a pixel-by-Gaussian Jacobian.
// Let w_i = T_i a_i and A = sum_i w_i. For every pixel,
//   (sum_i w_i delta_i)^2 <= A sum_i w_i delta_i^2.
// A*w_i is thus a safe diagonal majorizer for overlapping splats. This is
// exact for a single contributor. Residuals are for the full composite.
__global__ void color_stats(Scene s, int h, int w, const float4 *residual_depth,
                            const float *alpha, float4 *out) {
    __shared__ Batch batch;
    const int lane = threadIdx.x;
    const int x = blockIdx.x * side + lane % side;
    const int y = blockIdx.y * side + lane / side;
    const bool inside = x < w && y < h;
    const int index = inside ? y * w + x : 0;
    const float4 obs = residual_depth[index];
    const float coverage = alpha[index];
    const float inv_tol = 1.f / (0.05f + 0.1f * obs.w);
    bool done = !inside || !(coverage >= 0.5f && coverage <= 1.f &&
                            obs.w > 0.f && isfinite(obs.w) &&
                            isfinite(obs.x) && isfinite(obs.y) && isfinite(obs.z));
    const int2 r = range_for_tile(s);
    float t = 1.f;
    for (int base = r.x; base < r.y; ) {
        if (!__syncthreads_count(!done)) break;
        const int count = min(threads, r.y - base);
        if (lane < count) batch.load(s, lane, base + lane);
        __syncthreads();
        for (int j = 0; j < count; ++j) {
            if (__all_sync(mask, done)) break;
            float mass = 0.f;
            if (!done) {
                const float3 p = batch.center[j];
                const float a = fminf(cap, opacity_at(p.x-x, p.y-y, batch.conic[j], p.z));
                if (a >= cutoff) {
                    const float next = t * (1.f-a);
                    done = next <= 1.e-4f;
                    const float z = batch.feature[j].w;
                    const float dz = (obs.w-z) * inv_tol;
                    if (!done && z > 0.f && fabsf(dz) < 1.f) {
                        const float q = 1.f - dz*dz;
                        mass = t * a * q * q;
                    }
                    // A depth conflict excludes a vote, never the occlusion.
                    t = next;
                }
            }
            if (!__any_sync(mask, mass > 0.f)) continue;
            const float red = warp_sum(mass > 0.f ? mass * obs.x : 0.f);
            const float green = warp_sum(mass > 0.f ? mass * obs.y : 0.f);
            const float blue = warp_sum(mass > 0.f ? mass * obs.z : 0.f);
            const float weight = warp_sum(mass > 0.f ? mass * coverage : 0.f);
            if ((lane & 31) == 0) {
                float4 *row = out + batch.id[j];
                atomicAdd(&row->x, red);
                atomicAdd(&row->y, green);
                atomicAdd(&row->z, blue);
                atomicAdd(&row->w, weight);
            }
        }
        base += count;
    }
}

Tensor color_equations(int64_t h, int64_t w, const Tensor &ids, const Tensor &bins,
                       const Tensor &xy, const Tensor &conics, const Tensor &features,
                       const Tensor &opacity, const Tensor &residual_depth, const Tensor &alpha) {
    auto s = scene(h, w, ids, bins, xy, conics, features, opacity);
    check(residual_depth, xy, at::kFloat, 16);
    check(alpha, xy, at::kFloat);
    TORCH_CHECK(residual_depth.dim() == 3 && residual_depth.size(0) == h &&
                residual_depth.size(1) == w && residual_depth.size(2) == 4 &&
                alpha.dim() == 2 && alpha.size(0) == h && alpha.size(1) == w,
                "Expected HxWx4 residual/depth and HxW alpha");
    c10::cuda::CUDAGuard guard(xy.device());
    auto out = at::zeros({s.points, 4}, xy.options());
    if (!s.points || !s.intersections) return out;
    const dim3 grid((w + side - 1) / side, (h + side - 1) / side);
    color_stats<<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        s, h, w, reinterpret_cast<const float4 *>(residual_depth.data_ptr<float>()),
        alpha.data_ptr<float>(), reinterpret_cast<float4 *>(out.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
