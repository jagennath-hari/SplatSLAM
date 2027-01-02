// RGB + axial depth for frozen-map tracking and trainable Gaussian maps.
// The caller supplies sorted tile lists and differentiates normalization by
// accumulated opacity. Image coordinates and tile size match gsplat 0.1.3.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <vector>

namespace {
using at::Tensor;
constexpr int side = 16;
constexpr int threads = side * side;
constexpr float cap = 0.999f;
constexpr float cutoff = 1.f / 255.f;
constexpr unsigned mask = 0xffffffffu;

struct Scene {
    const int *ids;
    const int2 *bins;
    const float2 *xy;
    const float3 *conics;
    const float4 *features;
    const float *opacity;
    int points, intersections;
};

// One cooperative load per Gaussian per tile. Broadcast shared reads to
// all pixels in the block instead of gathering the same splat repeatedly.
struct Batch {
    float3 center[threads];
    float3 conic[threads];
    float4 feature[threads];
    int id[threads];

    __device__ void load(Scene s, int lane, int index) {
        int g = s.ids[index];
        if (static_cast<unsigned>(g) >= static_cast<unsigned>(s.points)) {
            center[lane] = {0.f, 0.f, 0.f};
            conic[lane] = {0.f, 0.f, 0.f};
            feature[lane] = {0.f, 0.f, 0.f, 0.f};
            id[lane] = 0;
            return;
        }
        float2 p = s.xy[g];
        center[lane] = {p.x, p.y, s.opacity[g]};
        conic[lane] = s.conics[g];
        feature[lane] = s.features[g];
        id[lane] = g;
    }
};

__device__ __forceinline__ float opacity_at(float dx, float dy, float3 c, float opacity) {
    float sigma = 0.5f * (c.x * dx * dx + c.z * dy * dy) + c.y * dx * dy;
    return sigma < 0.f ? 0.f : opacity * __expf(-sigma);
}

// Each warp already owns two adjacent rows in this 16x16 tile. Bound the
// above-cutoff ellipse on each axis, retaining every warp it could touch.
// For a fixed y, minimizing the quadratic over x gives det(Q)*dy^2/Qxx.
// Inflate the interval for fp32 cancellation and the approximate exponential.
// Uncertain projections take the original per-pixel path.
__device__ __forceinline__ unsigned subtile_mask(float3 p, float3 q) {
    if (p.z < cutoff) return 0;
    constexpr float guard = 64.f * FLT_EPSILON;
    const float det = (1.f - guard) * (q.x * q.z) - q.y * q.y;
    if (!(q.x > 0.f && q.z > 0.f && det > FLT_MIN && isfinite(det) &&
          isfinite(p.x) && isfinite(p.y) && isfinite(p.z))) return 0xffu;
    const float scale = (2.f * __logf(p.z / cutoff) + guard) / det;
    if (!(scale > FLT_MIN && isfinite(scale))) return 0xffu;
    const float ex = sqrtf(scale * q.z) + guard * (1.f + fabsf(p.x));
    const float ey = sqrtf(scale * q.x) + guard * (1.f + fabsf(p.y));
    const float x = p.x - float(blockIdx.x * side);
    const float y = p.y - float(blockIdx.y * side);
    if (x + ex < 0 || x - ex > side - 1 || y + ey < 0 || y - ey > side - 1)
        return 0;
    const int first = int(ceilf(fmaxf(0.f, y - ey))) / 2;
    const int last = int(fminf(side - 1.f, y + ey)) / 2;
    return (0xffu << first) & ((2u << last) - 1u);
}

__device__ __forceinline__ int2 range_for_tile(Scene s) {
    int2 r = s.bins[blockIdx.y * gridDim.x + blockIdx.x];
    if (r.x < 0 || r.x > r.y || r.y > s.intersections) return {0, 0};
    return r;
}

// The surface path interpolates inverse depth over a splat footprint.
// dx,dy point from the pixel to the Gaussian center. Clamp near grazing
// angles to avoid crossing the tangent plane's horizon.
__device__ __forceinline__ float surface_ratio(float2 slope, float dx, float dy) {
    return 1.f / fminf(1.25f, fmaxf(0.75f, 1.f - slope.x*dx - slope.y*dy));
}

template<bool subtiles, bool count_touches, bool evidence = false, bool surface = false>
__global__ void composite(Scene s, int h, int w, float4 *image, float *trans, int *last, int *touches,
                          float *mass, const float2 *slopes=nullptr, float *second=nullptr) {
    __shared__ float2 plane[surface ? threads : 1];
    __shared__ unsigned overlap[subtiles ? threads : 1];
    float moment = 0.f;
    __shared__ Batch batch;
    const int lane = threadIdx.x;
    const int x = blockIdx.x * side + lane % side;
    const int y = blockIdx.y * side + lane / side;
    const bool inside = x < w && y < h;
    const int2 r = range_for_tile(s);
    bool done = !inside;
    int idx = -1;
    float t = 1.f;
    float4 v = {0.f, 0.f, 0.f, 0.f};

    for (int base = r.x; base < r.y; ) {
        if (!__syncthreads_count(!done)) break;
        const int count = min(threads, r.y - base);
        if (lane < count) {
            batch.load(s, lane, base + lane);
            if (subtiles) overlap[lane] = subtile_mask(batch.center[lane], batch.conic[lane]);
            if (surface) plane[lane] = slopes[batch.id[lane]];
        }
        __syncthreads();
        if (!done) {
            for (int j = 0; j < count; ++j) {
                if (subtiles && !(overlap[j] & (1u << (lane / 32)))) continue;
                const float3 p = batch.center[j];
                const float a = fminf(cap, opacity_at(p.x - x, p.y - y, batch.conic[j], p.z));
                if (a < cutoff) continue;
                const float next = t * (1.f - a);
                if (next <= 1.e-4f) {
                    done = true;
                    break;
                }
                if (count_touches && next > 0.5f) atomicExch(touches + batch.id[j], 1);
                const float4 f = batch.feature[j];
                const float weight = a * t;
                if (evidence) atomicAdd(mass + batch.id[j], weight);
                v.x += weight * f.x;
                v.y += weight * f.y;
                v.z += weight * f.z;
                float z = f.w;
                if (surface) z *= surface_ratio(plane[j], p.x - x, p.y - y);
                v.w += weight * z;
                if (surface && second) moment += weight * z * z;
                t = next;
                idx = base + j;  // inclusive last accepted contribution
            }
        }
        base += count;
    }
    if (inside) {
        const int i = y * w + x;
        image[i] = v;
        if (surface && second) second[i] = moment;
        trans[i] = t;
        last[i] = idx;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int k = 16; k; k >>= 1) v += __shfl_down_sync(mask, v, k);
    return v;
}

template<bool subtiles, bool mapping, bool surface, bool absgrad>
__global__ void composite_vjp(
    Scene s, int h, int w, const float *trans, const int *last,
    const float4 *grad_image, const float *grad_alpha,
    float2 *dxy, float3 *dconic, float4 *dfeature, float *dopacity,
    const float2 *slopes, float2 *dslopes, const float *grad_second, float *magnitude
) {
    __shared__ float2 plane[surface ? threads : 1];
    __shared__ unsigned overlap[subtiles ? threads : 1];
    __shared__ Batch batch;
    const int lane = threadIdx.x;
    const int x = blockIdx.x * side + lane % side;
    const int y = blockIdx.y * side + lane / side;
    const int2 r = range_for_tile(s);
    const bool inside = x < w && y < h;
    const int i = inside ? y * w + x : 0;
    const int idx = inside ? last[i] : -1;
    const float4 v = grad_image[i];
    const float vm = surface && grad_second ? grad_second[i] : 0.f;
    float t = trans[i];
    // Dot the suffix of the composited features with the upstream gradient.
    // This scalar suffices to differentiate all four channels, including
    // their dependence on transmittance and on alpha = 1 - final_T.
    float suffix = -t * grad_alpha[i];
    int warp_last = idx;
    #pragma unroll
    for (int k = 16; k; k >>= 1)
        warp_last = max(warp_last, __shfl_xor_sync(mask, warp_last, k));

    for (int end = r.y; end > r.x; ) {
        const int count = min(threads, end - r.x);
        __syncthreads();
        if (lane < count) {
            batch.load(s, lane, end - 1 - lane);
            if (subtiles) overlap[lane] = subtile_mask(batch.center[lane], batch.conic[lane]);
            if (surface) plane[lane] = slopes[batch.id[lane]];
        }
        __syncthreads();
        for (int j = max(0, end - 1 - warp_last); j < count; ++j) {
            if (subtiles && !(overlap[j] & (1u << (lane / 32)))) continue;
            const float3 p = batch.center[j];
            const float3 c = batch.conic[j];
            const float dx = p.x - x, dy = p.y - y;
            const float raw = opacity_at(dx, dy, c, p.z);
            const bool active = idx >= end - 1 - j && raw >= cutoff;
            if (!__any_sync(mask, active)) continue;

            float ds = 0.f, weight = 0.f, depth_grad = 0.f, tilt = 0.f;
            const float2 slope = surface ? plane[j] : make_float2(0.f,0.f);
            if (active) {
                const float a = fminf(cap, raw);
                const float inv = 1.f / (1.f - a);
                t *= inv;
                const float4 f = batch.feature[j];
                const float scale = surface ? surface_ratio(slope, dx, dy) : 1.f;
                const float z = f.w * scale;
                float dot = f.x * v.x + f.y * v.y + f.z * v.z + z * v.w;
                if (surface) dot += vm * z * z;
                weight = a * t;
                if (surface) {
                    depth_grad = weight * (v.w + 2.f * z * vm) * scale;
                    const float offset = slope.x * dx + slope.y * dy;
                    if (fabsf(offset) < .25f) tilt = depth_grad * z;
                }
                // Clipped opacity is locally constant. The RGBZ features
                // still contribute gradients even for an opaque splat.
                if (raw < cap) ds = -raw * (t * dot - suffix * inv);
                suffix += weight * dot;
            }

            // All lanes process the same Gaussian. Reduce before atomics.
            const float ux = ds * (c.x * dx + c.y * dy) + tilt * slope.x;
            const float uy = ds * (c.y * dx + c.z * dy) + tilt * slope.y;
            const float gx = warp_sum(ux);
            const float gy = warp_sum(uy);
            // Preserve opposing per-pixel RGB-D contributions for density
            // control only. Limit alpha compensation near empty pixels.
            float detail = 0.f;
            if (absgrad) {
                const float a = ux * (0.5f * w);
                const float b = uy * (0.5f * h);
                detail = warp_sum(sqrtf(a*a + b*b) / fmaxf(0.25f, 1.f - trans[i]));
            }
            const float xx = warp_sum(0.5f * ds * dx * dx);
            const float xy = warp_sum(ds * dx * dy);
            const float yy = warp_sum(0.5f * ds * dy * dy);
            const float dz = warp_sum(surface ? depth_grad : weight * v.w);
            const float du = surface ? warp_sum(tilt * dx) : 0.f;
            const float dv = surface ? warp_sum(tilt * dy) : 0.f;
            float dr = 0.f, dg = 0.f, db = 0.f, dop = 0.f;
            if (mapping) {
                dr = warp_sum(weight * v.x);
                dg = warp_sum(weight * v.y);
                db = warp_sum(weight * v.z);
                // raw = opacity * exp(-sigma), so dL/dopacity = -ds/opacity.
                // All lanes share the same opacity and at least one passed
                // the positive cutoff. Divide once after reducing the warp.
                dop = warp_sum(-ds);
            }
            if ((lane & 31) == 0) {
                const int g = batch.id[j];
                atomicAdd(&dxy[g].x, gx);
                atomicAdd(&dxy[g].y, gy);
                if (absgrad) atomicAdd(magnitude + g, detail);
                atomicAdd(&dconic[g].x, xx);
                // Full packed derivative. The projection adapter converts
                // this to gsplat's symmetric 2x2 matrix convention.
                atomicAdd(&dconic[g].y, xy);
                atomicAdd(&dconic[g].z, yy);
                atomicAdd(&dfeature[g].w, dz);
                if (surface) {
                    atomicAdd(&dslopes[g].x, du);
                    atomicAdd(&dslopes[g].y, dv);
                }
                if (mapping) {
                    atomicAdd(&dfeature[g].x, dr);
                    atomicAdd(&dfeature[g].y, dg);
                    atomicAdd(&dfeature[g].z, db);
                    atomicAdd(&dopacity[g], dop / p.z);
                }
            }
        }
        end -= count;
    }
}

void check(const Tensor &x, const Tensor &ref, at::ScalarType dtype, int align = 4) {
    TORCH_CHECK(x.is_cuda() && x.device() == ref.device() && x.scalar_type() == dtype &&
                x.is_contiguous(), "Expected a contiguous tensor on the tracking GPU with type ", dtype);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % align == 0, "Misaligned tracking input");
}

// Bound the above-cutoff ellipse once per Gaussian. Its axis extents are
// sqrt(2 log(opacity / cutoff) * diag(inverse(conic))). Keep the original
// gsplat rectangle for ill-conditioned projections and never extend its support.
__global__ void ellipse_boxes(int n, int h, int w, const float2 *xy, const int *radii,
    const int *hits, const float3 *conics, const float *opacity, int4 *boxes, int64_t *counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    counts[i] = 0;
    if (hits[i] <= 0 || opacity[i] < cutoff) return;
    const float2 p = xy[i];
    const float3 q = conics[i];
    const float r = radii[i] / float(side);
    int x0 = max(0, int(p.x / side - r)), y0 = max(0, int(p.y / side - r));
    int x1 = min((w - 1) / side + 1, int(p.x / side + r + 1.f));
    int y1 = min((h - 1) / side + 1, int(p.y / side + r + 1.f));
    // Round outwards, including when diagonal and off-diagonal terms cancel.
    constexpr float guard = 64.f * FLT_EPSILON;
    const float det = (1.f - guard) * (q.x * q.z) - q.y * q.y;
    if (q.x > 0.f && q.z > 0.f && det > 0.f && isfinite(det)) {
        const float scale = (2.f * __logf(opacity[i] / cutoff) + guard) / det;
        const float ex = sqrtf(scale * q.z) + guard * (1.f + fabsf(p.x));
        const float ey = sqrtf(scale * q.x) + guard * (1.f + fabsf(p.y));
        // Pixel centers are integer coordinates. Ceil the low endpoint before
        // assigning its tile to avoid counting a row with no reachable pixels.
        x0 = max(x0, int(ceilf(fmaxf(0.f, p.x - ex)) / side));
        y0 = max(y0, int(ceilf(fmaxf(0.f, p.y - ey)) / side));
        x1 = min(x1, int(fminf(float(w), p.x + ex) / side) + 1);
        y1 = min(y1, int(fminf(float(h), p.y + ey) / side) + 1);
    }
    if (x1 <= x0 || y1 <= y0) return;
    boxes[i] = {x0, y0, x1, y1};
    counts[i] = (x1 - x0) * (y1 - y0);
}

// Prefix sums preserve the original Gaussian order for equal-depth keys.
__global__ void emit_boxes(int n, int nx, const float *depth, const int4 *boxes,
    const int64_t *offsets, int64_t *keys, int *ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t cursor = i ? offsets[i - 1] : 0;
    if (cursor == offsets[i]) return;
    const int4 box = boxes[i];
    for (int y = box.y; y < box.w; ++y) {
        for (int x = box.x; x < box.z; ++x) {
            keys[cursor] = (int64_t(y * nx + x) << 32) | __float_as_uint(depth[i]);
            ids[cursor++] = i;
        }
    }
}

std::vector<Tensor> filtered_intersections(int64_t h, int64_t w, const Tensor &xy,
    const Tensor &depth, const Tensor &radii, const Tensor &hits, const Tensor &conics,
    const Tensor &opacity) {
    check(xy, xy, at::kFloat, 8);
    check(depth, xy, at::kFloat);
    check(radii, xy, at::kInt);
    check(hits, xy, at::kInt);
    check(conics, xy, at::kFloat);
    check(opacity, xy, at::kFloat);
    const auto n = xy.size(0);
    TORCH_CHECK(h > 0 && w > 0 && h <= 65535 * side && w <= INT_MAX / h && n <= INT_MAX &&
                xy.dim() == 2 && xy.size(1) == 2 && depth.numel() == n && radii.numel() == n &&
                hits.numel() == n && conics.dim() == 2 && conics.size(0) == n &&
                conics.size(1) == 3 && opacity.numel() == n, "Invalid tile filter inputs");
    c10::cuda::CUDAGuard guard(xy.device());
    auto offsets = at::empty({n}, xy.options().dtype(at::kLong));
    if (!n) return {offsets, hits.flatten()};
    auto stream = c10::cuda::getCurrentCUDAStream();
    const auto blocks = (n + threads - 1) / threads;
    const auto centers = reinterpret_cast<const float2 *>(xy.data_ptr<float>());
    const auto shapes = reinterpret_cast<const float3 *>(conics.data_ptr<float>());
    auto boxes = at::empty({n, 4}, hits.options());
    auto rects = reinterpret_cast<int4 *>(boxes.data_ptr<int>());
    ellipse_boxes<<<blocks, threads, 0, stream>>>(
        n,h,w,centers,radii.data_ptr<int>(),hits.data_ptr<int>(),shapes,opacity.data_ptr<float>(),
        rects,offsets.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    offsets = offsets.cumsum(0);
    const auto count = offsets[n-1].item<int64_t>();
    TORCH_CHECK(count <= INT_MAX, "Too many Gaussian-tile intersections");
    auto keys = at::empty({count}, offsets.options());
    auto ids = at::empty({count}, hits.options());
    if (count) {
        emit_boxes<<<blocks, threads, 0, stream>>>(
            n,(w - 1) / side + 1,depth.data_ptr<float>(),rects,offsets.data_ptr<int64_t>(),
            keys.data_ptr<int64_t>(),ids.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {keys, ids};
}

Scene scene(int64_t h, int64_t w, const Tensor &ids, const Tensor &bins, const Tensor &xy,
            const Tensor &conics, const Tensor &features, const Tensor &opacity) {
    check(xy, xy, at::kFloat, 8);
    check(conics, xy, at::kFloat);
    check(features, xy, at::kFloat, 16);
    check(opacity, xy, at::kFloat);
    check(ids, xy, at::kInt);
    check(bins, xy, at::kInt, 8);
    TORCH_CHECK(h > 0 && w > 0 && h <= 65535 * side && w <= INT_MAX / h, "Invalid tracking size");
    const int64_t tiles = ((w + side - 1) / side) * ((h + side - 1) / side);
    TORCH_CHECK(ids.numel() <= INT_MAX && bins.dim() == 2 && bins.size(1) == 2 &&
                bins.size(0) >= tiles, "Invalid tile list");
    const auto n = xy.size(0);
    TORCH_CHECK(n <= INT_MAX && xy.dim() == 2 && xy.size(1) == 2 &&
                conics.dim() == 2 && conics.size(0) == n && conics.size(1) == 3 &&
                features.dim() == 2 && features.size(0) == n && features.size(1) == 4 &&
                opacity.numel() == n, "Expected Nx2 centers, Nx3 conics, Nx4 RGBZ and N opacities");
    return {ids.data_ptr<int>(), reinterpret_cast<const int2 *>(bins.data_ptr<int>()),
            reinterpret_cast<const float2 *>(xy.data_ptr<float>()),
            reinterpret_cast<const float3 *>(conics.data_ptr<float>()),
            reinterpret_cast<const float4 *>(features.data_ptr<float>()),
            opacity.data_ptr<float>(), static_cast<int>(n), static_cast<int>(ids.numel())};
}

const float2 *slope_data(const Tensor &slopes, const Tensor &xy) {
    check(slopes,xy,at::kFloat,8);
    TORCH_CHECK(slopes.sizes() == xy.sizes(), "Expected one inverse-depth slope per center");
    return reinterpret_cast<const float2 *>(slopes.data_ptr<float>());
}

template<bool subtiles>
std::vector<Tensor> forward(int64_t h, int64_t w, const Tensor &ids, const Tensor &bins,
                            const Tensor &xy, const Tensor &conics, const Tensor &features,
                            const Tensor &opacity, bool visibility, bool evidence = false,
                            const Tensor &slopes = Tensor(), bool moments = false) {
    auto s = scene(h, w, ids, bins, xy, conics, features, opacity);
    c10::cuda::CUDAGuard guard(xy.device());
    auto img = at::empty({h, w, 4}, xy.options());
    auto trans = at::empty({h, w}, xy.options());
    auto last = at::empty({h, w}, ids.options());
    const dim3 grid((w + side - 1) / side, (h + side - 1) / side);
    if (slopes.defined()) {
        auto second = moments ? at::empty_like(trans) : at::empty({0}, xy.options());
        composite<subtiles,false,false,true><<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            s,h,w,reinterpret_cast<float4 *>(img.data_ptr<float>()),trans.data_ptr<float>(),
            last.data_ptr<int>(),nullptr,nullptr,slope_data(slopes,xy),
            moments ? second.data_ptr<float>() : nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {img, trans, last, second};
    }
    if (visibility) {
        auto touched = at::zeros({s.points}, ids.options());
        composite<subtiles,true><<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            s,h,w,reinterpret_cast<float4 *>(img.data_ptr<float>()),trans.data_ptr<float>(),
            last.data_ptr<int>(),touched.data_ptr<int>(),nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {touched};
    }
    if (evidence) {
        auto mass = at::zeros({s.points}, xy.options());
        composite<subtiles,false,true><<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            s,h,w,reinterpret_cast<float4 *>(img.data_ptr<float>()),trans.data_ptr<float>(),
            last.data_ptr<int>(),nullptr,mass.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {img, trans, mass};
    }
    composite<subtiles,false><<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        s, h, w, reinterpret_cast<float4 *>(img.data_ptr<float>()),
        trans.data_ptr<float>(), last.data_ptr<int>(), nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {img, trans, last};
}

constexpr int channels = 64;

// Assign individual pixel centers to the corresponding patch. A splat
// spanning a patch boundary can thus receive evidence from both sides.
__device__ int patch_at(int p, int size, int patches) {
    return ((2LL * p + 1) * patches) / (2LL * size);
}

// Per-view region labels are local patch indices, never persistent IDs.
// Reserve a small histogram per splat, aggregating the same label across
// all tiles. A full histogram is treated as ambiguous by the caller.
constexpr int region_slots = 8;

__device__ void vote_region(int g, int label, float mass, int *groups, float *scores) {
    if (label < 0) return;
    for (int slot = 0; slot < region_slots; ++slot) {
        const int i = g * region_slots + slot;
        const int old = atomicCAS(groups + i, -1, label);
        if (old == -1 || old == label) {
            atomicAdd(scores + i, mass);
            return;
        }
    }
}

template<bool measure_confidence>
__global__ void accumulate_features(Scene s, int h, int w, const float *depth,
                                    int gh, int gw, const float *grid,
                                    float *sums, float *weights, const int *labels,
                                    int *groups, float *scores, float *confidence) {
    __shared__ Batch batch;
    // A 16x16 tile normally touches at most 3x3 feature patches. Use
    // smaller batches for finer grids to keep shared memory bounded.
    constexpr int capacity = threads * 9;
    __shared__ float votes[capacity];
    const int2 r = range_for_tile(s);
    if (r.x == r.y) return;
    const int lane = threadIdx.x;
    const int left = blockIdx.x * side, top = blockIdx.y * side;
    const int x = left + lane % side, y = top + lane / side;
    const int col = patch_at(left, w, gw), row = patch_at(top, h, gh);
    const int cols = patch_at(min(left + side, w) - 1, w, gw) - col + 1;
    const int rows = patch_at(min(top + side, h) - 1, h, gh) - row + 1;
    const int patches = rows * cols;
    const int patch = (patch_at(y, h, gh) - row) * cols + patch_at(x, w, gw) - col;
    const float d = x < w && y < h ? depth[y * w + x] : 0.f;
    bool done = !(d > 0.f && isfinite(d));
    const float inv_tol = 1.f / (0.03f + 0.06f * d);
    const float reliability = !measure_confidence && confidence && !done
        ? confidence[y * w + x] : 1.f;
    float supported = 0.f;
    float t = 1.f;
    for (int base = r.x; base < r.y; ) {
        if (!__syncthreads_count(!done)) break;
        const int count = min(min(threads, capacity / patches), r.y - base);
        if (!measure_confidence)
            for (int k = lane; k < count * patches; k += threads) votes[k] = 0.f;
        if (lane < count) batch.load(s, lane, base + lane);
        __syncthreads();
        if (!done) {
            for (int j = 0; j < count; ++j) {
                const float3 p = batch.center[j];
                const float a = fminf(cap, opacity_at(p.x - x, p.y - y, batch.conic[j], p.z));
                if (a < cutoff) continue;
                const float next = t * (1.f - a);
                if (next <= 1.e-4f) {
                    done = true;
                    break;
                }
                // Tukey weight on axial depth. Even a rejected foreground
                // surface consumes transmittance and occludes deeper splats.
                const float z = batch.feature[j].w;
                const float residual = (d - z) * inv_tol;
                const float q = 1.f - residual * residual;
                if (measure_confidence) {
                    // One minus the clipped second moment around the observed
                    // surface. Far tails cannot dominate the estimate. An
                    // inconsistent occluder still consumes transmittance.
                    if (z > 0.f)
                        supported += t * a * fmaxf(0.f, 1.f - 0.25f * residual * residual);
                } else if (z > 0.f && q > 0.f) {
                    atomicAdd(&votes[j * patches + patch], reliability * t * a * q * q);
                }
                t = next;
            }
        }
        __syncthreads();
        if (measure_confidence) {
            base += count;
            continue;
        }
        // One warp per splat, two channels per lane. Flush once per tile
        // instead of making 64 global atomic updates per contributing pixel.
        const int c = lane % 32;
        for (int j = lane / 32; j < count; j += threads / 32) {
            float total = 0.f, lo = 0.f, hi = 0.f;
            for (int k = 0; k < patches; ++k) {
                const float vote = votes[j * patches + k];
                if (vote == 0.f) continue;
                const int cell = (row + k / cols) * gw + col + k % cols;
                const float u = grid[cell * channels + c];
                const float v = grid[cell * channels + c + 32];
                if (!__all_sync(mask, isfinite(u) && isfinite(v))) continue;
                if (!__any_sync(mask, u != 0.f || v != 0.f)) continue;
                if (c == 0 && labels)
                    vote_region(batch.id[j], labels[cell], vote, groups, scores);
                lo += vote * u;
                hi += vote * v;
                total += vote;
            }
            if (total > 0.f) {
                const int g = batch.id[j];
                if (c == 0) atomicAdd(weights + g, total);
                atomicAdd(sums + g * channels + c, lo);
                atomicAdd(sums + g * channels + c + 32, hi);
            }
        }
        base += count;
    }
    if (measure_confidence && x < w && y < h)
        confidence[y * w + x] = fminf(1.f, supported / fmaxf(1.f - t, cutoff));
}

std::vector<Tensor> feature_evidence(int64_t h, int64_t w, const Tensor &ids, const Tensor &bins,
                             const Tensor &xy, const Tensor &z, const Tensor &conics,
                             const Tensor &opacity, const Tensor &depth, const Tensor &grid,
                             const Tensor &labels, bool use_confidence) {
    check(z, xy, at::kFloat);
    check(depth, xy, at::kFloat);
    check(grid, xy, at::kFloat);
    TORCH_CHECK(z.numel() == xy.size(0) && z.numel() <= INT_MAX / channels,
                "Expected one axial depth per Gaussian");
    TORCH_CHECK(depth.dim() == 2 && depth.size(0) == h && depth.size(1) == w,
                "Expected HxW observation depth");
    TORCH_CHECK(grid.dim() == 3 && grid.size(2) == channels && grid.numel() <= INT_MAX &&
                grid.size(0) > 0 && grid.size(0) <= h && grid.size(1) > 0 && grid.size(1) <= w,
                "Expected a nonempty HgxWgx64 feature grid within the image");
    c10::cuda::CUDAGuard guard(xy.device());
    // Reuse the tracking scene's float4 layout and sorted batch loader.
    auto rgbz = z.view({-1, 1}).expand({-1, 4}).contiguous();
    auto s = scene(h, w, ids, bins, xy, conics, rgbz, opacity);
    auto sums = at::zeros({s.points, channels}, xy.options());
    auto weights = at::zeros({s.points}, xy.options());
    const bool use_regions = labels.defined() && labels.numel() > 0;
    Tensor groups, scores;
    if (use_regions) {
        check(labels, xy, at::kInt);
        TORCH_CHECK(labels.dim() == 2 && labels.size(0) == grid.size(0) &&
                    labels.size(1) == grid.size(1), "Expected one label per feature patch");
        groups = at::full({s.points, region_slots}, -1, labels.options());
        scores = at::zeros({s.points, region_slots}, xy.options());
    }
    if (s.points && s.intersections) {
        const dim3 tiles((w + side - 1) / side, (h + side - 1) / side);
        Tensor confidence;
        if (use_confidence) {
            // Empty tiles contain no features and are skipped by both passes.
            confidence = at::empty_like(depth);
            accumulate_features<true><<<tiles, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
                s, h, w, depth.data_ptr<float>(), grid.size(0), grid.size(1), nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, confidence.data_ptr<float>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        accumulate_features<false><<<tiles, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            s, h, w, depth.data_ptr<float>(), grid.size(0), grid.size(1), grid.data_ptr<float>(),
            sums.data_ptr<float>(), weights.data_ptr<float>(),
            use_regions ? labels.data_ptr<int>() : nullptr,
            use_regions ? groups.data_ptr<int>() : nullptr,
            use_regions ? scores.data_ptr<float>() : nullptr,
            use_confidence ? confidence.data_ptr<float>() : nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (use_regions) return {sums, weights, groups, scores};
    return {sums, weights};
}

template<bool subtiles, bool mapping, bool surface=false, bool absgrad=false>
std::vector<Tensor> backward(
    const Tensor &ids, const Tensor &bins, const Tensor &xy, const Tensor &conics,
    const Tensor &features, const Tensor &opacity, const Tensor &trans, const Tensor &last,
    Tensor grad_image, Tensor grad_alpha, const Tensor &slopes=Tensor(), Tensor grad_second=Tensor()
) {
    TORCH_CHECK(trans.dim() == 2, "Expected HxW transmittance");
    const auto h = trans.size(0), w = trans.size(1);
    auto s = scene(h, w, ids, bins, xy, conics, features, opacity);
    c10::cuda::CUDAGuard guard(xy.device());
    grad_image = grad_image.contiguous();
    grad_alpha = grad_alpha.contiguous();
    check(trans, xy, at::kFloat);
    check(last, xy, at::kInt);
    check(grad_image, xy, at::kFloat, 16);
    check(grad_alpha, xy, at::kFloat);
    TORCH_CHECK(last.sizes() == trans.sizes() && grad_alpha.sizes() == trans.sizes() &&
                grad_image.dim() == 3 && grad_image.size(0) == h &&
                grad_image.size(1) == w && grad_image.size(2) == 4,
                "Invalid tracking output gradients");
    auto dxy = at::zeros_like(xy);
    auto dc = at::zeros_like(conics);
    auto df = at::zeros_like(features);
    auto dop = mapping ? at::zeros_like(opacity) : Tensor();
    const dim3 grid((w + side - 1) / side, (h + side - 1) / side);
    auto ds = surface ? at::zeros_like(xy) : Tensor();
    auto detail = absgrad ? at::zeros({s.points}, xy.options()) : Tensor();
    if (surface && grad_second.numel()) {
        grad_second = grad_second.contiguous();
        check(grad_second,xy,at::kFloat);
        TORCH_CHECK(grad_second.sizes() == trans.sizes(), "Expected HxW second moment gradient");
    }
    composite_vjp<subtiles,mapping,surface,absgrad><<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        s, h, w, trans.data_ptr<float>(), last.data_ptr<int>(),
        reinterpret_cast<const float4 *>(grad_image.data_ptr<float>()), grad_alpha.data_ptr<float>(),
        reinterpret_cast<float2 *>(dxy.data_ptr<float>()),
        reinterpret_cast<float3 *>(dc.data_ptr<float>()),
        reinterpret_cast<float4 *>(df.data_ptr<float>()),
        mapping ? dop.data_ptr<float>() : nullptr,
        surface ? slope_data(slopes,xy) : nullptr,
        surface ? reinterpret_cast<float2 *>(ds.data_ptr<float>()) : nullptr,
        surface && grad_second.numel() ? grad_second.data_ptr<float>() : nullptr,
        absgrad ? detail.data_ptr<float>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (absgrad && surface) return {dxy, dc, df, dop, ds, detail};
    if (absgrad) return {dxy, dc, df, dop, detail};
    if (surface) return {dxy, dc, df, dop, ds};
    if (mapping) return {dxy, dc, df, dop};
    return {dxy, dc, df};
}

template<bool subtiles, bool mapping, bool absgrad=false>
std::vector<Tensor> standard_backward(
    const Tensor &ids, const Tensor &bins, const Tensor &xy, const Tensor &conics,
    const Tensor &features, const Tensor &opacity, const Tensor &trans, const Tensor &last,
    const Tensor &grad_image, const Tensor &grad_alpha
) {
    return backward<subtiles,mapping,false,absgrad>(
        ids,bins,xy,conics,features,opacity,trans,last,grad_image,grad_alpha);
}

// q = normalize([1, delta[:3]/2]). The map's quaternions are unit wxyz.
__global__ void transform_pose(int n, const float3 *means, const float4 *quats,
                               const float *d, float3 *xyz, float4 *rotated) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= n) return;
    const float x = 0.5f * d[0], y = 0.5f * d[1], z = 0.5f * d[2];
    const float s = rsqrtf(1.f + x*x + y*y + z*z);
    const float3 p = means[i];
    const float3 t = {y*p.z - z*p.y, z*p.x - x*p.z, x*p.y - y*p.x};
    const float k = 2.f * s * s;
    // R p = p + 2 s^2 (a x p + a x (a x p)), a = (x,y,z).
    xyz[i] = {p.x + k*(t.x + y*t.z - z*t.y) + d[3],
              p.y + k*(t.y + z*t.x - x*t.z) + d[4],
              p.z + k*(t.z + x*t.y - y*t.x) + d[5]};
    const float4 b = quats[i];
    rotated[i] = {s*(b.x - x*b.y - y*b.z - z*b.w),
                  s*(b.y + x*b.x + y*b.w - z*b.z),
                  s*(b.z + y*b.x + z*b.y - x*b.w),
                  s*(b.w + z*b.x + x*b.z - y*b.y)};
}

__global__ void transform_pose_vjp(int n, const float3 *xyz, const float4 *rotated,
                                   const float *d, const float3 *gxyz, const float4 *grot,
                                   float *partials) {
    constexpr int warps = threads / 32;
    __shared__ float sums[6][warps];
    const int i = blockIdx.x * threads + threadIdx.x;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float v[6] = {};
    if (i < n) {
        const float3 r = xyz[i], g = gxyz[i];
        const float3 p = {r.x - d[3], r.y - d[4], r.z - d[5]};
        const float4 q = rotated[i], h = grot[i];
        // Left rotation derivative p x g + (w h_u - h_w u + u x h_u)/2.
        v[0] = p.y*g.z - p.z*g.y + 0.5f*(q.x*h.y - h.x*q.y + q.z*h.w - q.w*h.z);
        v[1] = p.z*g.x - p.x*g.z + 0.5f*(q.x*h.z - h.x*q.z + q.w*h.y - q.y*h.w);
        v[2] = p.x*g.y - p.y*g.x + 0.5f*(q.x*h.w - h.x*q.w + q.y*h.z - q.z*h.y);
        v[3] = g.x;
        v[4] = g.y;
        v[5] = g.z;
    }
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const float sum = warp_sum(v[j]);
        if (lane == 0) sums[j][warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int j = 0; j < 6; ++j)
            v[j] = warp_sum(lane < warps ? sums[j][lane] : 0.f);
        if (lane == 0) {
            // Convert the block's rotation gradient T to (T + T x a)/(1 + a.a).
            const float x = 0.5f*d[0], y = 0.5f*d[1], z = 0.5f*d[2];
            const float k = 1.f / (1.f + x*x + y*y + z*z);
            float *out = partials + blockIdx.x * 6;
            out[0] = k*(v[0] + v[1]*z - v[2]*y);
            out[1] = k*(v[1] + v[2]*x - v[0]*z);
            out[2] = k*(v[2] + v[0]*y - v[1]*x);
            out[3] = v[3];
            out[4] = v[4];
            out[5] = v[5];
        }
    }
}

int check_pose(const Tensor &xyz, const Tensor &quats, const Tensor &delta) {
    check(xyz, xyz, at::kFloat);
    check(quats, xyz, at::kFloat, 16);
    check(delta, xyz, at::kFloat);
    TORCH_CHECK(xyz.dim() == 2 && xyz.size(1) == 3 && xyz.size(0) <= INT_MAX &&
                quats.dim() == 2 && quats.size(1) == 4 && quats.size(0) == xyz.size(0) &&
                delta.dim() == 1 && delta.size(0) == 6, "Expected Nx3 means, Nx4 quaternions and 6D delta");
    return static_cast<int>(xyz.size(0));
}

std::vector<Tensor> pose_forward(const Tensor &means, const Tensor &quats, const Tensor &delta) {
    const int n = check_pose(means, quats, delta);
    c10::cuda::CUDAGuard guard(means.device());
    auto xyz = at::empty_like(means);
    auto rotated = at::empty_like(quats);
    if (n) {
        transform_pose<<<1 + (n - 1) / threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            n, reinterpret_cast<const float3 *>(means.data_ptr<float>()),
            reinterpret_cast<const float4 *>(quats.data_ptr<float>()), delta.data_ptr<float>(),
            reinterpret_cast<float3 *>(xyz.data_ptr<float>()),
            reinterpret_cast<float4 *>(rotated.data_ptr<float>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {xyz, rotated};
}

Tensor pose_backward(const Tensor &xyz, const Tensor &rotated, const Tensor &delta,
                     Tensor grad_xyz, Tensor grad_rotated) {
    const int n = check_pose(xyz, rotated, delta);
    c10::cuda::CUDAGuard guard(xyz.device());
    grad_xyz = grad_xyz.contiguous();
    grad_rotated = grad_rotated.contiguous();
    check(grad_xyz, xyz, at::kFloat);
    check(grad_rotated, xyz, at::kFloat, 16);
    TORCH_CHECK(grad_xyz.sizes() == xyz.sizes() && grad_rotated.sizes() == rotated.sizes(),
                "Invalid pose output gradients");
    if (!n) return at::zeros_like(delta);
    const int blocks = 1 + (n - 1) / threads;
    auto partials = at::empty({blocks, 6}, xyz.options());
    transform_pose_vjp<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        n, reinterpret_cast<const float3 *>(xyz.data_ptr<float>()),
        reinterpret_cast<const float4 *>(rotated.data_ptr<float>()), delta.data_ptr<float>(),
        reinterpret_cast<const float3 *>(grad_xyz.data_ptr<float>()),
        reinterpret_cast<const float4 *>(grad_rotated.data_ptr<float>()), partials.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return partials.sum(0);
}
// Adjoint of perspective projection for a rigidly moving Gaussian. W is the
// fixed world-to-camera basis. The input covariance is in world coordinates.
__device__ float dot3(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
__device__ float3 cross3(float3 a, float3 b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
__device__ float3 combine(float a, float3 x, float b, float3 y) {
    return {a*x.x+b*y.x, a*x.y+b*y.y, a*x.z+b*y.z};
}
__device__ float3 covariance(const float *c, float3 x) {
    return {c[0]*x.x+c[1]*x.y+c[2]*x.z, c[1]*x.x+c[3]*x.y+c[4]*x.z,
            c[2]*x.x+c[4]*x.y+c[5]*x.z};
}

__global__ void project_twist(int n, const float3 *points, const float *cov, const int *radii,
    const float3 *conic, const float *view, const float *delta, float fx, float fy,
    float limx, float limy, const float2 *gxy, const float *gz, const float3 *gq,
    float *out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n || radii[i] <= 0) return;
    const float3 u = {view[0],view[1],view[2]}, v = {view[4],view[5],view[6]};
    const float3 w = {view[8],view[9],view[10]}, p = points[i];
    const float x = dot3(p,u), y = dot3(p,v), z = dot3(p,w);
    const float rx = x/z, ry = y/z;
    const float sx = fminf(limx,fmaxf(-limx,rx)), sy = fminf(limy,fmaxf(-limy,ry));
    const float3 j0 = combine(fx/z,u,-fx*sx/z,w), j1 = combine(fy/z,v,-fy*sy/z,w);

    // Q = (J C J^T + 0.3 I)^-1. The packed off-diagonal appears twice.
    const float3 q = conic[i], g = gq[i];
    const float a = -(q.x*q.x*g.x + q.x*q.y*g.y + q.y*q.y*g.z);
    const float b = -(q.x*q.y*g.x + 0.5f*(q.x*q.z+q.y*q.y)*g.y + q.y*q.z*g.z);
    const float c = -(q.y*q.y*g.x + q.y*q.z*g.y + q.z*q.z*g.z);
    const float3 h0 = covariance(cov+6*i, j0), h1 = covariance(cov+6*i, j1);
    const float3 d0 = combine(2*a,h0,2*b,h1), d1 = combine(2*b,h0,2*c,h1);

    // Differentiate the clamped slopes only inside their limits. The 1/Z
    // factor in each row of J remains active even outside those limits.
    const float dx = fabsf(rx) < limx ? -fx*dot3(d0,w)/(z*z) : 0.f;
    const float dy = fabsf(ry) < limy ? -fy*dot3(d1,w)/(z*z) : 0.f;
    const float inv = 1.f/(z+1e-6f);
    const float mx = fx*gxy[i].x*inv, my = fy*gxy[i].y*inv;
    const float dz = gz[i] - inv*(x*mx+y*my) - dx*rx - dy*ry
                     - (dot3(d0,j0)+dot3(d1,j1))/z;
    const float3 trans = combine(1.f,combine(mx+dx,u,my+dy,v),dz,w);

    // A left rotation changes both the center and covariance axes.
    const float3 center = {p.x-delta[3],p.y-delta[4],p.z-delta[5]};
    float3 torque = combine(1.f,cross3(center,trans),1.f,
        combine(1.f,cross3(d0,j0),1.f,cross3(d1,j1)));
    const float3 half = {delta[0]*.5f, delta[1]*.5f, delta[2]*.5f};
    const float k = 1.f/(1.f+dot3(half,half));
    const float3 rot = combine(k,torque,k,cross3(torque,half));
    float *dst = out+6*i;
    dst[0]=rot.x; dst[1]=rot.y; dst[2]=rot.z;
    dst[3]=trans.x; dst[4]=trans.y; dst[5]=trans.z;
}

Tensor projection_backward(const Tensor &xyz, const Tensor &cov, const Tensor &radii,
    const Tensor &conic, const Tensor &view, const Tensor &delta, float fx, float fy,
    int h, int w, Tensor gxy, Tensor gz, Tensor gq) {
    c10::cuda::CUDAGuard guard(xyz.device());
    gxy=gxy.contiguous(); gz=gz.contiguous(); gq=gq.contiguous();
    check(xyz,xyz,at::kFloat); check(cov,xyz,at::kFloat); check(radii,xyz,at::kInt);
    check(conic,xyz,at::kFloat); check(view,xyz,at::kFloat); check(delta,xyz,at::kFloat);
    check(gxy,xyz,at::kFloat,8); check(gz,xyz,at::kFloat); check(gq,xyz,at::kFloat);
    const auto n = xyz.size(0);
    TORCH_CHECK(n > 0 && n <= INT_MAX/6 && xyz.numel()==3*n && cov.numel()==6*n &&
        radii.numel()==n && conic.numel()==3*n && view.numel()==12 && delta.numel()==6 &&
        gxy.numel()==2*n && gz.numel()==n && gq.numel()==3*n && fx>0 && fy>0 && h>0 && w>0,
        "Invalid projection gradient inputs");
    auto partials = at::zeros({n,6},xyz.options());
    project_twist<<<(n+threads-1)/threads,threads,0,c10::cuda::getCurrentCUDAStream()>>>(
        n,reinterpret_cast<const float3 *>(xyz.data_ptr<float>()),cov.data_ptr<float>(),
        radii.data_ptr<int>(),reinterpret_cast<const float3 *>(conic.data_ptr<float>()),
        view.data_ptr<float>(),delta.data_ptr<float>(),fx,fy,.65f*w/fx,.65f*h/fy,
        reinterpret_cast<const float2 *>(gxy.data_ptr<float>()),gz.data_ptr<float>(),
        reinterpret_cast<const float3 *>(gq.data_ptr<float>()),partials.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return partials.sum(0);
}

// Each pixel contributes to two independent L1 losses. Save both image
// adjoints during this pass so autograd need only apply the upstream weights.
__global__ void normalized_rgbd(int n, const float *image, const float *alpha,
        const float *exposure, const float *rgb, const bool *lit, const float *depth,
        const bool *valid, float min_alpha, float *grad, float *ga, float *partials) {
    constexpr int warps = threads / 32;
    __shared__ float sums[4][warps];
    const int i = blockIdx.x * threads + threadIdx.x;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float v[4] = {}; // photo, geometry, log gain gradient, bias gradient
    if (i < n) {
        const float gain = exposure ? expf(exposure[0]) : 1.f;
        const float bias = exposure ? exposure[1] : 0.f;
        const float photo = lit[i] ? .9f / (3*n) : 0.f;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            // Match the separate PyTorch multiply and add at the L1 cusp.
            const float color = __fmul_rn(gain, image[4*i+j]);
            const float r = color + bias - rgb[3*i+j];
            const float d = photo * ((r > 0) - (r < 0));
            v[0] += photo * fabsf(r);
            v[2] += d * color;
            v[3] += d;
            grad[4*i+j] = gain * d;
        }
        float dz = 0.f, da = 0.f;
        if (valid[i] && alpha[i] >= min_alpha) {
            const float z = __fdiv_rn(image[4*i+3], alpha[i]);
            const float r = z - depth[i];
            v[1] = (.1f / n) * fabsf(r);
            dz = (.1f / n) * ((r > 0) - (r < 0)) / alpha[i];
            da = -dz * z;
        }
        grad[4*i+3] = dz;
        ga[i] = da;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sum = warp_sum(v[j]);
        if (lane == 0) sums[j][warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sum = warp_sum(lane < warps ? sums[j][lane] : 0.f);
            if (lane == 0) partials[4*blockIdx.x+j] = sum;
        }
    }
}

std::vector<Tensor> normalized_loss(const Tensor &image, const Tensor &alpha,
        const Tensor &exposure, const Tensor &rgb, const Tensor &lit,
        const Tensor &depth, const Tensor &valid, float min_alpha) {
    check(image, image, at::kFloat);
    check(alpha, image, at::kFloat);
    check(exposure, image, at::kFloat);
    check(rgb, image, at::kFloat);
    check(lit, image, at::kBool, 1);
    check(depth, image, at::kFloat);
    check(valid, image, at::kBool, 1);
    TORCH_CHECK(alpha.dim() == 2 && alpha.numel() > 0 && alpha.numel() <= INT_MAX / 4 &&
                min_alpha > 0 && min_alpha <= 1, "Invalid coverage tensor or threshold");
    const int n = alpha.numel();
    TORCH_CHECK(image.numel() == 4*n && rgb.numel() == 3*n && lit.numel() == n &&
                depth.numel() == n && valid.numel() == n &&
                (exposure.numel() == 0 || exposure.numel() == 2), "Invalid RGB-D loss inputs");
    c10::cuda::CUDAGuard guard(image.device());
    const int blocks = (n+threads-1)/threads;
    Tensor grad = at::empty_like(image), ga = at::empty_like(alpha);
    Tensor partials = at::empty({blocks, 4}, image.options());
    normalized_rgbd<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        n, image.data_ptr<float>(), alpha.data_ptr<float>(),
        exposure.numel() ? exposure.data_ptr<float>() : nullptr, rgb.data_ptr<float>(),
        lit.data_ptr<bool>(), depth.data_ptr<float>(), valid.data_ptr<bool>(), min_alpha,
        grad.data_ptr<float>(), ga.data_ptr<float>(), partials.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {partials.sum(0), grad, ga};
}

#include "color_solve.cuh"
#include "detail.cuh"
#include "ray_distortion.cuh"
#include "ssim_loss.cuh"

template<bool subtiles>
void bind_raster(pybind11::module_ &m) {
    m.def("evidence", [](int64_t h,int64_t w,const Tensor &ids,const Tensor &bins,
          const Tensor &xy,const Tensor &conics,const Tensor &features,const Tensor &opacity) {
        return forward<subtiles>(h,w,ids,bins,xy,conics,features,opacity,false,true);
    });
    m.def("forward", [](int64_t h,int64_t w,const Tensor &ids,const Tensor &bins,
          const Tensor &xy,const Tensor &conics,const Tensor &features,const Tensor &opacity) {
        return forward<subtiles>(h,w,ids,bins,xy,conics,features,opacity,false);
    });
    m.def("visibility", [](int64_t h,int64_t w,const Tensor &ids,const Tensor &bins,
          const Tensor &xy,const Tensor &conics,const Tensor &features,const Tensor &opacity) {
        return forward<subtiles>(h,w,ids,bins,xy,conics,features,opacity,true)[0];
    });
    m.def("surface_forward", [](int64_t h,int64_t w,const Tensor &ids,const Tensor &bins,
          const Tensor &xy,const Tensor &conics,const Tensor &features,const Tensor &opacity,
          const Tensor &slopes,bool moments) {
        return forward<subtiles>(h,w,ids,bins,xy,conics,features,opacity,false,false,slopes,moments);
    });
    m.def("surface_backward", &backward<subtiles,true,true>);
    m.def("backward", &standard_backward<subtiles,false>);
    m.def("mapping_backward", &standard_backward<subtiles,true>);
    m.def("mapping_abs_backward", &standard_backward<subtiles,true,true>);
    m.def("surface_abs_backward", &backward<subtiles,true,true,true>);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("color_equations", &color_equations);
    m.def("detail_pixels", &detail_pixels);
    m.def("ray_distortion", &ray_distortion);
    m.def("ssim_loss", &ssim_loss);
    m.def("normalized_loss", &normalized_loss);
    m.def("filtered_intersections", &filtered_intersections);
    bind_raster<false>(m);
    auto tiled = m.def_submodule("subtiles");
    bind_raster<true>(tiled);
    m.def("features", [](int64_t h, int64_t w, const Tensor &ids, const Tensor &bins,
          const Tensor &xy, const Tensor &z, const Tensor &conics, const Tensor &opacity,
          const Tensor &depth, const Tensor &grid) {
        return feature_evidence(h,w,ids,bins,xy,z,conics,opacity,depth,grid,Tensor(),false);
    });
    m.def("feature_evidence", &feature_evidence);
    m.def("projection_backward", &projection_backward);
    m.def("pose_forward", &pose_forward);
    m.def("pose_backward", &pose_backward);
}
