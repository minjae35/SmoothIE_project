#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float edge(float ax, float ay, float bx, float by, float px, float py) {
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
}

__global__ void clear_buffers(int* depth, int* face, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        depth[index] = 0x7fffffff;
        face[index] = -1;
    }
}

__global__ void raster_depth(const float* __restrict__ triangles, int count, int height, int width, int* depth) {
    int triangle = blockIdx.x * blockDim.x + threadIdx.x;
    if (triangle >= count) {
        return;
    }
    const float* point = triangles + triangle * 9;
    float x0 = point[0], y0 = point[1], z0 = point[2];
    float x1 = point[3], y1 = point[4], z1 = point[5];
    float x2 = point[6], y2 = point[7], z2 = point[8];
    float area = edge(x0, y0, x1, y1, x2, y2);
    if (fabsf(area) < 1e-8f) {
        return;
    }
    int min_x = max(0, (int)floorf(fminf(x0, fminf(x1, x2))));
    int max_x = min(width - 1, (int)ceilf(fmaxf(x0, fmaxf(x1, x2))));
    int min_y = max(0, (int)floorf(fminf(y0, fminf(y1, y2))));
    int max_y = min(height - 1, (int)ceilf(fmaxf(y0, fmaxf(y1, y2))));
    for (int y = min_y; y <= max_y; ++y) {
        for (int x = min_x; x <= max_x; ++x) {
            float px = x + 0.5f;
            float py = y + 0.5f;
            float w0 = edge(x1, y1, x2, y2, px, py) / area;
            float w1 = edge(x2, y2, x0, y0, px, py) / area;
            float w2 = 1.0f - w0 - w1;
            if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) {
                continue;
            }
            float z = w0 * z0 + w1 * z1 + w2 * z2;
            if (!(z > 0.0f)) {
                continue;
            }
            atomicMin(depth + y * width + x, __float_as_int(z));
        }
    }
}

__global__ void raster_bary(const float* __restrict__ triangles, int count, int height, int width, const int* depth, int* face, float* bary) {
    int triangle = blockIdx.x * blockDim.x + threadIdx.x;
    if (triangle >= count) {
        return;
    }
    const float* point = triangles + triangle * 9;
    float x0 = point[0], y0 = point[1], z0 = point[2];
    float x1 = point[3], y1 = point[4], z1 = point[5];
    float x2 = point[6], y2 = point[7], z2 = point[8];
    float area = edge(x0, y0, x1, y1, x2, y2);
    if (fabsf(area) < 1e-8f) {
        return;
    }
    int min_x = max(0, (int)floorf(fminf(x0, fminf(x1, x2))));
    int max_x = min(width - 1, (int)ceilf(fmaxf(x0, fmaxf(x1, x2))));
    int min_y = max(0, (int)floorf(fminf(y0, fminf(y1, y2))));
    int max_y = min(height - 1, (int)ceilf(fmaxf(y0, fmaxf(y1, y2))));
    for (int y = min_y; y <= max_y; ++y) {
        for (int x = min_x; x <= max_x; ++x) {
            float px = x + 0.5f;
            float py = y + 0.5f;
            float w0 = edge(x1, y1, x2, y2, px, py) / area;
            float w1 = edge(x2, y2, x0, y0, px, py) / area;
            float w2 = 1.0f - w0 - w1;
            if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) {
                continue;
            }
            float z = w0 * z0 + w1 * z1 + w2 * z2;
            int pixel = y * width + x;
            if (__float_as_int(z) == depth[pixel]) {
                face[pixel] = triangle;
                bary[pixel * 3 + 0] = w0;
                bary[pixel * 3 + 1] = w1;
                bary[pixel * 3 + 2] = w2;
            }
        }
    }
}

std::vector<torch::Tensor> rasterize(torch::Tensor triangles, int64_t height, int64_t width) {
    TORCH_CHECK(triangles.is_cuda(), "triangles must be CUDA");
    TORCH_CHECK(triangles.dtype() == torch::kFloat32, "triangles must be float32");
    TORCH_CHECK(triangles.dim() == 2 && triangles.size(1) == 9, "triangles must be [T,9]");
    auto options_i = torch::TensorOptions().device(triangles.device()).dtype(torch::kInt32);
    auto options_f = torch::TensorOptions().device(triangles.device()).dtype(torch::kFloat32);
    torch::Tensor depth = torch::empty({height, width}, options_i);
    torch::Tensor face = torch::empty({height, width}, options_i);
    torch::Tensor bary = torch::empty({height, width, 3}, options_f);
    int pixels = static_cast<int>(height * width);
    int threads = 256;
    clear_buffers<<<(pixels + threads - 1) / threads, threads>>>(depth.data_ptr<int>(), face.data_ptr<int>(), pixels);
    int count = static_cast<int>(triangles.size(0));
    if (count > 0) {
        int blocks = (count + threads - 1) / threads;
        raster_depth<<<blocks, threads>>>(triangles.data_ptr<float>(), count, height, width, depth.data_ptr<int>());
        raster_bary<<<blocks, threads>>>(triangles.data_ptr<float>(), count, height, width, depth.data_ptr<int>(), face.data_ptr<int>(), bary.data_ptr<float>());
    }
    return {depth, face, bary};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("rasterize", &rasterize, "z-buffer rasterize");
}
