
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cpu.h"
#include "net.h"

namespace {
bool write_tensor(const ncnn::Mat& tensor)
{
    if (tensor.dims != 3 || tensor.elemsize != sizeof(float) || tensor.elempack != 1)
        return false;
    for (int channel = 0; channel < tensor.c; ++channel)
    {
        const float* data = tensor.channel(channel);
        const size_t size = size_t(tensor.w) * tensor.h;
        if (std::fwrite(data, sizeof(float), size, stdout) != size)
            return false;
    }
    return true;
}
}

int main(int argc, char** argv)
{
    if (argc == 2)
    {
        std::printf("ncnn %s, x86 AVX2=%d, F16C=%d, AVX512 FP16=%d\n",
                    NCNN_VERSION_STRING, ncnn::cpu_support_x86_avx2(),
                    ncnn::cpu_support_x86_f16c(), ncnn::cpu_support_x86_avx512_fp16());
        return 0;
    }
    if (argc != 4 && argc != 5)
    {
        std::fprintf(stderr, "Usage: yqm_ncnn_bridge model.param model.bin input_size\n");
        return 1;
    }
    const int input_size = std::atoi(argv[3]);
    if (input_size != 640 && input_size != 800)
        return 1;
    ncnn::UnlockedPoolAllocator blob_allocator;
    ncnn::PoolAllocator workspace_allocator;
    ncnn::Net model;
    model.opt.num_threads = 4;
    model.opt.lightmode = true;
    model.opt.use_vulkan_compute = false;
    model.opt.blob_allocator = &blob_allocator;
    model.opt.workspace_allocator = &workspace_allocator;
    if (model.load_param(argv[1]) != 0 || model.load_model(argv[2]) != 0)
        return 2;

    if (argc == 5)
    {
        ncnn::Mat input(input_size, input_size, 3);
        input.fill(114.f / 255.f);
        ncnn::Extractor extractor = model.create_extractor();
        ncnn::Mat before_attention_reshape;
        if (extractor.input("in0", input) != 0
            || extractor.extract(argv[4], before_attention_reshape) != 0)
            return 12;
        std::printf("%d %d %d\n", before_attention_reshape.w,
                    before_attention_reshape.h, before_attention_reshape.c);
        return 0;
    }

    // Each request starts with bitmap width and height followed by RGBA8888 bytes.
    // Each response carries resized dimensions, normalized CHW, and three HWC heads.
    std::uint32_t size[2];
    while (std::fread(size, sizeof(size[0]), 2, stdin) == 2)
    {
        const int original_width = int(size[0]);
        const int original_height = int(size[1]);
        if (original_width <= 0 || original_height <= 0)
            return 3;
        std::vector<unsigned char> rgba(size_t(original_width) * original_height * 4);
        if (std::fread(rgba.data(), 1, rgba.size(), stdin) != rgba.size())
            return 4;

        const bool landscape = original_width > original_height;
        const int longest = landscape ? original_width : original_height;
        const float scale = float(input_size) / longest;
        const int width = landscape ? input_size : int(original_width * scale);
        const int height = landscape ? int(original_height * scale) : input_size;
        if (width <= 0 || height <= 0)
            return 5;
        ncnn::Mat pixels = ncnn::Mat::from_pixels_resize(
            rgba.data(), ncnn::Mat::PIXEL_RGBA2RGB,
            original_width, original_height, width, height);
        ncnn::Mat input;
        const int wpad = input_size - width;
        const int hpad = input_size - height;
        ncnn::copy_make_border(pixels, input, hpad / 2, hpad - hpad / 2,
                               wpad / 2, wpad - wpad / 2, ncnn::BORDER_CONSTANT, 114.f);
        const float norms[] = {1.f / 255.f, 1.f / 255.f, 1.f / 255.f};
        input.substract_mean_normalize(nullptr, norms);

        ncnn::Extractor extractor = model.create_extractor();
        if (extractor.input("in0", input) != 0)
            return 6;
        const char* names[] = {"out0", "out1", "out2"};
        const int strides[] = {8, 16, 32};
        ncnn::Mat outputs[3];
        for (int i = 0; i < 3; ++i)
        {
            const auto grid = input_size / strides[i];
            if (extractor.extract(names[i], outputs[i]) != 0
                || outputs[i].c != grid || outputs[i].h != grid || outputs[i].w != 65)
            {
                std::fprintf(stderr, "Failed to extract %s as %d x %d x 65\n", names[i], grid, grid);
                return 7;
            }
        }
        const std::uint32_t resized[] = {std::uint32_t(width), std::uint32_t(height)};
        if (std::fwrite(resized, sizeof(resized[0]), 2, stdout) != 2 || !write_tensor(input))
            return 8;
        for (const ncnn::Mat& output : outputs)
        {
            if (!write_tensor(output))
                return 9;
        }
        if (std::fflush(stdout) != 0)
            return 10;
    }
    return std::feof(stdin) ? 0 : 11;
}
