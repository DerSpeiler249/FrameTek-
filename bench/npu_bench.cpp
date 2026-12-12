// Usage: npu_bench model.onnx [device=NPU] [H=144] [W=256] [iters=300]
// Reports compile time and per-iteration timings for: copy-in, infer, copy-out, total.
// Copy-in/out are memcpy stand-ins for the iGPU readback/upload staging step;
// the real GPU<->RAM transfer cost must be measured in the main app.
#include <openvino/openvino.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
static void report(const char* name, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    printf("  %-9s mean %7.3f  p50 %7.3f  p95 %7.3f  max %7.3f ms\n", name, mean,
           v[v.size() / 2], v[size_t(v.size() * 0.95)], v.back());
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: npu_bench model.onnx [device] [H] [W] [iters]\n"); return 1; }
    std::string path = argv[1];
    std::string device = argc > 2 ? argv[2] : "NPU";
    int H = argc > 3 ? atoi(argv[3]) : 144;
    int W = argc > 4 ? atoi(argv[4]) : 256;
    int iters = argc > 5 ? atoi(argv[5]) : 300;

    try {
        ov::Core core;
        printf("Available devices:");
        for (auto& d : core.get_available_devices()) printf(" %s", d.c_str());
        printf("\n");

        auto model = core.read_model(path);
        auto inShape = model->input().get_partial_shape();
        printf("Model input %s -> static %dx%d\n", inShape.to_string().c_str(), H, W);
        // Keep batch/channels from the model, force static spatial size (NPU needs static shapes).
        ov::PartialShape ps = inShape;
        ps[0] = 1; ps[2] = H; ps[3] = W;
        model->reshape(ps);

        auto t0 = clk::now();
        auto compiled = core.compile_model(model, device,
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        printf("Compile on %s: %.1f ms (first-run cost; cache the blob in the real app)\n",
               device.c_str(), ms(t0, clk::now()));

        auto req = compiled.create_infer_request();
        ov::Tensor in = req.get_input_tensor();
        if (in.get_element_type() != ov::element::f32) { printf("Expected f32 input\n"); return 1; }

        std::vector<float> staging(in.get_size());
        std::mt19937 rng(1); std::uniform_real_distribution<float> u(0.f, 1.f);
        for (auto& f : staging) f = u(rng);
        std::vector<float> outBuf;

        for (int i = 0; i < 30; ++i) {   // warmup
            std::memcpy(in.data<float>(), staging.data(), in.get_byte_size());
            req.infer();
        }

        std::vector<double> tIn, tInf, tOut, tTot;
        for (int i = 0; i < iters; ++i) {
            auto a = clk::now();
            std::memcpy(in.data<float>(), staging.data(), in.get_byte_size());
            auto b = clk::now();
            req.infer();
            auto c = clk::now();
            ov::Tensor out = req.get_output_tensor();
            outBuf.resize(out.get_size());
            std::memcpy(outBuf.data(), out.data<float>(), out.get_byte_size());
            auto d = clk::now();
            tIn.push_back(ms(a, b)); tInf.push_back(ms(b, c));
            tOut.push_back(ms(c, d)); tTot.push_back(ms(a, d));
        }
        printf("Results (%d iters):\n", iters);
        report("copy-in", tIn); report("infer", tInf); report("copy-out", tOut); report("total", tTot);

        // Sustained rate: how many masks/sec can the NPU produce back-to-back?
        auto s = clk::now();
        for (int i = 0; i < iters; ++i) req.infer();
        double secs = ms(s, clk::now()) / 1000.0;
        printf("Sustained: %.1f inferences/sec\n", iters / secs);
    } catch (const std::exception& e) {
        printf("Error: %s\n", e.what());
        return 2;
    }
    return 0;
}
