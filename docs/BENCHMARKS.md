# NPU benchmarks

Measured with `bench/npu_bench` on an Intel Core Ultra 5 245K (Arc iGPU, AI Boost NPU), single-channel DDR5-5600,
OpenVINO 2025.4. The models are **untrained** 2x super-resolution test networks of three sizes (tiny, small, medium), used only to
measure speed; speed does not depend on trained weights. They are not part of this repository. Each row is 300
iterations.

| Model / input | Device | Inference mean | Total p95 (copy-in + infer + copy-out) | Sustained |
|---|---|---|---|---|
| tiny, 540x960 -> 1080x1920 | NPU | 40.8 ms | 54.5 ms | 25 /s |
| small, 540x960 -> 1080x1920 | NPU | 52.2 ms | 66.0 ms | 19.5 /s |
| medium, 540x960 -> 1080x1920 | NPU | 68.5 ms | 79.3 ms | 14.8 /s |
| small, 540x960 -> 1080x1920 | iGPU | 20.2 ms | 33.4 ms | 50 /s |
| tiny, 144x256 -> 288x512 | NPU | 2.0 ms | 3.3 ms | 514 /s |
| small, 144x256 -> 288x512 | NPU | 2.5 ms | 3.6 ms | 420 /s |

Takeaways: live super-resolution at 540p is far over a 60 fps budget on this NPU, while analysis at 256x144 costs a
few milliseconds. Copy-in/out here are plain memory copies; the real iGPU readback adds to them.

To reproduce, build `bench/` (needs OpenVINO) and run, for example:
`npu_bench.exe model.onnx NPU 144 256`.
