# npu_bench

Measures copy-in, inference and copy-out time of any static-shape ONNX/IR model with OpenVINO.

```bat
call "C:\Program Files (x86)\Intel\openvino_2025.4.0\setupvars.bat"
cmake -S . -B build -A x64
cmake --build build --config Release
build\Release\npu_bench.exe model.onnx NPU 144 256
```

Arguments: `model [device=NPU] [H=144] [W=256] [iters=300]`. `make_dummy_model.py` exports untrained mask-predictor
CNNs (`pip install torch onnx onnxscript`) for latency tests. Results from the development machine are in
[../docs/BENCHMARKS.md](../docs/BENCHMARKS.md).
