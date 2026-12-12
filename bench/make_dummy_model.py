"""Export small mask-predictor CNNs (static shape) for the NPU benchmark.

pip install torch onnx
python make_dummy_model.py            # writes mask_tiny/small/medium.onnx
Input : 1 x 7 x H x W  (prev RGB, curr RGB, warp-error)   Output: 1 x 1 x H x W (reliability 0..1)
These are UNTRAINED: they exist only to measure latency for a given size/op mix.
"""
import torch, torch.nn as nn

H, W = 144, 256

def make(ch, blocks):
    layers = [nn.Conv2d(7, ch, 3, padding=1), nn.ReLU()]
    for _ in range(blocks):
        layers += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU()]
    layers += [nn.Conv2d(ch, 1, 3, padding=1), nn.Sigmoid()]
    return nn.Sequential(*layers).eval()

for name, ch, blocks in [("tiny", 8, 2), ("small", 16, 4), ("medium", 32, 6)]:
    m = make(ch, blocks)
    x = torch.randn(1, 7, H, W)
    torch.onnx.export(m, x, f"mask_{name}.onnx", opset_version=17,
                      input_names=["x"], output_names=["mask"])
    macs = sum(p.numel() for p in m.parameters() if p.dim() == 4) * H * W
    print(f"mask_{name}.onnx  ~{macs/1e9:.2f} GMACs")
