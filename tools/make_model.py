"""Builds models/detail_mask.onnx, a placeholder "where is sharpening welcome" model.

Input  "luma" : float32 [1,1,144,256], 0..1 luma of the captured frame (downscaled)
Output "mask" : float32 [1,1,144,256], 0..1; 1 = real edge/detail (sharpen fully),
                0 = flat or smooth region (sharpen less, avoids amplifying banding/noise)

It is built from fixed convolutions (Sobel -> |gx|+|gy| -> gain -> 5x5 blur -> clip), so no
training or dataset is involved. It exists to prove the whole NPU pipeline end to end. To get
real NPU value, replace models/detail_mask.onnx with a trained network that has the same
input/output shapes (see README.md).

    pip install onnx numpy
    python tools/make_model.py
"""
import os
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

H, W = 144, 256
GAIN = 6.0

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32) / 4.0
sobel_y = sobel_x.T.copy()
blur = np.full((5, 5), 1.0 / 25.0, np.float32)

def conv_w(name, k):
    return numpy_helper.from_array(k.reshape(1, 1, *k.shape), name)

inits = [
    conv_w("wx", sobel_x), conv_w("wy", sobel_y), conv_w("wb", blur),
    numpy_helper.from_array(np.array(GAIN, np.float32), "gain"),
    numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
    numpy_helper.from_array(np.array(1.0, np.float32), "one"),
]

nodes = [
    helper.make_node("Conv", ["luma", "wx"], ["gx"], pads=[1, 1, 1, 1]),
    helper.make_node("Conv", ["luma", "wy"], ["gy"], pads=[1, 1, 1, 1]),
    helper.make_node("Abs", ["gx"], ["ax"]),
    helper.make_node("Abs", ["gy"], ["ay"]),
    helper.make_node("Add", ["ax", "ay"], ["mag"]),
    helper.make_node("Mul", ["mag", "gain"], ["boosted"]),
    helper.make_node("Conv", ["boosted", "wb"], ["smooth"], pads=[2, 2, 2, 2]),
    helper.make_node("Clip", ["smooth", "zero", "one"], ["mask"]),
]

graph = helper.make_graph(
    nodes, "detail_mask",
    [helper.make_tensor_value_info("luma", TensorProto.FLOAT, [1, 1, H, W])],
    [helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, H, W])],
    initializer=inits,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 8
onnx.checker.check_model(model)

out = os.path.join(os.path.dirname(__file__), "..", "models", "detail_mask.onnx")
os.makedirs(os.path.dirname(out), exist_ok=True)
onnx.save(model, out)
print("wrote", os.path.abspath(out))
