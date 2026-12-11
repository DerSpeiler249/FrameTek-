# Third-party notices

This repository does not bundle third-party source code or binaries. It depends on, or follows the published design of:

- **Windows SDK, C++/WinRT, Direct3D 11, DXGI** (Microsoft): used through the Windows SDK headers and libraries.
- **OpenVINO** (Intel, Apache License 2.0): optional run-time dependency for `--npu`; installed separately by the user.
  OpenVINO is a trademark of Intel Corporation.
- **Contrast Adaptive Sharpening**: the sharpening shader follows the algorithm published by AMD in FidelityFX CAS
  (MIT License). If you copy code from AMD's repository, keep its copyright and license notice.
- **ONNX** (Apache License 2.0) and optionally **PyTorch**: only used by the helper scripts in `tools/` and `bench/`,
  installed with pip by the user.

If you add a dependency (for example a GUI library), list it here with its license.
