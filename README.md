# Hybrid Upscaler

A lightweight Windows 11 overlay that moves upscaling, sharpening, frame pacing, and motion-compensated frame interpolation onto a **second GPU** (for example, the integrated GPU driving your monitor), leaving your primary GPU dedicated to rendering the game. An optional lightweight AI stage runs asynchronously on an **Intel NPU** via OpenVINO.

> **Status: Experimental (v0.1.0).** Developed and tested on an Intel Core Ultra 5 245K (Arc iGPU + AI Boost NPU) paired with a GTX 1650. Other hardware configurations are untested. Please review [Limitations](#limitations) before filing an issue.

---

## Features

* **Window Capture:** Captures any windowed or borderless game window using Windows Graphics Capture.
* **Dual-GPU Offloading:** Executes Direct3D 11 compute shaders on a chosen adapter (by default, the GPU driving the game's display) across any GPU vendor.
* **Spatial Upscaling & Sharpening:** Supports **Lanczos2**, **Lanczos3**, and **AMD FidelityFX FSR 1 (EASU)** spatial upscaling paired with **Contrast Adaptive Sharpening (CAS)** and optional edge-preserving bilateral denoising.
* **Smooth Frame Pacing:** Timestamps every captured frame and presents at a steady interval ("now minus a small delay") to smooth out uneven game frame times.
* **Motion-Compensated Frame Generation:** Supports **Auto (Match Display)**, **2x**, **3x**, and **4x** frame interpolation using block-matching motion estimation, Catmull-Rom bicubic warping, heuristic ghost masking, and static HUD protection.
* **Asynchronous NPU Detail Mask (Optional):** Processes a `256x144` luma thumbnail on an Intel NPU to guide sharpening and denoising toward real edges without stalling frame delivery.
* **GUI & CLI Frontends:** Includes **`HybridUpscaler.exe`** (live GUI with real-time sliders and presets) and **`upscaler.exe`** (lightweight CLI engine for scripting and debugging).

For technical details on the pipeline, see [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

---

## Requirements

* **OS:** Windows 11 (recent build required for borderless window capture via Windows Graphics Capture).
* **GPU:** Any Direct3D 11 GPU supporting compute shaders with typed UAV stores. Best used on a dual-GPU setup with your monitor plugged into the secondary/integrated GPU.
* **Build Tools:** Visual Studio 2022 or newer (*Desktop development with C++* workload), Windows 11 SDK (`10.0.22621+`), and CMake `3.20+`.
* **Optional (`--npu`):** An Intel NPU with current drivers and OpenVINO `2024.4+`.

---

## Build

```bat
:: Optional: enable --npu support (run in the same terminal before cmake)
call "C:\Program Files (x86)\Intel\openvino_2025.4.0\setupvars.bat"

cmake -S . -B build -A x64
cmake --build build --config Release
cmake --install build --config Release --prefix dist
```

* CMake automatically enables the NPU stage if OpenVINO is detected, or builds without it (`-DUSE_OPENVINO=OFF` forces CPU/GPU-only mode).
* Compiled shaders and models are automatically packaged alongside **`HybridUpscaler.exe`** and **`upscaler.exe`** in the `dist` directory.

---

## Quick Start

1. **Configure Displays & GPUs:** Plug your monitor into the GPU running the overlay (e.g., motherboard HDMI/DisplayPort for iGPU) and assign your game to your primary GPU in **Windows Settings > System > Display > Graphics**.
2. **Set Game Display Mode:** Launch your game in **Windowed** or **Borderless** mode.
3. **Launch the Upscaler:**
   * **GUI:** Open `HybridUpscaler.exe`, select your game window, pick a preset/multiplier, and click **Start**.
   * **CLI:** Run from a terminal, then click your game window within 5 seconds:
     ```bat
     upscaler.exe --pick --interp=1
     ```
4. **Controls & Frame Caps:**
   * Press **Ctrl+Alt+Q** at any time to quit.
   * Cap your game's frame rate to an even divisor of your monitor's refresh rate (e.g., **37.5 fps** on a **75 Hz** monitor for **2x** mode, or **48 fps** on a **144 Hz** monitor for **3x** mode).

See [docs/USAGE.md](docs/USAGE.md) for full CLI flags, hotkeys, and tuning recommendations.

---

## Presets & Scalers

| Preset | Behavior |
|---|---|
| **Balanced** | Bicubic warp + neighboring-vector selection, `1.25` frame latency |
| **Quality** | Bicubic warp + neighboring-vector selection, `1.5` frame latency (fewer under-runs) |
| **Performance** | Bilinear warp + single motion vector (lowest GPU overhead, slightly softer) |
| **Fast motion** | Stricter blend fallback (reduces smearing during rapid camera movement) |
| **Pacing only** | Smooth frame pacing and sharpening with frame generation disabled |

* **Scalers:** Choose between **Lanczos2** (default, low ringing), **Lanczos3** (sharper, slight edge halos), and **FSR 1 EASU** (recommended when rendering at `67–77%` resolution or lower).

---

## Limitations

* **No Input Remapping:** Because the overlay is click-through, mouse coordinates map directly to the underlying game window. Mouse-look cameras work normally, while cursor-driven menus may have offset hitboxes when scaled or letterboxed.
* **Added Latency:** Frame pacing and interpolation delay output by roughly `1.25` source frames by default (`--latency`).
* **Interpolation Artifacts:** Uses block-matching motion estimation rather than a neural optical-flow network; fast motion, thin geometry, and transparent HUDs over moving backgrounds can artifact. Works best at a base rate of **45+ fps**.
* **Placeholder NPU Model:** The included ONNX model is a fixed Sobel edge filter (`tools/make_model.py`) meant to validate the pipeline. It can be swapped for any trained model matching the `256x144` input/output tensor shapes.
* **Anti-Cheat & Unsigned Binaries:** While the overlay does not inject into game processes, anti-cheat software may flag external overlays—use caution in multiplayer titles. Self-compiled binaries are unsigned and may trigger Windows Smart App Control.
* **VRR Untested:** Behavior with G-Sync and FreeSync has not been verified.

---

## Repository Layout

```text
src/                  GUI (HybridUpscaler) and CLI engine (upscaler) C++ source
shaders/              Direct3D 11 compute shaders (scale.hlsl, easu.hlsl, AMD FSR 1 headers)
models/               ONNX detail-mask model loaded when --npu is enabled
tools/make_model.py   Script to regenerate models/detail_mask.onnx
bench/                Standalone CMake benchmark for NPU inference latency
docs/                 Detailed usage guides, architecture notes, and troubleshooting
```

---

## Contributing & License

Bug reports including your console output and GPU/monitor setup are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md). Pull requests are encouraged.

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See `LICENSE` for details. AMD FidelityFX FSR 1 headers in `shaders/third_party/fsr1` are licensed under the MIT License.
