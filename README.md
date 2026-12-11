# Hybrid Upscaler
Please support me on Patreon I really need to get a new GPU and some other hardware link-https://www.patreon.com/Frametek/posts/frametek-v0-1-0-177955436
A lightweight Windows 11 overlay that moves upscaling, sharpening, frame pacing and motion-compensated frame
interpolation onto a **second GPU** (for example the integrated GPU that drives your monitor), so the main GPU only
has to render the game. An optional small AI stage runs on an **Intel NPU** through OpenVINO.

> \\\*\\\*Status: experimental (v0.1.0).\\\*\\\* Developed on an Intel Core Ultra 5 245K (Arc iGPU + AI Boost NPU) with a
> GTX 1650. Other hardware is untested. See \\\[Limitations](#limitations) before filing an issue.

## What it does

* **Captures** a game window with Windows Graphics Capture (the game must be windowed or borderless).
* **Runs on one chosen GPU**: by default the adapter that drives the game's monitor, as Direct3D 11 compute shaders,
on any vendor's GPU.
* **Upscales** with Lanczos2 and **sharpens** with Contrast Adaptive Sharpening; optional edge-preserving denoise.
* **Paces output to your display.** Every captured frame is timestamped; the presenter runs once per refresh and shows
the picture that belongs at "now minus a small delay", which evens out uneven game frame times.
* **Interpolates frames (optional).** Block-matching motion estimation at low resolution, warp-and-blend of the two
nearest frames, a heuristic ghost mask and static-pixel protection for HUDs.
* **NPU detail mask (optional).** A tiny model on a 256x144 luma thumbnail tells the sharpener where real detail is,
running asynchronously so a slow NPU can never stall a frame.
* Click-through, always-on-top overlay, a stats HUD and global hotkeys.

How it works in detail: [docs/HOW\_IT\_WORKS.md](docs/HOW_IT_WORKS.md).

## Requirements

* Windows 11 (Windows Graphics Capture; borderless capture needs a recent build).
* A GPU that supports Direct3D 11 compute with typed UAV stores. Best results with **two GPUs** and the monitor
plugged into the one that runs this app (typically the motherboard output on an iGPU system).
* To build: Visual Studio 2022 or newer with the *Desktop development with C++* workload, the Windows 11 SDK
(10.0.22621+), and CMake 3.20+.
* Optional, for `--npu`: an Intel NPU with its driver, and [OpenVINO](https://docs.openvino.ai) 2024.4 or newer.

## Build

```bat
:: optional, enables --npu (run in the same window as cmake)
call "C:\\\\Program Files (x86)\\\\Intel\\\\openvino\\\_2025.4.0\\\\setupvars.bat"

cmake -S . -B build -A x64
cmake --build build --config Release
```

CMake prints `OpenVINO found: NPU stage enabled` when OpenVINO was located; otherwise it builds without the NPU
stage (`-DUSE\\\_OPENVINO=OFF` forces that). Shaders and models are copied next to the executable and loaded from
there at run time.

## Quick start

1. Plug the monitor into the GPU that will run the overlay, and set the game to the *other* GPU in
*Settings > System > Display > Graphics*.
2. Run the game **windowed or borderless**.
3. In a terminal:

```bat
build\\\\Release\\\\upscaler.exe --pick --interp=1
```

Click the game window within five seconds. Quit with **Ctrl+Alt+Q**.

If your monitor runs at 75 Hz, cap the game at about 37 fps and interpolation doubles it to 75. See
[docs/USAGE.md](docs/USAGE.md) for every option, the hotkeys and tuning advice.

## Limitations



* **Input is not remapped.** The overlay is click-through, so mouse clicks land on the real game window position.
Mouse-look games are fine; mouse-driven menus are offset when the picture is scaled or letterboxed.
* **Latency.** Pacing and interpolation hold the image back by about 1.25 source frames by default (`--latency`).
* **Interpolation quality.** It is a block-matching interpolator, not a trained network, so expect artifacts around
fast motion, thin objects and HUDs over moving scenery. It works best from a base of 45+ fps.
* **The bundled NPU model is a placeholder** (a fixed Sobel edge filter, see [tools/make\_model.py](tools/make_model.py)).
It proves the pipeline end to end. A trained model with the same input and output shapes can replace it.
* **Online games.** The app does not inject into the game, but some anti-cheat systems dislike overlays. Use it in
single-player games unless you know your game's policy.
* **Unsigned binaries.** Windows Smart App Control and some antivirus products block unsigned executables you build
yourself. See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).
* Variable refresh rate (G-Sync/FreeSync) behaviour of the overlay has not been tested.

## Repository layout

```
src/main.cpp          capture, frame queue, pacing, NPU worker, presentation
shaders/scale.hlsl    compute shaders (luma pyramid, motion, interpolation, denoise, Lanczos2, CAS, HUD)
models/               NPU model(s) loaded with --npu
tools/make\\\_model.py   regenerates models/detail\\\_mask.onnx
bench/                NPU latency benchmark (separate CMake project, needs OpenVINO)
docs/                 usage, design notes, benchmarks, troubleshooting
```

## Contributing

Bug reports with the console output are the most useful contribution; see
[CONTRIBUTING.md](CONTRIBUTING.md). Pull requests are welcome.

## License

## This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See LICENSE for details.

This project is not affiliated with or endorsed by Intel, NVIDIA, AMD or Microsoft. All product names and
trademarks belong to their owners.

