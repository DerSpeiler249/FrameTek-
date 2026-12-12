# Usage

```
upscaler.exe "<window title substring>" [options]
upscaler.exe --pick [options]        click the window to capture within 5 seconds
upscaler.exe --list                  print the titles of visible windows
```

Run it from a terminal so you can read the messages. The program never takes keyboard focus; quit with **Ctrl+Alt+Q**.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--pick` | | Capture the window you click within 5 seconds. |
| `--list` | | List visible window titles and exit. |
| `--adapter=N` | auto | GPU to run on. Default is the hardware adapter that drives the game's monitor. Adapters are listed at startup. |
| `--sharp=0..1` | 0.6 | CAS sharpening strength. |
| `--denoise=0..1` | 0 | Edge-preserving denoise strength. |
| `--interp=0\|1` | 1 | 1 interpolates between source frames, 0 only paces (shows the nearer real frame). |
| `--latency=F` | 1.25 | Delay in source frames. Raise it (1.5 to 2.0) if the console shows many *underruns*. |
| `--snap=F` | 0.12 | Snaps phases near 0, 0.5 or 1 onto the real/midpoint frame. Only active when the source is about half the refresh rate. |
| `--conf-lo=F`, `--conf-hi=F` | 0.08, 0.30 | Warp-error range over which interpolated pixels fade back to the nearest real frame. Lower values are more conservative. |
| `--npu`, `--npu=0\|1` | off | Enable the NPU detail mask (needs OpenVINO). |
| `--npu-model=PATH` | `models\detail_mask.onnx` | Model to run. Input `[1,1,144,256]` luma 0..1, output `[1,1,144,256]` 0..1. |
| `--npu-device=NAME` | NPU | OpenVINO device: `NPU`, `GPU`, `CPU`. |
| `--npu-fps=N` | 20 | How often a thumbnail is sent to the model. |
| `--npu-lo=F`, `--npu-hi=F` | 0.35, 1.25 | Sharpening multiplier in flat areas and on real detail. |
| `--npu-view` | | Show the mask as grayscale (debug). |
| `--hud` | off | Start with the stats HUD visible. |
| `--allow-capture` | off | Let screenshot tools and OBS capture the overlay (it is excluded from capture by default). |

## Hotkeys

| Keys | Action |
|---|---|
| Ctrl+Alt+Q | Quit |
| Ctrl+Alt+H | Hide / show the overlay |
| Ctrl+Alt+I | Toggle interpolation |
| Ctrl+Alt+N | Toggle the NPU mask |
| Ctrl+Alt+D | Toggle denoise |
| Ctrl+Alt+F | Toggle the stats HUD |

## Reading the console and HUD

`out` is what the overlay presents per second (it should match your refresh rate), `src` is how many new game frames
arrived, `interp` is the share of output frames that were interpolated, `underruns` counts refreshes where no newer
frame had arrived yet, and the GPU figure is the time spent on the overlay's compute work.

## Choosing a frame cap for interpolation

Output is locked to the monitor's refresh rate. Interpolation looks best when the source rate is a clean fraction of it:

| Monitor | Cap the game at | Result |
|---|---|---|
| 75 Hz | ~37 fps | Doubled to 75 |
| 120 Hz | 60 fps | Doubled to 120 |
| 144 Hz | 72 fps | Doubled to 144 |
| 200 Hz | 100 fps | Doubled to 200 |

For other ratios (for example 60 fps on 75 Hz) most output frames are blended at fractional positions. That works
but is visually less clean. If motion looks uneven, try `--interp=0` first to confirm that pacing alone helps.

## Tips

- Set the game's resolution to what you want the *GPU to render*; the overlay scales it to the monitor with
  aspect-fit letterboxing.
- If you see ghosting, lower `--conf-hi` (for example 0.22). If interpolation seems too timid, raise it.
- Use `--npu-view` once to confirm the mask highlights edges before judging the NPU stage.
