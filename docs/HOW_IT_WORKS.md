# How it works

```
game (render GPU) -> Windows compositor -> WGC capture -> frame queue (timestamped)
                                                             |
                    vsync-paced presenter (one pass per display refresh)
                                                             |
   luma pyramid -> motion search (1/8 res, then 1/4 res) -> warp + blend + ghost mask
                                                             |
                    [optional denoise] -> Lanczos2 -> CAS -> overlay swap chain
                                                             ^
        256x144 luma thumbnail -> readback -> NPU worker thread -> detail mask (async, may be stale)
```

## GPU selection
All shader work runs on one Direct3D 11 device. The default is the hardware adapter that drives the monitor the game
is on, so the finished picture needs no cross-GPU copy. Windows already copies the game's frames to that adapter when
it composes the desktop, so no explicit cross-adapter code is used. `--adapter=N` overrides the choice.

## Pacing
Each captured frame carries a DWM timestamp. Those timestamps are mapped onto the QPC clock by keeping the smallest
observed (now - timestamp), which avoids assuming a shared time origin. The presenter waits on a latency-waitable
flip-model swap chain (the vsync clock), picks the time `now - latency * source interval`, and finds the two source
frames around it. That makes the output cadence even however unevenly the game delivers frames.

## Interpolation
- Luma is downscaled to 1/4 and 1/8 resolution for each source frame.
- Motion is found per block, coarse then refined, with a small bias towards zero motion.
- Both frames are warped to the requested phase and blended. Where the warped frames disagree (warp error), the
  output fades back to the nearest real frame. Pixels that are static between frames keep zero motion, which protects
  HUD elements.
- Phases near 0, 0.5 or 1 are snapped when the source rate is about half the refresh rate, so most frames are either
  untouched real frames or true midpoints.

## NPU stage
A shader writes a 256x144 luma thumbnail; the CPU reads it back without stalling the GPU and hands it to a worker
thread that runs the model through OpenVINO. The newest finished mask is uploaded as a texture and scales the
sharpening (and denoise) strength. The render loop never waits for the NPU. The bundled model is a placeholder
edge filter; see `tools/make_model.py`.

### Why the NPU is not used for upscaling
Benchmarks on the development machine (see [BENCHMARKS.md](BENCHMARKS.md)) show a small model at 960x540 input taking
40 to 70 ms on the NPU, far above a 16 ms frame budget, while the same kind of model at 256x144 takes about 3 ms.
So the NPU is used for small, low-resolution analysis only.
