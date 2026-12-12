# Troubleshooting

**"No visible window matches that title"** Use `--pick`, or run `--list` and copy part of the exact title. The
program ignores its own console and terminal windows when matching.

**Nothing is captured / black overlay** The game must be windowed or borderless. Exclusive fullscreen cannot be
captured. If the game or its launcher runs as administrator, start the terminal as administrator too.

**Console shows only a few fps for an idle window** Windows Graphics Capture only delivers a frame when the window
content changes. Test with a playing video or a running game.

**Windows says "This app can't run on your PC" or blocks the exe** An unsigned program you built yourself can be
blocked by *Smart App Control* (Windows Security > App & browser control). Turning Smart App Control off is permanent
on many Windows builds, so read the wording first. A code-signing certificate is the proper fix for releases. Also
check *Protection history* and add the build folder as an antivirus exclusion if it was quarantined.

**Output looks sticky even though fps is high** Average fps hides uneven frame times. Cap the game at a clean fraction
of your refresh rate (see the table in [USAGE.md](USAGE.md)) and compare `--interp=0` against `--interp=1`.

**`underruns` keeps rising** The delay is too small for how irregular the source is. Raise `--latency` to 1.5-2.0.

**`--npu` does nothing / "no OpenVINO"** The build did not find OpenVINO. Run its `setupvars.bat` in the same window
before `cmake`, then rebuild. At run time the same `setupvars.bat` must have been run in the terminal you start the exe
from. Confirm the NPU is listed in Task Manager (Performance > NPU) and check `bench\npu_bench.exe` prints `NPU` under
*Available devices*.

**"This GPU/driver cannot write the texture format..."** Choose another adapter with `--adapter=N`.

**PC froze when stopping** Quit with Ctrl+Alt+Q rather than closing the terminal so the orderly shutdown runs, update
the graphics drivers, and report the console output with your GPU and driver versions.
