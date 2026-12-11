# Contributing

- **Bug reports:** please use the issue template and paste the console output (adapter list and the last lines).
  Say which GPU drives the monitor and which renders the game.
- **Pull requests:** keep changes focused, build with `cmake --build build --config Release`, and describe how you
  tested (GPU, driver, game). The CI job only checks that the non-NPU path compiles.
- **Models:** a trained replacement for `models/detail_mask.onnx` must keep the input `[1,1,144,256]` (luma, 0..1)
  and output `[1,1,144,256]` (0..1, 1 = sharpen fully). Please include how it was trained and its license.
- **Style:** C++20, one file per concern is welcome as `src/main.cpp` grows.
