# Object detectors

Both files are YOLOX by Megvii, release 0.1.1rc0, licensed under the Apache License 2.0 (`LICENSE`).
Copyright (c) 2021-2022 Megvii Inc. Source: https://github.com/Megvii-BaseDetection/YOLOX

| File | Upstream model | Changes made here |
| --- | --- | --- |
| `yolox_nano.onnx` | YOLOX-Nano | input 256 x 640 instead of 416 x 416 |
| `yolox_s.onnx` | YOLOX-S | input 320 x 800 instead of 640 x 640, weights stored in half precision |

The weights are Megvii's own, trained on COCO, and were not trained further. The input is BGR, 0 to 255, height by
width as above; the output is one row per grid cell: box center and size in grid cells, objectness and 80 class scores.
