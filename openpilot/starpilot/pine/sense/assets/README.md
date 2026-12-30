# Networks of the 3D view's camera reader

`LICENSE` is the Apache License 2.0, under which the first two were released and all of them are distributed.

| File | Comes from | Changes made here |
| --- | --- | --- |
| `yolox_nano.onnx` | YOLOX-Nano | input 256 x 640 instead of 416 x 416, hard-swish instead of SiLU, smaller pooling steps in place of large ones, 7 kinds instead of 80, trained further as described below |
| `yolox_s.onnx` | YOLOX-S | input 320 x 800 instead of 640 x 640, trained further, weights stored in half precision |
| `faces.onnx` | made for this view | input 64 x 64 |
| `windows.onnx` | the body of YOLOX-Nano | input 128 x 160, one output map, trained on the cabin camera as described below |

YOLOX is by Megvii, release 0.1.1rc0, copyright (c) 2021-2022 Megvii Inc. Source: https://github.com/Megvii-BaseDetection/YOLOX

## Detectors

Input: BGR, 0 to 255, height by width as above. The narrow camera's picture fills the upper three quarters; the strip
around the horizon, at twice the size, the rest (`detector.layout`). The wide camera's picture fills all of it. Output: one
row per grid cell with box center and size in grid cells, objectness and class scores: 80 in COCO's order, or for `yolox_nano`
those of person, bicycle, car, motorcycle, bus, truck and traffic light.

Megvii's weights, trained on COCO, were trained further on pictures of comma10k, from both the narrow and the wide camera, in
the same layout: about 2900 for `yolox_s` and 4400 for `yolox_nano`, which at the end saw those with people and two-wheelers more often. The boxes to learn from were made by D-FINE-L, a much larger detector. On 250 other
pictures (130 for the larger one), at a score where 80% of its boxes are right, each finds this share of the vehicles:

| | narrow camera | farthest cars (under 14 points tall) | wide camera |
| --- | --- | --- | --- |
| `yolox_nano`, as released | 45% | 22% | 33% |
| `yolox_nano`, trained further | 73% | 60% | 59% |
| `yolox_s`, as released | 64% | 43% | 44% |
| `yolox_s`, trained further | 80% | 71% | 60% |

## Directions

`faces.onnx` sees one vehicle (`faces.cut`) and gives 8 scores for the side it is seen from, counted in eighths of a turn from its
back over its left side to its front, and 6 for what it is: car, SUV, pickup, van, truck, bus. It learned from 3800 vehicles of the same
pictures: 319 labelled by hand, the others by a classifier on OpenCLIP features fitted to those. 80 of those labelled by hand
were kept out of its training: of these, 88% were within an eighth of a turn and 5% were taken for facing the opposite way.

## Side windows

`windows.onnx` looks out of one side window through the cabin camera (`cabin.window`; the right one is mirrored) and gives, for each of 16 x 20 cells, how surely a
vehicle or person outside is there. It learned from the 508 cabin pictures of comma10k whose masks mark them. With a fifth of those kept out of its training, one
look found 86 % of the vehicles that fill as much of a window as one in the next lane does, and saw something in 5 % of the windows with nothing outside. PINE believes it after several
looks. By night there were too few pictures to say.

## Sources

- comma10k, copyright (c) 2020 comma.ai, MIT License: https://github.com/commaai/comma10k
- D-FINE, Apache License 2.0: https://github.com/Peterande/D-FINE
- OpenCLIP ViT-B/16 (LAION-400M), MIT License: https://github.com/mlfoundations/open_clip

No picture of comma10k and no part of the last two is included here.
