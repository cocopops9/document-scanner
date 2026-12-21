# 01 · Overview

[Tour index](README.md) · next: [02 Preprocessing](02-preprocessing.md)

## 1.1 The problem

Given a photograph that contains one sheet of paper, find the four image points that correspond to the corners of the sheet. Because the camera is rarely perpendicular to the sheet, the corners do not form a rectangle in the image: a planar rectangle is mapped to a general convex quadrilateral by the perspective projection (a homography). The program therefore looks for a **quadrilateral**, not a rectangle.

What the program does:

* detects one quadrilateral per image and writes its four corners;
* compares it with a ground-truth quadrilateral, when one is available, using Intersection over Union (IoU);
* draws both on the image for inspection.

What it does **not** do: it does not rectify ("flatten") the sheet with a perspective warp, it does not enhance the page and it does not read text. There is no `cv::warpPerspective` call anywhere in `src/`.

The method is classical computer vision: no training data and no learned model, only image operators, geometric algorithms and a hand-tuned scoring function.

## 1.2 The pipeline in one picture

```mermaid
flowchart TD
    I["photo (any size, BGR)"] --> R["resize: longer side = 600 px<br/>main.cpp"]
    R --> P["preprocessImage()<br/>grey, CLAHE, Sobel magnitude,<br/>Otsu threshold, closing x4"]
    P --> C["cv::findContours<br/>RETR_LIST, CHAIN_APPROX_SIMPLE"]
    C --> G1["approxPolyDP<br/>4 vertices and convex"]
    C --> G2["minAreaRect<br/>of every contour"]
    P -. "optional (ximgproc)" .-> G3["Canny + FastLineDetector<br/>4 longest segments"]
    G1 --> E["evalQuad(): gates, then score S"]
    G2 --> E
    G3 --> E
    E --> S{"max S >= 0.3 ?"}
    S -- yes --> B["best candidate"]
    S -- no --> F["minAreaRect of the<br/>largest contour"]
    B --> RF["refinement (if away from border)<br/>clip to image"]
    F --> RF
    RF --> O["quad, IoU vs ground truth,<br/>_predc.txt, JSON, _boxes.png"]
```

## 1.3 Modules and call flow

<p align="center"><img src="assets/fig_architecture.svg" alt="Module map with animated call order" width="860"></p>

| Module (header in `include/`, source in `src/`) | Responsibility | Public functions |
|---|---|---|
| `main.cpp` | Command line, resizing, ground-truth handling, writing outputs | `main()`, `exec()` (file-local) |
| `document_detector` | Candidate generation, selection, refinement | `detect()` |
| `image_preprocessing` | From colour photo to binary edge map | `preprocessImage()` |
| `contour_analysis` | Gates and score of one candidate | `evalQuad()`, `edgeMean()`, `borderFrac()`, `whiteness()`, struct `Cand` |
| `geometry_utils` | Small geometric helpers | `orderCCW()`, `crossSelf()`, `clipPt()` |
| `evaluation` | Overlap metric | `IoU()` |
| `file_io` | Reading ground truth, writing predictions | `saveTxt()`, `readGt()`, `readGtFromCoordinatesFile()` |
| `visualization` | Drawing the result | `drawBoxes()` |

One call of `exec()` (in `src/main.cpp`) performs, in this order: `cv::imread`, `cv::resize`, `detect()`, `clipPt()`, `saveTxt()`, ground-truth reading and scaling, `IoU()`, a JSON dump with `cv::FileStorage`, and `drawBoxes()`.

## 1.4 Coordinate frames

<p align="center"><img src="assets/fig_frames.svg" alt="The three coordinate frames and the conversions between them" width="860"></p>

Three frames appear in the code, and confusing them is the most common source of wrong numbers:

1. **Original photo** (for example 1200 x 1600). Ground truth in `coordinates.txt` is given here.
2. **Working frame.** `exec()` computes

   ```math
   s = \frac{600}{\max(\text{cols}, \text{rows})}
   ```

   and resizes the photo by $s$ in both directions with `cv::INTER_AREA`. Detection, IoU, the JSON file, the `_predc.txt` file and the `_boxes.png` image all use this frame. For a 1200 x 1600 photo, $s = 0.375$ and the working frame is 450 x 600.
3. **450 x 600 reference frame**, used only by the single-image ground-truth format read by `readGt()`: its points are mapped with $x \cdot (W-1)/449$ and $y \cdot (H-1)/599$.

Predictions are **not** scaled back to the original resolution: multiply them by $1/s$ to obtain original-pixel coordinates.

> **In the code** (`src/main.cpp`, lines 24 to 28)
> ```cpp
> double sc = 600.0 / std::max(src.cols, src.rows);
> Mat mini;
> cv::resize(src, mini, {}, sc, sc, cv::INTER_AREA);
> auto quad = detect(mini);
> ```

Working at a fixed size has two effects. It bounds the run time (every later stage is linear in the number of pixels, and the scorer is called once per candidate), and it makes the pixel-valued constants of the code (the 2 px border margin of `borderFrac()`, the 2 px refinement, the 3 x 3 kernels) mean the same thing for every input resolution.

## 1.5 The running example

All chapters follow scene `img_1`. These are the facts of its run, as printed by the tools of chapter 09:

| Quantity | Value |
|---|---|
| original size, working size | 1200 x 1600, 450 x 600 (s = 0.375) |
| maximum gradient magnitude | 729.6 |
| Otsu threshold on the rescaled gradient | t* = 79 (11.4 % of the pixels become edge pixels) |
| contours after closing | 10 |
| candidates generated, scored, rejected | 14, 9, 5 |
| selected | `minAreaRect #9`, S = 0.759 |
| IoU with the ground truth | 0.899 |

Continue with [02 Preprocessing](02-preprocessing.md).
