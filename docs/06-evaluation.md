# 06 · Evaluation and outputs

[Tour index](README.md) · previous: [05 Selection](05-selection.md) · next: [07 Technologies](07-technologies.md)

## 6.1 Intersection over Union

<p align="center"><img src="assets/fig_iou.svg" alt="Construction of IoU from the enclosing rectangle and the ground truth of img_1" width="860"></p>

For a detected region $A$ and a ground-truth region $B$:

```math
\text{IoU}(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert} = \frac{\lvert A \cap B \rvert}{\lvert A \rvert + \lvert B \rvert - \lvert A \cap B \rvert} \in [0, 1].
```

It is 1 for a perfect match and 0 for disjoint regions; it is symmetric and invariant to scaling both regions together, so it does not depend on the working resolution. Its limitation is that it is a single area ratio: it does not say which corner is wrong, and the same value can come from a uniform small error on every side or from a large error on one side (as in the figure, where the loss is a wedge along the left side).

> **In the code** (`src/evaluation.cpp`, lines 5 to 24)
> ```cpp
> std::vector<cv::Point> A, B;              // corners rounded to integers
> double a1 = fabs(cv::contourArea(A)), a2 = fabs(cv::contourArea(B));
> bool ok = cv::intersectConvexConvex(A, B, inter);
> double ai = (ok && !inter.empty()) ? fabs(cv::contourArea(inter)) : 0;
> return (a1 + a2 - ai) > 1e-5 ? ai / (a1 + a2 - ai) : 0;
> ```

* Areas use the shoelace formula, $\lvert P \rvert = \tfrac12 \left\lvert \sum_i (x_i y_{i+1} - x_{i+1} y_i) \right\rvert$.
* `cv::intersectConvexConvex` computes the intersection polygon of two convex polygons in linear time (the algorithm of O'Rourke, Chien, Olson and Naddor, 1982). Its result is exact only for convex input; detections are always convex here (rectangles, or Douglas-Peucker quadrilaterals that passed `isContourConvex`), and ground-truth sheets are convex in practice.
* Corners are converted to integer `cv::Point` first, so IoU is computed on pixel-rounded quadrilaterals.

The selected quadrilateral of `img_1` covers the ground truth almost exactly, so the figure shows a losing candidate, the rectangle `minAreaRect #9`: $`\lvert A \rvert = 120\,297`$ and $`\lvert B \rvert = \lvert A \cap B \rvert = 108\,382`$, hence IoU = 0.901. The selected one has $`\lvert A \rvert = 108\,935`$ and $`\lvert A \cap B \rvert = 108\,315`$, hence IoU = 0.994. Drag the corners in [lab 6](playground/labs.html#iou) to build intuition for how fast IoU drops.

## 6.2 Where the ground truth comes from

Ground truth is optional; without it the program still detects and writes its outputs, with `iou = -1`.

**Dataset mode** (`--dataset DIR`). Ground truth is read from `DIR/../ground_truth/coordinates.txt`, one line per image, in original-photo pixels:

```text
img_1: "913 1513"	"2932 1551" 	"637 4626" 	"3227 4560"
```

The four points may be in any order: `readGtFromCoordinatesFile()` applies `orderCCW()`. `exec()` then multiplies them by the resize factor $s$ and clips them to the working frame.

**Single-image mode** (`DocumentScanner IMAGE [GT]`). Two sources are possible:

1. The `GT` file, if given, in the format `(x1,y1),(x2,y2),(x3,y3),(x4,y4)` expressed in a **450 x 600 reference frame**; points are mapped with $`x\,(W-1)/449`$ and $`y\,(H-1)/599`$ (see the frames figure in [chapter 01](01-overview.md#14-coordinate-frames)).
2. Otherwise `../data/ground_truth/coordinates.txt`, **relative to the current directory**, if it exists. The line is looked up by the image's file name without extension.

If the chosen source does not provide exactly four points for the image, the program prints a warning and continues without ground truth.

> [!NOTE]
> When you run from `build/`, the second source is the file of this repository, which lists `img_1`, `img_2` and so on. A photo of yours with one of those names would be compared with the corners of a different picture: rename it, or pass your own `GT` file.

**Mean IoU.** In dataset mode, the program processes `img_1` to `img_10` (`.png`, else `.jpg`) and prints the mean IoU over the images that have a ground truth. A document that was not found counts as 0.

## 6.3 Every file the program writes

All paths are relative to the **current working directory**, except the JSON directory in dataset mode.

| File | Mode | Content | Frame |
|---|---|---|---|
| `<stem>_predc.txt` | both | `(x,y),(x,y),(x,y),(x,y)`, integers (truncated), in `orderCCW()` order | working frame |
| `json/<stem>.json` | single image | image name, working size, `quad`, `gt_quad`, `iou` | working frame |
| `DIR/json/<stem>.json` | dataset | same | working frame |
| `output/<stem>_boxes.png` | both | working-size image, ground truth in green (label "GT"), detection in red (label "DET") | working frame |

When no ground truth is available, `gt_quad` holds the four image corners and the green box is the image frame. When no document is found, `_predc.txt` is empty, `quad` is `[]` and no red box is drawn.

Real outputs of `img_3`:

```text
$ cat img_3_predc.txt
(123,112),(376,142),(349,503),(93,469)
```

```json
{
    "image": "img_3.png",
    "size": [ 450, 600 ],
    "quad": [ 123.0, 112.0, 376.0, 142.0, 349.0, 503.0, 93.0, 469.0 ],
    "gt_quad": [ 1.23750000e+02, 1.12500000e+02, 375.0, 1.42500000e+02,
                 3.48750000e+02, 5.02500000e+02, 9.37500000e+01, 4.68750000e+02 ],
    "iou": 9.9230770173025062e-01
}
```

(`cv::FileStorage` writes point lists as flat arrays $x_0, y_0, x_1, y_1, \dots$; line breaks were re-flowed here.)

The visualisations written by `drawBoxes()` for the three bundled scenes:

<p align="center"><img src="assets/results.jpg" alt="drawBoxes output for the three scenes: red detection, green ground truth" width="860"></p>

## Reference

* J. O'Rourke, C.-B. Chien, T. Olson and D. Naddor, "A new linear algorithm for intersecting convex polygons", *Computer Graphics and Image Processing*, 19(4), 1982.

Continue with [07 Technologies](07-technologies.md).
