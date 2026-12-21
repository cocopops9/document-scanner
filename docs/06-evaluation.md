# 06 · Evaluation and outputs

[Tour index](README.md) · previous: [05 Selection and refinement](05-selection-refinement.md) · next: [07 Technologies](07-technologies.md)

## 6.1 Intersection over Union

<p align="center"><img src="assets/fig_iou.svg" alt="Construction of IoU from the real detection and ground truth of img_1" width="860"></p>

For a detected region $A$ and a ground-truth region $B$:

```math
\text{IoU}(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert} = \frac{\lvert A \cap B \rvert}{\lvert A \rvert + \lvert B \rvert - \lvert A \cap B \rvert} \in [0, 1].
```

It is 1 for a perfect match and 0 for disjoint regions; it is symmetric and invariant to scaling both regions together, so it does not depend on the working resolution. Its limitation is that it is a single area ratio: it does not say which corner is wrong, and the same value can come from a uniform small error on every side or from a large error on one side (the latter is the case of `img_1`, where the loss is a wedge along the left side).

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

On `img_1`: $`\lvert A \rvert = 120\,481`$, $`\lvert B \rvert = 108\,382`$, $`\lvert A \cap B \rvert = 108\,353`$, hence IoU = 0.899. Drag the corners in [lab 6](playground/labs.html#iou) to build intuition for how fast IoU drops.

## 6.2 Where the ground truth comes from

Ground truth is optional; without it the program still detects and writes its outputs, with `iou = -1`.

**Dataset mode** (`--dataset DIR`). Ground truth is read from `DIR/../ground_truth/coordinates.txt`, one line per image, in original-photo pixels:

```text
img_1: "913 1513"	"2932 1551" 	"637 4626" 	"3227 4560"
```

The four points may be in any order: `readGtFromCoordinatesFile()` applies `orderCCW()`. `exec()` then multiplies them by the resize factor $s$ and clips them to the working frame.

**Single-image mode** (`DocumentScanner IMAGE [GT]`). Two sources are tried, in this order:

1. `../data/ground_truth/coordinates.txt`, **relative to the current directory**. If this file exists, it is used and the `GT` argument is ignored. The line is looked up by the image's file name without extension.
2. Otherwise, the `GT` file, in the format `(x1,y1),(x2,y2),(x3,y3),(x4,y4)` expressed in a **450 x 600 reference frame**; points are mapped with $`x\,(W-1)/449`$ and $`y\,(H-1)/599`$ (see the frames figure in [chapter 01](01-overview.md#14-coordinate-frames)).

If an image has no line in `coordinates.txt`, the reader prints a warning and returns the placeholder square (0,0), (100,0), (100,100), (0,100), and IoU is computed against it. Run the program from a directory where `../data/ground_truth/coordinates.txt` does not resolve, or name your images `img_<k>`, to avoid a meaningless IoU.

**Mean IoU.** In dataset mode, the program processes `img_1` to `img_10` (`.png`, else `.jpg`) and prints the mean IoU over the images whose IoU is not negative.

## 6.3 Every file the program writes

All paths are relative to the **current working directory**, except the JSON directory in dataset mode.

| File | Mode | Content | Frame |
|---|---|---|---|
| `<stem>_predc.txt` | both | `(x,y),(x,y),(x,y),(x,y)`, integers (truncated), in `orderCCW()` order | working frame |
| `json/<stem>.json` | single image | image name, working size, `quad`, `gt_quad`, `iou` | working frame |
| `DIR/json/<stem>.json` | dataset | same | working frame |
| `output/<stem>_boxes.png` | both | working-size image, ground truth in green (label "GT"), detection in red (label "DET") | working frame |

When no ground truth is available, `gt_quad` holds the four image corners and the green box is the image frame.

Real outputs of `img_3`:

```text
$ cat img_3_predc.txt
(119,113),(378,130),(352,501),(92,484)
```

```json
{
    "image": "img_3.png",
    "size": [ 450, 600 ],
    "quad": [ 1.19402779e+02, 1.13047684e+02, 3.78892059e+02, 1.30495544e+02,
              3.52186523e+02, 5.01918396e+02, 9.26972427e+01, 4.84470520e+02 ],
    "gt_quad": [ 1.23750000e+02, 1.12500000e+02, 375.0, 1.42500000e+02,
                 3.48750000e+02, 5.02500000e+02, 9.37500000e+01, 4.68750000e+02 ],
    "iou": 9.4509880433022919e-01
}
```

(`cv::FileStorage` writes point lists as flat arrays $x_0, y_0, x_1, y_1, \dots$; line breaks were re-flowed here.)

The visualisations written by `drawBoxes()` for the three bundled scenes:

<p align="center"><img src="assets/results.jpg" alt="drawBoxes output for the three scenes: red detection, green ground truth" width="860"></p>

## Reference

* J. O'Rourke, C.-B. Chien, T. Olson and D. Naddor, "A new linear algorithm for intersecting convex polygons", *Computer Graphics and Image Processing*, 19(4), 1982.

Continue with [07 Technologies](07-technologies.md).
