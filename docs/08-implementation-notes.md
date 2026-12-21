# 08 · Implementation notes

[Tour index](README.md) · previous: [07 Technologies](07-technologies.md) · next: [09 Reproducing the figures](09-reproducing.md)

While this documentation was being written, checking every figure against the code revealed several defects. This chapter records them: first the ones that have been **fixed**, with the evidence and the effect of each fix, then the limitations that **remain**. "Before" refers to commit `31d626a`.

| | Topic | Status |
|---|---|---|
| [1](#1-the-edge-term-was-always-zero) | the edge term of the score was always 0 | fixed |
| [2](#2-the-refinement-rotated-the-result) | the "±2 px" refinement rotated the result | removed |
| [3](#3-an-image-without-contours-crashed-the-program) | an image without contours crashed the program | fixed |
| [4](#4-the-wrong-ground-truth-could-be-used) | the wrong ground truth could be used | fixed |
| [5](#5-smaller-fixes) | command line, tests, speed, headers | fixed |
| [6](#6-effect-on-accuracy) | effect of the fixes on accuracy | measured |
| [7](#7-a-crisp-picture-can-beat-a-broken-outline) | a crisp picture can beat a broken outline | open |
| [8](#8-other-limitations) | priors, coordinates, naming, scripts | open |

## Fixed

### 1. The edge term was always zero

**Defect.** The score is meant to reward sides that lie on edges. The function that measured this read the wrong type:

```cpp
cv::Sobel(eq, sob, CV_32F, 1, 1);                 // 32-bit floats
cv::LineIterator it(sob, q[i], q[(i + 1) & 3], 8);
s += static_cast<double>((*it)[0]);               // but (*it)[0] is one byte
```

**Proof.** `*it` is a `uchar*`, so `(*it)[0]` reads the first of the four bytes of a float. The 3 x 3 kernel of `Sobel(..., 1, 1)` has four non-zero coefficients, all ±1, so on an 8-bit image every output is an integer $n$ with $\lvert n \rvert \le 1020 < 2^{10}$. In IEEE 754 single precision such an integer uses at most the top 9 of the 23 fraction bits, so the low 14 bits are zero. On a little-endian machine (x86-64, ARM64) byte 0 holds the low 8 bits: it is always 0. Measured on `img_1`, all 270 000 values had a zero first byte, and the term was 0 for every candidate.

**Consequence.** 20.8 % of the weight was inactive, the highest reachable score was 0.792, and nothing checked that the sides of a candidate followed real edges. In all three bundled scenes an overshooting rectangle beat the accurate outline.

**Why reading the float was not enough.** Two more problems were hidden behind the first one:

* `Sobel(..., 1, 1)` is the mixed derivative $\partial^2 I / \partial x \partial y$. It responds to corners and texture, not to straight edges.
* The value was normalised by a "median gradient", which was the middle element of an unsorted list taken from a binary image: always 255.

With only the read corrected, the selection did not change on any of the three scenes, and the mean IoU on random scenes stayed the same (0.855 before, 0.856 after, on 200 of the scenes used for tuning).

**Fix.** The term now measures what it was meant to: `edgeSupport()` returns the fraction of side pixels that lie on the edge map, with a tolerance of 1 px ([4.2](04-scoring.md#42-the-fitness-terms)). The median and its computation are gone. Among the variants tried (float read, gradient magnitude along the sides, edge support with 1 or 2 px of tolerance, minimum over the sides instead of the mean), this was the simplest of those that scored highest on the tuning scenes. The weights and gates of the score were not changed.

### 2. The refinement rotated the result

**Defect.** After the selection, a block commented "Refine ±2 px if border safe" processed each side $i$ with outward normal $n_i$ as follows:

```cpp
best[i] -= 2 * n;               // start of the side: inwards
best[(i + 1) & 3] += 2 * n;     // end of the side: outwards
```

An offset would move both ends in the same direction. Moving them in opposite directions turns the side about its midpoint, and over the four sides vertex $q_i$ moves by about $`2\,(n_{i-1} - n_i)`$: for a near-rectangle, a vector of length $2\sqrt 2 \approx 2.83$ px tangent to a circle around the centre. The step **rotated** the quadrilateral.

**Measurement.** On `img_1` the outline turned by 0.645° and its area changed by 0.01 %. With the edge term fixed, applying this step would lower the IoU of all three scenes: 0.994 to 0.984, 0.991 to 0.982 and 0.992 to 0.987.

**Fix.** The step was removed. An outward offset was not a better alternative: Douglas-Peucker candidates already lie on the outer side of the edge band, and rectangles already overshoot. If sub-pixel corners are needed, a line fit to the gradient along each side would be the sound approach.

You can bring back defects 1 and 2 with the two switches of the [playground](playground/index.html). With both on, it reproduces the results of the original program.

### 3. An image without contours crashed the program

**Defect.** In a uniform image `cv::findContours` returns nothing. The fallback then called `std::max_element` on an empty vector and dereferenced the end iterator: undefined behaviour, observed as a segmentation fault.

**Fix.** `detect()` returns an empty vector. The program prints a warning, writes an empty `_predc.txt` and an empty `quad` in the JSON file, and counts IoU 0 if a ground truth is available.

### 4. The wrong ground truth could be used

**Defect.** In single-image mode, `../data/ground_truth/coordinates.txt` took priority over the file given on the command line, which was silently ignored. When run from `build/`, that file always exists. If it had no line for the image, a placeholder square from (0,0) to (100,100) was used, and the printed IoU was meaningless.

**Fix.** A ground-truth argument has priority. A missing or malformed ground truth produces a warning and IoU -1, never a placeholder ([6.2](06-evaluation.md#62-where-the-ground-truth-comes-from)).

### 5. Smaller fixes

* **`--dataset` without a directory** built a path from a null pointer (undefined behaviour). It now prints an error and exits with status 1.
* **Tests.** `tests/CMakeLists.txt` compiled `test_document_scanner.cpp`, which was never committed, so CMake failed and no build was possible. A new test file covers the defects of this chapter; five of its checks fail on the old code, which then crashes on the uniform image. The file name matched the `test_*` pattern of `.gitignore`, now amended.
* **Speed.** The Sobel filter was recomputed twice for every candidate. The edge map is now computed once per image, and the median time of `detect()` dropped from 13.1 to 10.1 ms (60 random scenes, one process).
* **Headers.** Two files relied on OpenCV to include `<iostream>` and `<filesystem>` for them.

### 6. Effect on accuracy

On the bundled scenes:

| | `img_1` | `img_2` | `img_3` | mean IoU |
|---|---|---|---|---|
| before | 0.899 | 0.884 | 0.945 | 0.909 |
| after | 0.994 | 0.991 | 0.992 | 0.992 |

Three scenes are not evidence of a general improvement, so both versions were also run on 1000 random synthetic photos that played no part in choosing the fix:

| 1000 random scenes | mean IoU | median IoU | IoU ≥ 0.95 | IoU ≥ 0.90 | IoU < 0.50 |
|---|---|---|---|---|---|
| before | 0.854 | 0.863 | 15.3 % | 30.2 % | **1.7 %** |
| after | **0.916** | **0.980** | **60.1 %** | **68.1 %** | 2.4 % |

The mean rises by 0.062 (95 % bootstrap interval 0.055 to 0.068). IoU improves by more than 0.01 in 55.0 % of the scenes and gets worse by more than 0.01 in 2.2 %. Two caveats:

* **Complete misses are slightly more frequent**, 24 scenes instead of 17. The next section explains why.
* **The gain comes from sheets that cover less than 45.8 % of the photo** (mean 0.842 before, 0.917 after, 837 scenes). For sheets between 45.8 % and 70 %, the result is about the same (0.914 before, 0.907 after, 158 scenes).

All these photos are synthetic. The original photographs are not in the repository, so the effect on real ones is unknown. [Section 9.5](09-reproducing.md#95-measuring-the-detector) explains how to repeat the measurement.

## Open

### 7. A crisp picture can beat a broken outline

**Observation.** The edge term measures how well the sides follow edges, not which object they belong to. A dark picture printed on the page has four sharp sides and obtains nearly the maximum edgeFit and wFit. Normally the sheet still wins, thanks to its area. If its outline is interrupted, by an object that touches it or by low contrast, no accurate outline of the sheet is among the candidates, and the picture can win.

**Measurement.** This explains all 8 scenes out of 1000 in which the old version found the sheet (IoU about 0.8 to 0.9) and the new one does not (IoU 0.08 to 0.28): seven select a picture, one a dense block of text.

**Possible change.** Prefer the enclosing candidate when one good candidate contains another, or build the outline from the four sides instead of a single contour, which would survive an interruption (item 8, line segments).

### 8. Other limitations

* **Priors.** The score assumes a sheet with A4 proportions that covers about 46 % of the photo. The weights are constants of the original program, and their derivation is not documented.
* **Working-frame output.** The corners are written in the 600 px frame, not in pixels of the photo, and `_predc.txt` truncates them to integers. Divide by $s = 600 / \max(\text{cols}, \text{rows})$ to go back; the truncation costs up to $1/s$ px of the photo.
* **Dataset mode** only looks for `img_1` to `img_10`.
* **No confidence in the output.** The JSON file does not contain the score, and it does not say whether the fallback was used.
* **Vertex order.** Despite its name, `orderCCW()` returns the corners clockwise on screen, starting from the top-most one ([3.5](03-candidates.md#35-a-canonical-vertex-order-orderccw)). For the same reason the self-intersection gate can never reject anything.
* **Line segments.** The optional third generator encloses the four longest segments in a rectangle. Intersecting them would give a true quadrilateral that can follow the perspective.
* **`run_tests.sh`** looks for `data/input/sample.jpg`, which does not exist, so its integration step is always skipped. The unit tests do run.

Continue with [09 Reproducing the figures](09-reproducing.md).
