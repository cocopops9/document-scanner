# 08 · Implementation notes

[Tour index](README.md) · previous: [07 Technologies](07-technologies.md) · next: [09 Reproducing the figures](09-reproducing.md)

This chapter lists places where the behaviour of the current code differs from what its names, comments or the previous README suggest. Every item gives the observation, the evidence (a proof, a measurement, or both), its consequence, and a possible change. **None of these changes has been applied**: the documentation describes the code as it is. Measurements use the tools of [chapter 09](09-reproducing.md) on the three bundled scenes, with OpenCV 4.6 on x86-64 Linux.

## 1. The edge term is always zero

**Observation.** `edgeMean()` returns 0 for every 8-bit input image, so `gradFit` is 0 for every candidate and the weight 0.208 never contributes to the score.

> `src/contour_analysis.cpp`, lines 8 to 18
> ```cpp
> Mat sob;
> cv::Sobel(eq, sob, CV_32F, 1, 1);
> cv::LineIterator it(sob, q[i], q[(i + 1) & 3], 8);
> s += static_cast<double>((*it)[0]); // Remove abs since uchar is always positive
> ```

**Proof.** `*it` is a `uchar*` to the first byte of the current pixel, so `(*it)[0]` reads one byte of the 4-byte float, not the float. The 3 x 3 kernel of `Sobel(..., 1, 1)` has entries in $`\{-1, 0, 1\}`$ with four non-zero coefficients, so on an 8-bit image every output is an integer $n$ with $\lvert n \rvert \le 4 \cdot 255 = 1020 < 2^{10}$. In IEEE 754 single precision, such an integer has an exponent of at most 9, so only the top 9 of the 23 fraction bits can be non-zero and the low 14 bits are zero; $0.0$ is stored as four zero bytes. On a little-endian machine (x86-64, ARM64) byte 0 is the least significant byte of the fraction, hence always 0.

**Measurement.** On `img_1`, all 270 000 values of the Sobel image have a zero first byte, and `edgeMean()` returns exactly 0 for every candidate of every scene (`gradFit = 0.000` in all leaderboards).

**Consequence.** The score reduces to $`0.329\,\text{areaFit} + 0.266\,\text{wFit} + 0.197\,\text{ARfit}`$, with a maximum of 0.792. Nothing in the score checks that the sides of a candidate lie on image edges, which contributes to the effect described in [4.4](04-scoring.md#44-what-the-scores-reward-a-measured-observation). On a big-endian machine byte 0 would hold the sign and exponent instead, so the result is also platform-dependent.

**Possible change.** Read the float (`sob.at<float>(it.pos())`) and take its absolute value. Note that this alone barely matters: the playground's what-if switch does exactly this, and the selection does not change on any scene, because the mixed derivative $\partial^2 I / \partial x \partial y$ responds to corners and texture rather than to straight edges. Sampling a first-derivative magnitude (for example the `mag` image of `preprocessImage()` before thresholding) along the sides would measure what the comment intends.

## 2. medGrad is a constant

**Observation.** `preprocessImage()` collects the non-zero pixels of the closed edge map and returns `v[v.size() / 2]`. The map is binary at that point, so the value is 255 whenever an edge pixel exists (0 otherwise). The vector is not sorted, so the code would not return the median even for non-binary data.

**Measurement.** `medGrad = 255` on all three scenes.

**Consequence.** `gradFit = e / (e + 255)`: the normalisation does not adapt to the image.

**Possible change.** Compute the median, with `std::nth_element`, over the non-thresholded magnitude.

## 3. The refinement rotates the quadrilateral

**Observation.** The block commented "Refine ±2 px if border safe" moves the two endpoints of each edge in opposite directions along its outward normal, which turns the edge about its midpoint. The four contributions add up to a rotation, not an offset.

**Measurement** (`img_1`): every corner moves by 2.83 px; the quadrilateral turns by 0.645° counter-clockwise on screen; the area changes by +0.01 %; IoU goes from 0.901 to 0.899. The same small loss occurs on `img_2` (0.887 to 0.884) and `img_3` (0.946 to 0.945). See [5.3](05-selection-refinement.md#53-the-2-px-refinement).

**Possible change.** If an outward offset is intended, apply `+2n` to both endpoints and recompute the corners as intersections of the shifted edges. On the bundled scenes this would lower IoU further (0.899 to 0.878 on `img_1`), because the selected rectangles already overshoot; removing the step is the neutral option.

## 4. The area prior favours enclosing rectangles

**Observation.** On all three scenes the true outline (`approxPolyDP` of the outer contour, IoU 0.991 to 0.994) loses to the minimum-area rectangle of the same contour (IoU 0.884 to 0.945), by 0.010 to 0.034 points of score.

**Evidence and analysis.** [Chapter 04, section 4.4](04-scoring.md#44-what-the-scores-reward-a-measured-observation), including controlled changes of one parameter at a time.

**Possible change.** Restore an informative edge term (item 1), or add a term that measures how well each side follows the contour, for example the mean distance from the contour points to the candidate's sides.

## 5. Vertex order and the self-intersection gate

**Observation.** `orderCCW()` produces an order that is clockwise on screen and starts at the top-most vertex (not necessarily the top-left one). After this ordering, `crossSelf()` can never return true for non-degenerate input.

**Proof.** See [3.5](03-candidates.md#35-a-canonical-vertex-order-orderccw). **Measurement:** zero "self-intersecting" rejections on all scenes.

**Consequence.** None for correctness; the name may mislead a reader who expects a counter-clockwise, top-left-first order (for example when matching corners one by one with ground truth).

## 6. The line-segment branch

**Observation.** The branch guarded by `#ifdef HAVE_OPENCV_XIMGPROC` is compiled whenever the installed OpenCV was built with `ximgproc`, because `opencv2/opencv.hpp` includes `opencv2/opencv_modules.hpp`, which defines that macro (line 65 of the header on the test system). The `add_definitions` in `CMakeLists.txt` is therefore redundant. The comment mentions RANSAC, but the code takes the four longest segments without any robust fitting.

**Measurement.** A build without the `-D` flag still generated the `FastLineDetector` candidate on all scenes.

**Possible change.** Rename the comment, or implement the intended robust fit (for example, intersecting four lines fitted with RANSAC to segment groups would produce a true quadrilateral instead of a rectangle).

## 7. Empty edge map

**Observation.** If `findContours` returns no contour (for example on a uniform image), the fallback calls `std::max_element` on an empty vector and dereferences the returned end iterator: undefined behaviour, in practice a crash or garbage corners.

**Possible change.** Return the image frame, or an empty result, when `C` is empty.

## 8. Command-line edge cases

* `DocumentScanner --dataset` without a directory reads `argv[2]`, which is the terminating null pointer; constructing a `std::filesystem::path` from it is undefined behaviour.
* In single-image mode, `../data/ground_truth/coordinates.txt` (relative to the current directory) has priority over the `GT` argument. When it exists but has no line for the image, a placeholder square (0,0) to (100,100) is used as ground truth and the printed IoU is meaningless ([6.2](06-evaluation.md#62-where-the-ground-truth-comes-from)).
* The dataset mode only looks for `img_1` to `img_10`.

## 9. Output coordinates

**Observation.** `_predc.txt`, the JSON file and the visualisation use the working frame (longer side 600 px), not the original photo. `saveTxt()` truncates coordinates with `(int)`.

**Consequence.** To compare with ground truth in original pixels, divide by $s = 600 / \max(\text{cols}, \text{rows})$; expect up to 1 px of truncation error in the working frame, that is up to $1/s$ px in the original.

## 10. Build and test scripts

* `tests/CMakeLists.txt` builds `tests/test_document_scanner.cpp`, which is not in the repository. Before this documentation change, `cmake` stopped with "Cannot find source file: test_document_scanner.cpp", so **no build was possible**. The root `CMakeLists.txt` now adds `tests/` only when that file exists; this is the only change made to the build. The `.gitignore` pattern `test_*` matches the file name, which is a plausible reason why it was never committed (not verifiable from the history).
* `run_tests.sh` passes a `--validate` flag that `main()` does not know, and looks for `data/input/sample.jpg`, which does not exist, so its integration step is always skipped; `ctest` finds no test.

## 11. Performance

**Observation.** Each call to `evalQuad()` computes `edgeMean()` twice, and each `edgeMean()` recomputes a Sobel filter of the whole image; `whiteness()` allocates two full-size masks and takes two masked means. The cost is therefore proportional to (number of candidates) x (number of pixels).

**Measurement.** 14 to 23 candidates per scene; a complete single-image run (process start, PNG decoding, detection, writing three files) takes 0.13 to 0.22 s.

**Possible change.** Compute the Sobel image once per photo, call `edgeMean()` once per candidate, and restrict the whiteness masks to the candidate's bounding box plus a margin.

## 12. Portability

`include/geometry_utils.h` declares `namespace fs = std::filesystem;` without including `<filesystem>`, and `src/geometry_utils.cpp` uses `std::cerr` without `<iostream>`. Both compile only because OpenCV's headers include them transitively, which other OpenCV versions or compilers need not do.

## 13. Documentation drift

The previous README described "perspective correction", which is not implemented (there is no `warpPerspective`), listed `tests/test_document_scanner.cpp` in the project tree, and reported "0.84+" average IoU. The images behind that figure are not in the repository, so it cannot be reproduced; on the three bundled synthetic scenes the mean IoU is 0.909.

Continue with [09 Reproducing the figures](09-reproducing.md).
