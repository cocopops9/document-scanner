# 05 · Selection, fallback, refinement and clipping

[Tour index](README.md) · previous: [04 Scoring](04-scoring.md) · next: [06 Evaluation and outputs](06-evaluation.md)

## 5.1 Selection with a threshold

> **In the code** (`src/document_detector.cpp`, lines 89 to 98)
> ```cpp
> auto top = *std::max_element(list.begin(), list.end(), [](auto &a, auto &b) { return a.sc < b.sc; });
> if (top.sc >= 0.3) best = top.q;
> ```

The candidate with the highest score is accepted if $S \ge 0.3$. When several candidates share the maximum, `std::max_element` returns the first one in generation order (all Douglas-Peucker candidates come before all rectangles). The threshold matters only for weak scenes: on `img_1` the winner scores 0.759, and the weakest scored candidate already reaches 0.294.

## 5.2 Fallback

> **In the code** (`src/document_detector.cpp`, lines 100 to 110)
> ```cpp
> auto &big = *std::max_element(C.begin(), C.end(), by |contourArea|);
> cv::RotatedRect rr = cv::minAreaRect(big);
> ```

If no candidate passes the gates, or the best score is below 0.3, the result is the minimum-area rectangle of the contour with the largest area. This guarantees an answer whenever at least one contour exists. When the edge map has no contour at all (for example a uniform image), `C` is empty and `max_element` returns `C.end()`, which the code then dereferences: undefined behaviour ([chapter 08](08-implementation-notes.md#7-empty-edge-map)).

## 5.3 The "±2 px" refinement

<p align="center"><img src="assets/fig_refine.svg" alt="Measured displacement of the four corners during refinement, magnified 20 times" width="860"></p>

> **In the code** (`src/document_detector.cpp`, lines 112 to 126)
> ```cpp
> // Refine ±2 px if border safe
> if (borderFrac(best, W, H) < 0.2) {
>     for (int i = 0; i < 4; i++) {
>         auto d = best[(i + 1) & 3] - best[i];
>         double L = cv::norm(d);
>         if (L > 0) {
>             cv::Point2f n(d.y / L, -d.x / L);
>             best[i] -= 2 * n;
>             best[(i + 1) & 3] += 2 * n;
>         }
>     }
> }
> ```

For a quadrilateral ordered clockwise on screen (chapter 03), $n = (d_y, -d_x)/L$ is the **outward** unit normal of edge $i$. An outward offset of the edge would move both endpoints by $+2n$. The code instead moves the start point by $-2n$ and the end point by $+2n$: each edge turns about its midpoint. Summed over the four edges, vertex $q_i$ moves by approximately

```math
\Delta q_i \approx 2\,(n_{i-1} - n_i),
```

which, for a near-rectangle, is a vector of length $2\sqrt 2 \approx 2.83$ px tangent to a circle around the centre. The net effect is a small **rotation**, not a dilation.

Measured on `img_1` (the figure shows the vectors magnified 20 times):

| Quantity | Value |
|---|---|
| displacement per vertex | 2.83 px (all four) |
| rotation of the quadrilateral | 0.645°, counter-clockwise on screen |
| area before, after | 120 272.7 px², 120 288.8 px² (+0.01 %) |
| IoU with the ground truth, before and after | 0.901, 0.899 (the same small loss on `img_2` and `img_3`: 0.887 to 0.884, 0.946 to 0.945) |

The loop also updates `best` in place, so edge $i+1$ is computed from a vertex already moved by edge $i$; this changes the result by a fraction of a pixel. The refinement is skipped when 20 % or more of the perimeter lies on the image border, to avoid pushing corners out of the image.

What an outward offset would do instead can be seen in the playground (what-if switch "Outward refinement"): on the bundled scenes it **lowers** IoU (0.899 to 0.878 on `img_1`), because the selected rectangle already overshoots the sheet (chapter 04). Explore both variants with draggable corners in [lab 5](playground/labs.html#refine).

## 5.4 Clipping

> **In the code** (`src/geometry_utils.cpp`, lines 42 to 46, called at the end of `detect()` and again in `exec()`)
> ```cpp
> p.x = std::clamp(p.x, 0.f, (float)(W - 1));
> p.y = std::clamp(p.y, 0.f, (float)(H - 1));
> ```

Rectangles from `minAreaRect` can extend beyond the image (a contour touching the border yields a rectangle partly outside). Each coordinate is clamped independently to the image, which moves an outside corner to the nearest point of the image rectangle; the quadrilateral can therefore change shape slightly when it was partly outside.

Continue with [06 Evaluation and outputs](06-evaluation.md).
