# 04 · Scoring the candidates

[Tour index](README.md) · previous: [03 Candidates](03-candidates.md) · next: [05 Selection](05-selection.md)

Every quadrilateral proposed in chapter 03 goes through `evalQuad()`. It first applies three **gates** (hard rejections), then combines four **fitness terms** in $[0, 1]$ (one of them can become negative) into a weighted score $S$.

> **In the code** (`src/contour_analysis.cpp`, lines 59 to 85)
> ```cpp
> if (crossSelf(q)) return;
> double A = fabs(cv::contourArea(q));
> if (A < 0.029 * Aimg) return;
> double bF = borderFrac(q, W, H);
> if (bF > 0.476) return;
> double areaFit = 1 - std::abs(A - 0.458 * Aimg) / (0.458 * Aimg);
> double ar = std::max(|q0 q1|, |q1 q2|) / std::min(|q0 q1|, |q1 q2|);
> double ARfit = 1 - std::min(std::abs(ar - 1.414) / 1.0, 1.0);
> double edgeFit = edgeSupport(q, edges);
> double wFit = whiteness(q, gray);
> double score = 0.329 * areaFit + 0.266 * wFit + 0.208 * edgeFit + 0.197 * ARfit;
> ```

## 4.1 The gates

| Gate | Rejects when | Purpose |
|---|---|---|
| self-intersection | `crossSelf(q)`: edges $q_0q_1$ and $q_2q_3$ cross | a bow-tie is not a sheet (cannot happen after `orderCCW()`, see 3.5) |
| minimum area | $`A < 0.029\,A_\text{img}`$ | text blobs, noise, small objects |
| image border | $\text{borderFrac}(q) > 0.476$ | the image frame itself, or regions cut by the frame |

`borderFrac()` is the fraction of the perimeter that lies on the image border: an edge counts when both of its endpoints are within 2 px of the same side of the image ($x < 2$, $x > W - 3$, $y < 2$ or $y > H - 3$).

On `img_1`, 5 of the 14 candidates are rejected, all by the area gate.

## 4.2 The fitness terms

<p align="center"><img src="assets/fig_fitness.svg" alt="The four fitness terms as functions, with the real candidates of img_1 as dots" width="880"></p>

With $r = A / A_\text{img}$ the fraction of the image covered by the candidate:

**Area prior.**

```math
\text{areaFit} = 1 - \frac{\lvert r - 0.458 \rvert}{0.458}
```

It is 1 when the candidate covers 45.8 % of the image, falls linearly to 0 at $r = 0$ and $r = 0.916$, and becomes negative above (down to $-0.183$ at $r = 1$). It encodes the assumption that the sheet fills roughly half of the photo.

**Aspect-ratio prior.**

```math
ar = \frac{\max(\lvert q_0q_1 \rvert, \lvert q_1q_2 \rvert)}{\min(\lvert q_0q_1 \rvert, \lvert q_1q_2 \rvert)}, \qquad \text{ARfit} = 1 - \min\left(\lvert ar - 1.414 \rvert, 1\right)
```

1.414 is $\sqrt 2$, the side ratio of ISO 216 paper (A4, A3, ...). Only two adjacent sides are measured, and perspective changes the apparent ratio, so the prior is approximate.

**Contrast ("whiteness").** With $m_\text{in}$ and $m_\text{out}$ the mean grey levels inside and outside the quadrilateral (computed with `cv::fillConvexPoly` masks):

```math
w = \frac{m_\text{in}}{m_\text{out}}, \quad w \leftarrow \max(w, 1/w), \qquad \text{wFit} = \mathrm{clamp}\left(\frac{w - 1}{0.5}, 0, 1\right)
```

Because $w$ is inverted when it is below 1, the term rewards contrast in either direction: a dark sheet on a light table scores as well as a white sheet on a dark one. It saturates at a ratio of 1.5, which a white sheet on a dark desk exceeds easily: on `img_1` every scored candidate has wFit = 1.

**Edge support.** The first three terms describe a plausible sheet, but none of them looks at where the sides are. This one does. It walks along the four sides pixel by pixel and counts how many of those pixels lie on an edge:

```math
\text{edgeFit} = \frac{\text{side pixels that are on the edge map}}{\text{all side pixels}} \in [0, 1]
```

<p align="center"><img src="assets/fig_support.svg" alt="Two candidates of the same contour walked pixel by pixel: the rectangle has 41 percent of its sides on edges, the selected quadrilateral 100 percent" width="880"></p>

> **In the code** (`src/contour_analysis.cpp`, lines 7 to 22, and `src/document_detector.cpp`, lines 28 to 30)
> ```cpp
> cv::dilate(mag, edgeMap, Mat());          // once per image: 1 px of tolerance
>
> cv::LineIterator it(edges, q[i], q[(i + 1) & 3], 8);
> for (int j = 0; j < it.count; ++j, ++it) {
>     if (**it) ++onEdge;
>     ++n;
> }
> return n ? static_cast<double>(onEdge) / n : 0;
> ```

* The edge map is the closed map of chapter 02, dilated once with a 3 x 3 square. The dilation tolerates a side that runs 1 px beside the edge it follows, which rounding alone can cause.
* `cv::LineIterator` visits the pixels of each side with Bresenham's algorithm and skips the parts of a side that lie outside the image.
* The term needs no normalisation: it is already a fraction.

Drag the corners over the real edge map, and change the tolerance, in [lab 5](playground/labs.html#support).

**Score.**

```math
S = 0.329\,\text{areaFit} + 0.266\,\text{wFit} + 0.208\,\text{edgeFit} + 0.197\,\text{ARfit}
```

The weights sum to 1, so 1 is the highest reachable score.

## 4.3 Two real leaderboards

<p align="center"><img src="assets/fig_scoring.svg" alt="Animated stacked-bar leaderboard of the img_1 candidates" width="880"></p>

On the cluttered scene `img_3` (a business card and a phone next to the sheet) the ranking is similar; the smaller regions are either rejected by the area gate or score at most 0.453:

<p align="center"><img src="assets/fig_scoring_img3.svg" alt="Leaderboard of the img_3 candidates" width="880"></p>

The same tables, with every term and a link between each row and its outline on the image, are in the [playground](playground/index.html) (stage 8).

## 4.4 The edge term decides

In every scene the outer contour of the sheet proposes two candidates: its Douglas-Peucker quadrilateral and its minimum-area rectangle. The quadrilateral is the accurate one, because a rectangle cannot follow the perspective. The score has to tell them apart:

| Scene | Candidate | areaFit | wFit | ARfit | edgeFit | S | IoU |
|---|---|---|---|---|---|---|---|
| `img_1` | `approxPolyDP #9` (selected) | 0.881 | 1.000 | 0.858 | **1.000** | **0.933** | 0.994 |
| | `minAreaRect #9` | 0.973 | 1.000 | 0.877 | **0.413** | 0.845 | 0.901 |
| `img_2` | `approxPolyDP #9` (selected) | 0.858 | 0.950 | 0.755 | **1.000** | **0.892** | 0.991 |
| | `minAreaRect #9` | 0.962 | 0.819 | 0.850 | **0.315** | 0.767 | 0.887 |
| `img_3` | `approxPolyDP #17` (selected) | 0.746 | 1.000 | 0.993 | **1.000** | **0.915** | 0.992 |
| | `minAreaRect #17` | 0.783 | 1.000 | 0.982 | **0.415** | 0.803 | 0.946 |

On `img_1` the sheet covers 40.3 % of the image, below the 45.8 % target, so the larger rectangle earns *more* from areaFit and from ARfit: 0.034 points in total. The edge term answers with $0.208 \times (1 - 0.413) = 0.122$ points in favour of the outline that lies on the edges, and the accurate candidate wins.

Changing one thing at a time shows which term is responsible. The table gives the selected candidate and its IoU; reproduce every row with the sliders of the [playground](playground/index.html):

| Change | `img_1` | `img_2` | `img_3` |
|---|---|---|---|
| none (repository) | `approxPolyDP #9`, 0.994 | `approxPolyDP #9`, 0.991 | `approxPolyDP #17`, 0.992 |
| weight of edgeFit = 0 | `minAreaRect #9`, 0.901 | `minAreaRect #9`, 0.887 | `minAreaRect #17`, 0.946 |
| weight of areaFit = 0 | unchanged | unchanged | unchanged |
| area target = 0.40 or 0.60 | unchanged | unchanged | unchanged |

Without the edge term the rectangle wins everywhere; with it, the choice no longer depends on the exact area prior. The first version of the program behaved like the second row, because of a bug that kept this term at 0 ([chapter 08](08-implementation-notes.md#1-the-edge-term-was-always-zero)).

Three scenes illustrate the mechanism but do not measure accuracy. [Section 9.5](09-reproducing.md#95-measuring-the-detector) does that on 1000 random synthetic photos, and [chapter 08](08-implementation-notes.md#7-a-crisp-picture-can-beat-a-broken-outline) shows a case in which the edge term chooses wrongly.

Continue with [05 Selection](05-selection.md).
