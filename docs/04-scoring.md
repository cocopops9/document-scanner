# 04 · Scoring the candidates

[Tour index](README.md) · previous: [03 Candidates](03-candidates.md) · next: [05 Selection and refinement](05-selection-refinement.md)

Every quadrilateral proposed in chapter 03 goes through `evalQuad()`. It first applies three **gates** (hard rejections), then combines four **fitness terms** in $[0, 1]$ (one of them can become negative) into a weighted score $S$.

> **In the code** (`src/contour_analysis.cpp`, lines 60 to 86)
> ```cpp
> if (crossSelf(q)) return;
> double A = fabs(cv::contourArea(q));
> if (A < 0.029 * Aimg) return;
> double bF = borderFrac(q, W, H);
> if (bF > 0.476) return;
> double areaFit = 1 - std::abs(A - 0.458 * Aimg) / (0.458 * Aimg);
> double ar = std::max(|q0 q1|, |q1 q2|) / std::min(|q0 q1|, |q1 q2|);
> double ARfit = 1 - std::min(std::abs(ar - 1.414) / 1.0, 1.0);
> double gradFit = medGrad > 1 ? std::clamp(edgeMean(q, eq) / (edgeMean(q, eq) + medGrad), 0.0, 1.0) : 0.5;
> double wFit = whiteness(q, gray);
> double score = 0.329 * areaFit + 0.266 * wFit + 0.208 * gradFit + 0.197 * ARfit;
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

**Edge strength.**

```math
\text{gradFit} = \frac{e}{e + \text{medGrad}}, \qquad e = \text{edgeMean}(q)
```

The intent is to reward quadrilaterals whose sides lie on strong edges. In the current code, however, $e = 0$ for every 8-bit image (the function reads the first byte of a 32-bit float, which is always zero for the small integers a Sobel filter produces), and `medGrad` is 255. The term is therefore identically 0, and 20.8 % of the weight never contributes. The proof and the measurements are in [chapter 08](08-implementation-notes.md#1-the-edge-term-is-always-zero).

**Score.**

```math
S = 0.329\,\text{areaFit} + 0.266\,\text{wFit} + 0.208\,\text{gradFit} + 0.197\,\text{ARfit}
```

The weights sum to 1. With gradFit fixed at 0, the largest reachable score is $0.329 + 0.266 + 0.197 = 0.792$.

## 4.3 Two real leaderboards

<p align="center"><img src="assets/fig_scoring.svg" alt="Animated stacked-bar leaderboard of the img_1 candidates" width="880"></p>

On the cluttered scene `img_3` (a business card and a phone next to the sheet) the ranking is similar; the distractors are either rejected by the area gate or score at most 0.315:

<p align="center"><img src="assets/fig_scoring_img3.svg" alt="Leaderboard of the img_3 candidates" width="880"></p>

The same tables, with every term and a link between each row and its outline on the image, are in the [playground](playground/index.html) (stage 8).

## 4.4 What the scores reward: a measured observation

On all three bundled scenes, the true outline of the sheet is available as a candidate (the Douglas-Peucker quadrilateral of the outer contour), yet a rectangle wins:

| Scene | Selected (score, IoU) | Douglas-Peucker quadrilateral (score, IoU) | FastLineDetector rectangle (score, IoU) |
|---|---|---|---|
| `img_1` | `minAreaRect #9` (0.759, **0.899**) | `approxPolyDP #9` (0.725, **0.994**) | 0.755, 0.906 |
| `img_2` | `minAreaRect #9` (0.702, **0.884**) | `approxPolyDP #9` (0.684, **0.991**) | 0.699, 0.891 |
| `img_3` | `minAreaRect #17` (0.717, **0.945**) | `approxPolyDP #17` (0.707, **0.992**) | 0.716, 0.959 |

(IoU of the Douglas-Peucker quadrilateral measured before refinement.)

The decomposition explains it. On `img_1` the sheet covers $r = 0.403$ of the image, below the 0.458 target, so any larger candidate gains area fitness. The enclosing rectangle of the outer contour covers $r = 0.445$: its areaFit is 0.973 against 0.881, worth $0.329 \times 0.092 = 0.030$ points; the aspect-ratio terms differ by 0.004 and the contrast term is saturated for both. With the edge term inactive, nothing measures whether the sides of the candidate actually lie on the edges of the sheet, so the rectangle that overshoots the tapered side wins by 0.034.

Scope of the observation: it is measured on three synthetic scenes in which the sheet covers 34 % to 40 % of the frame. On photographs where the sheet covers more than 45.8 % of the image, the area prior pushes the other way and favours the smaller candidate. The original photographs are not in the repository, so the effect on them cannot be quantified here.

The hypothesis can be tested by changing one thing at a time. These runs use the JavaScript port of the playground (same results as the C++ program at default settings) and report the selected candidate and its IoU:

| Change | `img_1` | `img_2` | `img_3` |
|---|---|---|---|
| none (repository) | `minAreaRect #9`, 0.899 | `minAreaRect #9`, 0.884 | `minAreaRect #17`, 0.945 |
| weight of areaFit = 0 | `minAreaRect #8`, 0.914 | `approxPolyDP #8`, 0.983 | `approxPolyDP #17`, 0.987 |
| area target = 0.40 | `approxPolyDP #9`, 0.984 | `approxPolyDP #9`, 0.982 | `minAreaRect #17`, 0.945 |
| edgeMean reads the float value | unchanged, 0.899 | unchanged, 0.884 | unchanged, 0.945 |

The last row is informative too. Even when `edgeMean()` reads the actual float, the filter it uses, `Sobel(eq, sob, CV_32F, 1, 1)`, is the mixed second derivative $\partial^2 I / \partial x \partial y$, which responds to corners and texture rather than to straight edges; normalised by 255, gradFit stays between 0.03 and 0.09 and barely separates the candidates. Reproduce every row in the [playground](playground/index.html) with the sliders and the what-if switches.

Continue with [05 Selection and refinement](05-selection-refinement.md).
