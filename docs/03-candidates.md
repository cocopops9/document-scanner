# 03 · Candidate generation

[Tour index](README.md) · previous: [02 Preprocessing](02-preprocessing.md) · next: [04 Scoring](04-scoring.md)

`detect()` does not search for "the" document directly. It proposes many quadrilaterals, scores each of them (chapter 04) and keeps the best. This chapter covers how the proposals are made and how their vertices are put in a canonical order.

## 3.1 Contours: Suzuki-Abe border following

> **In the code** (`src/document_detector.cpp`, line 22)
> ```cpp
> cv::findContours(mag, C, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
> ```

`cv::findContours` implements the border-following algorithm of Suzuki and Abe (1985). It scans the binary image in raster order; whenever it meets a pixel that starts a border not yet visited (either the outer border of a white region or the border of a hole inside it), it walks along that border, labelling it, until it returns to the starting pixel. Every border becomes one contour: a closed sequence of 8-connected pixel coordinates.

* **`RETR_LIST`** returns all borders, outer and inner, as a flat list without the nesting hierarchy. Because the outline of the sheet is a white band of a few pixels, it produces **two** contours: the outer side and the inner side of the band. On `img_1` these are contours #9 (185 points, outer) and #8 (176 points, inner); the other eight trace text blobs and the picture.
* **`CHAIN_APPROX_SIMPLE`** removes the intermediate points of horizontal, vertical and diagonal runs and keeps only their end points. The outline of a sheet, which is straight on long stretches, compresses well.

Every contour is then passed to two candidate generators.

## 3.2 Generator 1: Douglas-Peucker simplification

<p align="center"><img src="assets/fig_dp.svg" alt="Douglas-Peucker recursion on the real outer contour, with the epsilon band" width="860"></p>

> **In the code** (`src/document_detector.cpp`, lines 31 to 41)
> ```cpp
> cv::approxPolyDP(cont, ap, 0.005 * cv::arcLength(cont, true), true);
> if (ap.size() == 4 && cv::isContourConvex(ap)) { ... orderCCW(q); evalQuad(q, ...); }
> ```

The Ramer-Douglas-Peucker algorithm (Ramer, 1972; Douglas and Peucker, 1973) replaces a polyline by a subset of its vertices such that no removed vertex is farther than $\varepsilon$ from the simplified line:

1. connect the first and last point of the chain with a chord;
2. find the intermediate point $p$ farthest from the chord, at distance

   ```math
   d = \frac{\lvert (B - A) \times (p - A) \rvert}{\lVert B - A \rVert};
   ```

3. if $d > \varepsilon$, keep $p$ and recurse on both halves; otherwise replace the whole chain by the chord.

For a **closed** contour there is no natural first point. OpenCV first looks for two approximately farthest-apart points (it repeats "take the point farthest from the current one" a few times), splits the contour there and simplifies both halves.

The tolerance scales with the size of the contour: $\varepsilon = 0.005 \cdot \text{perimeter}$. For contour #9 the perimeter is 1375.5 px, so $\varepsilon = 6.88$ px, and six recursion steps reduce 185 points to the four corners of the sheet. The figure replays those steps; the script that drew it asserts that its four vertices are exactly the ones returned by `cv::approxPolyDP`.

A result becomes a candidate only if it has **exactly four vertices** and `cv::isContourConvex` is true. Text blobs, whose simplified outlines have more vertices, are discarded here. Experiment with $\varepsilon$, or draw your own curve, in [lab 2](playground/labs.html#dp).

## 3.3 Generator 2: minimum-area enclosing rectangle

<p align="center"><img src="assets/fig_minarearect.svg" alt="Rotating calipers: one enclosing rectangle per hull edge, the smallest highlighted" width="860"></p>

> **In the code** (`src/document_detector.cpp`, lines 44 to 52)
> ```cpp
> cv::RotatedRect rr = cv::minAreaRect(cont);
> rr.points(r);           // 4 corners
> orderCCW(q); evalQuad(q, ...);
> ```

Every contour, whatever its shape, also yields the rotated rectangle of minimum area that encloses it. `cv::minAreaRect` computes the convex hull of the points and then applies the **rotating calipers** technique (Toussaint, 1983). It relies on a theorem of Freeman and Shapira (1975): the minimum-area enclosing rectangle of a convex polygon has one side collinear with an edge of the polygon. It is therefore enough to try one rectangle per hull edge, each obtained by projecting the hull on the edge direction and on its normal:

```math
\text{area}(e) = \left(\max_i u_e \cdot p_i - \min_i u_e \cdot p_i\right)\left(\max_i v_e \cdot p_i - \min_i v_e \cdot p_i\right),
```

where $u_e$ is the unit vector along edge $e$ and $v_e$ its normal. Rotating calipers visit the edges in order and update the four extreme points incrementally, which gives $O(h)$ time for a hull of $h$ vertices.

For contour #9 the hull has 24 edges; the smallest rectangle measures 394.1 x 305.2 px (area 120 272.7 px²). The figure compares it with the Douglas-Peucker quadrilateral (dashed): a rectangle cannot follow the perspective taper of the sheet, so it overshoots on one side. In chapter 04 you will see that this overshooting rectangle nevertheless receives the highest score. Drag points around in [lab 3](playground/labs.html#calipers).

## 3.4 Generator 3 (optional): line segments

When the installed OpenCV provides the contrib module `ximgproc`, a third candidate is added:

> **In the code** (`src/document_detector.cpp`, lines 54 to 87)
> ```cpp
> cv::Canny(eq, edges, 50, 150);
> auto fld = cv::ximgproc::createFastLineDetector();
> fld->detect(edges, segs);
> // sort by length, keep the 4 longest, minAreaRect of their 8 end points
> ```

1. **Canny** (Canny, 1986) finds thin edges in the CLAHE image with hysteresis thresholds 50 and 150.
2. The **Fast Line Detector** (Lee et al., 2014) groups edge pixels into straight segments.
3. The four longest segments are kept, and the minimum-area rectangle of their eight end points becomes one candidate.

Three remarks, verified on the code and on the installed headers:

* The branch is compiled whenever the macro `HAVE_OPENCV_XIMGPROC` is defined. `opencv2/opencv.hpp` includes `opencv2/opencv_modules.hpp`, which defines it for every module OpenCV was built with, so the branch is active whenever contrib is installed, independently of the check in `CMakeLists.txt`.
* The code comment says "Line segment detection + RANSAC", but no RANSAC (random sample consensus) step exists: the four longest segments are used as they are.
* This candidate is a rectangle as well, so it shares the limitation of 3.3. On `img_1` it scores 0.755, second after the winner. OpenCV.js does not include `ximgproc`, so the playground skips this generator; on the bundled scenes it never wins, which is why the playground still reproduces the C++ result.

## 3.5 A canonical vertex order: `orderCCW()`

<p align="center"><img src="assets/fig_order.svg" alt="orderCCW on the real approxPolyDP output: centroid, angles, sorting, rotation to the top-most vertex" width="860"></p>

> **In the code** (`src/geometry_utils.cpp`, lines 5 to 30)
> ```cpp
> Point2f c = mean of the 4 points;
> std::sort(q.begin(), q.end(), by atan2(p.y - c.y, p.x - c.x));
> rotate so that the point with the smallest y (ties: smallest x) is first;
> ```

Candidates come out of the generators in arbitrary order. `orderCCW()` makes the order canonical:

1. compute the vertex centroid $c$;
2. sort the vertices by the angle $`\mathrm{atan2}(y - c_y,\, x - c_x)`$, ascending;
3. rotate the sequence so that the top-most vertex (smallest $y$, ties broken by smallest $x$) is first.

Two properties are worth knowing precisely:

* **Direction.** Image coordinates have $y$ pointing down, so ascending angle visits left, top, right, bottom: the order is **clockwise on screen**. It is counter-clockwise only in a mathematical frame with $y$ up, which explains the function's name.
* **Index 0 is the top-most vertex, not necessarily the top-left one.** On `img_1` the sheet is rotated so that its top-right corner is the highest point, so $q_0$ is the top-right corner.

The order matters because the scorer measures the aspect ratio from $\lvert q_0 q_1 \rvert$ and $\lvert q_1 q_2 \rvert$, which must be two adjacent sides, and because `crossSelf()` tests whether the opposite edges $q_0 q_1$ and $q_2 q_3$ cross.

**`crossSelf()` cannot fire after `orderCCW()`.** For four points that are not collinear, the vertex centroid lies in the interior of their convex hull, so every angular gap between consecutive sorted vertices is smaller than $\pi$. The triangles $(c, q_i, q_{i+1})$ then have disjoint interiors and the polygon is star-shaped with respect to $c$, hence simple. Every candidate goes through `orderCCW()` before `evalQuad()`, so the self-intersection gate never rejects anything in practice; the stage dumps of all three scenes confirm it (0 rejections of that kind). Play with four draggable corners in [lab 4](playground/labs.html#order).

## References

* S. Suzuki and K. Abe, "Topological structural analysis of digitized binary images by border following", *Computer Vision, Graphics, and Image Processing*, 30(1), 1985.
* U. Ramer, "An iterative procedure for the polygonal approximation of plane curves", *Computer Graphics and Image Processing*, 1(3), 1972.
* D. H. Douglas and T. K. Peucker, "Algorithms for the reduction of the number of points required to represent a digitized line or its caricature", *Cartographica*, 10(2), 1973.
* H. Freeman and R. Shapira, "Determining the minimum-area encasing rectangle for an arbitrary closed curve", *Communications of the ACM*, 18(7), 1975.
* G. T. Toussaint, "Solving geometric problems with the rotating calipers", *Proc. IEEE MELECON*, 1983.
* J. Canny, "A computational approach to edge detection", *IEEE Trans. Pattern Analysis and Machine Intelligence*, 8(6), 1986.
* J. H. Lee, S. Lee, G. Zhang, J. Lim, W. K. Chung and I. H. Suh, "Outdoor place recognition in urban environments using straight lines", *Proc. IEEE ICRA*, 2014.

Continue with [04 Scoring](04-scoring.md).
