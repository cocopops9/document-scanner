# 02 · Preprocessing: from a photo to an edge map

[Tour index](README.md) · previous: [01 Overview](01-overview.md) · next: [03 Candidates](03-candidates.md)

`preprocessImage()` turns the resized colour image into a binary map in which the outline of the sheet is a thin, closed band of white pixels. It also returns the contrast-enhanced grey image `eq`, which the scorer reuses later.

> **In the code** (`src/image_preprocessing.cpp`, lines 6 to 40)
> ```cpp
> cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
> cv::createCLAHE(3.875, cv::Size(9, 9))->apply(gray, eq);
> cv::Sobel(eq, sx, CV_32F, 1, 0);
> cv::Sobel(eq, sy, CV_32F, 0, 1);
> cv::magnitude(sx, sy, mag);
> cv::minMaxLoc(mag, 0, &mx);
> mag.convertTo(mag, CV_8U, 255.0 / (mx + 1e-3));
> cv::threshold(mag, mag, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
> cv::morphologyEx(mag, mag, cv::MORPH_CLOSE, Mat(), {-1, -1}, 4);
> ```

| Stage | Result on `img_1` |
|---|---|
| grey | 8-bit luminance |
| CLAHE | local contrast enhanced, background texture amplified |
| gradient | rescaled to 0..255; maximum raw magnitude 729.6 |
| Otsu | t* = 79; 11.4 % of the pixels become edge pixels |
| closing | outline of the sheet closed, text fused into blobs |

## 2.1 Resizing with INTER_AREA

Before preprocessing, `exec()` shrinks the photo so that its longer side is 600 px (chapter 01). `cv::INTER_AREA` computes each output pixel as the area-weighted mean of the input pixels it covers. For down-scaling this is a box filter followed by sampling, which suppresses the aliasing that point-sampling interpolators (nearest, bilinear) produce on fine textures such as printed text.

## 2.2 Grayscale

`COLOR_BGR2GRAY` computes the luma of ITU-R BT.601:

```math
Y = 0.299\,R + 0.587\,G + 0.114\,B
```

The detector never uses colour again. A consequence is that a white sheet on a surface of a different hue but similar luminance is hard to separate.

## 2.3 CLAHE: Contrast Limited Adaptive Histogram Equalisation

<p align="center"><img src="assets/fig_clahe.svg" alt="CLAHE on one real tile: histogram, clipping, redistribution and the resulting look-up table" width="860"></p>

**Idea.** Global histogram equalisation maps grey levels through the cumulative histogram, which spreads frequent levels apart. Doing it per tile adapts the mapping to local content (Pizer et al., 1987); limiting the slope of the mapping prevents noise in flat regions from being amplified without bound (Zuiderveld, 1994).

**Algorithm, as OpenCV implements it.**

1. Pad the image by reflection until its size is a multiple of the grid (here 9 x 9): 450 x 600 becomes 450 x 603 and each tile is 50 x 67 px, so $N_t = 3350$ pixels per tile.
2. For each tile, compute the histogram $h(k)$ and the clip limit

   ```math
   \beta = \max\left(\left\lfloor \frac{c\,N_t}{256} \right\rfloor, 1\right) = \left\lfloor \frac{3.875 \cdot 3350}{256} \right\rfloor = 50 .
   ```

3. Clip every bin at $\beta$, sum the excess $E = \sum_k \max(h(k) - \beta, 0)$, add $\lfloor E/256 \rfloor$ to every bin and spread the remaining $E \bmod 256$ counts one per bin at regular steps.
4. The tile's look-up table is the scaled cumulative sum of the clipped histogram $h'$:

   ```math
   T(k) = \mathrm{round}\left(\frac{255}{N_t} \sum_{j \le k} h'(j)\right).
   ```

   Since $h'(k) \le \beta + \lceil E/256 \rceil$, the slope of $T$ is bounded: this is the "contrast limit".
5. Each output pixel blends the tables of its four nearest tile centres bilinearly, so no tile borders appear.

The figure shows tile (6, 1), which contains the left border of the sheet: two peaks (desk and paper) are clipped, and the resulting curve stretches the grey levels between them while staying almost linear elsewhere. The script that drew it checks that the table reproduces OpenCV's output at the centre of the tile.

**Effect on this image.** The edge of the sheet gets stronger, and so does the grain of the desk (visible as horizontal streaks in stage 3 of the [playground](playground/index.html)). Later stages must cope with that texture.

## 2.4 Sobel derivatives and gradient magnitude

<p align="center"><img src="assets/fig_sobel.svg" alt="A 3x3 Sobel window sliding over a real 7x7 patch, with Gx, Gy and the rescaled magnitude" width="860"></p>

The Sobel operator estimates the image derivatives with two 3 x 3 kernels that combine a central difference with a [1, 2, 1] smoothing in the perpendicular direction:

```math
K_x = \begin{pmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{pmatrix}, \qquad K_y = K_x^{\mathsf T}, \qquad G_x = K_x * I,\; G_y = K_y * I .
```

The gradient magnitude is $\lvert G \rvert = \sqrt{G_x^2 + G_y^2}$, computed in 32-bit float. It is large where the intensity changes quickly, regardless of direction. Outside the image, OpenCV reads mirrored pixels (`BORDER_REFLECT_101`).

The magnitude is then rescaled to 8 bits by the global maximum:

```math
g = \mathrm{round}\left(\lvert G \rvert \cdot \frac{255}{\max \lvert G \rvert + 10^{-3}}\right).
```

On `img_1`, $\max \lvert G \rvert = 729.6$. The figure computes each value by hand from the real pixels and the script asserts that $G_x$, $G_y$ and $g$ equal OpenCV's results. In the playground, hover over stage 4 to do the same for any pixel.

## 2.5 Otsu's threshold

<p align="center"><img src="assets/fig_otsu.svg" alt="Threshold sweep over the real gradient histogram with the between-class variance curve" width="860"></p>

Otsu's method (Otsu, 1979) chooses the threshold that separates a histogram into two classes with maximal **between-class variance**. With $p_k$ the fraction of pixels with value $k$:

```math
\omega_0(t) = \sum_{k \le t} p_k, \qquad \mu(t) = \sum_{k \le t} k\,p_k, \qquad \mu_T = \mu(255),
```

```math
\sigma_B^2(t) = \frac{\left(\mu_T\,\omega_0(t) - \mu(t)\right)^2}{\omega_0(t)\,\left(1 - \omega_0(t)\right)} = \omega_0\,\omega_1\,(\mu_0 - \mu_1)^2, \qquad t^\ast = \arg\max_t \sigma_B^2(t).
```

Maximising $\sigma_B^2$ is equivalent to minimising the within-class variance, because their sum is the constant total variance. With `THRESH_BINARY`, pixels with $g > t^\ast$ become 255.

On `img_1` the histogram is dominated by near-zero gradients (flat paper and flat desk); $t^\ast = 79$ marks 11.4 % of the pixels as edges. Try other thresholds in [lab 1](playground/labs.html#otsu).

## 2.6 Morphological closing

<p align="center"><img src="assets/fig_closing.svg" alt="Four dilations then four erosions on a real crop of the Otsu mask" width="860"></p>

With $A$ the set of white pixels and $B$ the 3 x 3 square (the default kernel when an empty `Mat()` is passed):

* dilation $A \oplus B$ turns a pixel on if any pixel of its 3 x 3 neighbourhood is on;
* erosion $A \ominus B$ keeps a pixel on only if all 9 neighbours are on;
* closing is $A \bullet B = (A \oplus B) \ominus B$.

With `iterations = 4`, OpenCV dilates four times and then erodes four times. Four successive dilations by a 3 x 3 square equal one dilation by a 9 x 9 square, so the operation is a closing with a 9 x 9 square: it fills background gaps narrower than about 9 px and never removes foreground. The figure verifies this on a real crop: the final frame is identical to the program's output. Pixels outside the image are ignored (OpenCV's default border value for morphology), which the script also checks on the whole image.

Two effects matter for the next stage: the outline of the sheet becomes a closed band (gaps caused by low contrast or blur are bridged), and the outlines of text strokes fuse into solid blobs, which produce a few extra contours instead of hundreds of small ones.

## 2.7 The "median gradient"

After closing, `preprocessImage()` returns a value called `medGrad`, used later by the gradient term of the score:

> **In the code** (`src/image_preprocessing.cpp`, lines 26 to 39)
> ```cpp
> std::vector<uchar> v;
> for (...) if (mag.at<uchar>(r, c)) v.push_back(mag.at<uchar>(r, c));
> return v.empty() ? 0 : v[v.size() / 2];
> ```

Two facts follow directly from the code. `mag` is binary at this point, so every collected value is 255 and `medGrad` is 255 whenever at least one edge pixel exists (0 otherwise). And the vector is not sorted, so even for non-binary data the element at `size()/2` would be the middle element in raster order, not the median. On every scene in this repository, `medGrad = 255`. See [chapter 08](08-implementation-notes.md#2-medgrad-is-a-constant).

## References

* N. Otsu, "A threshold selection method from gray-level histograms", *IEEE Trans. Systems, Man, and Cybernetics*, 9(1), 1979.
* S. M. Pizer et al., "Adaptive histogram equalization and its variations", *Computer Vision, Graphics, and Image Processing*, 39(3), 1987.
* K. Zuiderveld, "Contrast limited adaptive histogram equalization", in *Graphics Gems IV*, Academic Press, 1994.
* I. Sobel and G. Feldman, "A 3x3 isotropic gradient operator for image processing", presented at the Stanford AI Project, 1968.
* J. Serra, *Image Analysis and Mathematical Morphology*, Academic Press, 1982.

Continue with [03 Candidate generation](03-candidates.md).
