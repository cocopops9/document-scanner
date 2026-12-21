# 07 · Technologies

[Tour index](README.md) · previous: [06 Evaluation and outputs](06-evaluation.md) · next: [08 Implementation notes](08-implementation-notes.md)

## 7.1 Language: C++17

The program is plain C++17 with no dependency other than OpenCV. The features it relies on:

| Feature | Standard | Where | Purpose |
|---|---|---|---|
| `std::filesystem` (`path`, `exists`, `create_directories`, `stem`) | C++17 | `main.cpp`, `file_io`, `visualization` | portable paths and output directories |
| `std::clamp` | C++17 | `contour_analysis.cpp`, `geometry_utils.cpp` | bounding the fitness terms and clipping corners |
| lambdas with `auto` parameters | C++14 | `std::sort`, `std::max_element` comparators | ordering vertices, contours and candidates |
| `std::rotate`, `std::sort`, `std::max_element` | C++98 | `orderCCW()`, `detect()` | canonical order, selection |

`CMakeLists.txt` sets `CMAKE_CXX_STANDARD 17` with `CMAKE_CXX_STANDARD_REQUIRED ON`.

## 7.2 Library: OpenCV 4

OpenCV provides the image containers (`cv::Mat`, `cv::Point2f`, `cv::RotatedRect`), all image operators and most geometric algorithms. The program was verified with OpenCV 4.6 (C++) and 4.10 (OpenCV.js).

| Function | Module | Used in | Role | Chapter |
|---|---|---|---|---|
| `imread`, `imwrite` | imgcodecs | `exec()`, `drawBoxes()` | decode the photo, write the visualisation | 01, 06 |
| `resize` (INTER_AREA) | imgproc | `exec()` | working frame of 600 px | 01, 02 |
| `cvtColor` (BGR2GRAY) | imgproc | `preprocessImage()`, `detect()` | luminance | 02 |
| `createCLAHE`, `CLAHE::apply` | imgproc | `preprocessImage()` | local contrast | 02 |
| `Sobel`, `magnitude`, `minMaxLoc`, `Mat::convertTo` | imgproc, core | `preprocessImage()`, `edgeMean()` | gradient magnitude and rescaling | 02, 08 |
| `threshold` (OTSU) | imgproc | `preprocessImage()` | binary edge map | 02 |
| `morphologyEx` (CLOSE) | imgproc | `preprocessImage()` | close gaps | 02 |
| `findContours` | imgproc | `detect()` | borders of white regions | 03 |
| `approxPolyDP`, `arcLength`, `isContourConvex` | imgproc | `detect()` | quadrilateral candidates | 03 |
| `minAreaRect`, `RotatedRect::points` | imgproc, core | `detect()` | rectangle candidates, fallback | 03, 05 |
| `Canny`, `ximgproc::createFastLineDetector` | imgproc, ximgproc | `detect()` (optional) | segment-based candidate | 03 |
| `contourArea` | imgproc | `evalQuad()`, `IoU()` | polygon areas | 04, 06 |
| `LineIterator` | imgproc | `edgeMean()` | pixels along each side | 04, 08 |
| `fillConvexPoly`, `mean` with mask | imgproc, core | `whiteness()` | mean inside and outside | 04 |
| `intersectConvexConvex` | imgproc | `IoU()` | overlap polygon | 06 |
| `polylines`, `putText` | imgproc | `drawBoxes()` | visualisation | 06 |
| `FileStorage` (FORMAT_JSON) | core | `exec()` | JSON results | 06 |

`ximgproc` belongs to the separate **opencv_contrib** repository. Distribution packages usually ship it separately (`libopencv-contrib-dev` on Debian and Ubuntu); Homebrew's `opencv` formula includes it. Whether the line-segment candidate is compiled depends on the installed OpenCV, as explained in [3.4](03-candidates.md#34-generator-3-optional-line-segments).

## 7.3 Build system: CMake

`CMakeLists.txt` finds OpenCV with `find_package(OpenCV REQUIRED)`, builds one executable, `DocumentScanner`, from the eight sources and links `${OpenCV_LIBS}`. `build.sh` wraps the usual out-of-source build in `build/` (Release, parallel `make`). The `tests/` sub-project is added only when `tests/test_document_scanner.cpp` exists; that file is not in the repository (see [chapter 08](08-implementation-notes.md#10-build-and-test-scripts)).

## 7.4 In the browser: OpenCV.js and WebAssembly

The playground runs the detector client-side:

* **OpenCV.js** is OpenCV compiled to **WebAssembly** with Emscripten, exposing a large subset of the C++ API to JavaScript (`cv.Mat`, `cv.CLAHE`, `cv.findContours`, ...). The playground loads version 4.10.0 from the jsDelivr CDN (npm package `@techstark/opencv-js@4.10.0-release.1`, about 10 MB, cached by the browser).
* **`playground/pipeline.js`** ports `detect()`, `evalQuad()` and their helpers line by line, calling the same OpenCV functions with the same arguments. Helpers that OpenCV.js does not expose are re-implemented and documented in the file: `LineIterator` (Bresenham traversal as in OpenCV, with `clipLine`), `RotatedRect::points` (single precision), `intersectConvexConvex` (Sutherland-Hodgman clipping, which yields the same polygon for convex input) and `cvRound` (round half to even).
* **Validation.** On the three bundled scenes the port selects the same candidate as the C++ program, every candidate has the same status, scores differ by less than $10^{-6}$, final corners by less than $10^{-3}$ px, and IoU agrees to six decimals. The page shows this comparison live ("Matches the C++ program").
* **Limitation.** `ximgproc` is not part of OpenCV.js, so the FastLineDetector candidate is skipped; on the bundled scenes it never wins.

## 7.5 Documentation tooling

* **Animated SVG.** GitHub displays SVG files referenced with `<img>`, including CSS `@keyframes` and SMIL animations, but it never runs scripts in them. All vector figures in `docs/assets/` are therefore script-free.
* **Animated WebP** for the two figures made of real photographs (`hero.webp`, `pipeline.webp`): a lossy codec with alpha and animation support, far smaller than GIF for photographic content.
* **Python 3 with NumPy, Pillow and opencv-python** renders the figures from the data dumped by the C++ tools and checks every number it draws against OpenCV ([chapter 09](09-reproducing.md)).
* **Mermaid** diagrams are rendered natively by GitHub from fenced `mermaid` code blocks.

Continue with [08 Implementation notes](08-implementation-notes.md).
