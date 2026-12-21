# A guided tour of document-scanner

This folder explains, in pipeline order, every algorithm and technology used by the program, and shows each of them at work on real data. Read the chapters in sequence: each one consumes exactly what the previous one produced.

<p align="center"><img src="assets/pipeline.webp" alt="The nine stages of the pipeline, shown on a real run" width="860"></p>

## Learning path

```mermaid
flowchart LR
    A["01 Overview<br/>problem, modules,<br/>coordinate frames"] --> B["02 Preprocessing<br/>resize, CLAHE, Sobel,<br/>Otsu, closing"]
    B --> C["03 Candidates<br/>contours, Douglas-Peucker,<br/>minAreaRect, vertex order"]
    C --> D["04 Scoring<br/>gates, fitness terms,<br/>weights, leaderboard"]
    D --> E["05 Selection<br/>threshold, fallback,<br/>clipping"]
    E --> F["06 Evaluation and outputs<br/>IoU, ground truth,<br/>files written"]
    F --> G["07 Technologies"]
    G --> H["08 Implementation notes"]
    H --> I["09 Reproducing the figures"]
```

| # | Chapter | What you will understand | Main figures |
|---|---------|--------------------------|--------------|
| 01 | [Overview](01-overview.md) | What the program computes, how the modules call each other, which coordinate frame every number lives in | module map, coordinate frames |
| 02 | [Preprocessing](02-preprocessing.md) | How a colour photo becomes a binary edge map: INTER_AREA resizing, CLAHE, Sobel gradients, Otsu's threshold, morphological closing | CLAHE tile, Sobel patch, Otsu sweep, closing crop |
| 03 | [Candidate generation](03-candidates.md) | How quadrilaterals are proposed: Suzuki-Abe contour following, Douglas-Peucker simplification, rotating calipers, the optional line detector, and the canonical vertex order | Douglas-Peucker steps, rotating calipers, orderCCW |
| 04 | [Scoring](04-scoring.md) | The three gates, the four fitness terms and their weights, and how the edge term separates the true outline from an enclosing rectangle | fitness curves, edge support, two real leaderboards |
| 05 | [Selection](05-selection.md) | The acceptance threshold, the fallback, what happens when nothing is found, clipping | |
| 06 | [Evaluation and outputs](06-evaluation.md) | Intersection over Union, how ground truth is scaled, every file the program writes | IoU construction |
| 07 | [Technologies](07-technologies.md) | C++17, OpenCV modules and functions, CMake, OpenCV.js and WebAssembly for the playground | function map |
| 08 | [Implementation notes](08-implementation-notes.md) | The defects found while writing this tour, how they were fixed, what the fixes changed, and the limitations that remain | |
| 09 | [Reproducing the figures](09-reproducing.md) | How every figure and the playground data are generated and checked, and how accuracy is measured | |

## Interactive companions

GitHub renders animated images in Markdown but never runs scripts, so the interactive material is in two web pages under [`playground/`](playground/). Both are static files: they work from GitHub Pages or from a local web server.

* **Pipeline playground** ([`playground/index.html`](playground/index.html)): runs the detector in the browser with OpenCV.js. It is a line-by-line port of `src/document_detector.cpp`; on the three bundled scenes it selects the same candidate as the C++ program, with scores equal to within 10⁻⁶ and identical IoU. You can step through the nine stages, hover over pixels to see the Sobel computation, inspect every contour and candidate, change any parameter, bring back two defects of the original program with the "what-if" switches, drag the ground-truth corners and upload your own photo.
* **Concept labs** ([`playground/labs.html`](playground/labs.html)): six small experiments, one per algorithm: Otsu's threshold on a real histogram, Douglas-Peucker on a real contour or on a curve you draw, rotating calipers on draggable points, vertex ordering with the gates of `evalQuad()`, edge support on a real edge map, and IoU.

To open them locally:

```bash
python3 -m http.server --directory docs 8000
# then visit http://localhost:8000/playground/
```

With GitHub Pages enabled for this repository (Settings, Pages, "Deploy from a branch", branch `main`, folder `/docs`), the same pages are served at `https://cocopops9.github.io/document-scanner/playground/`.

## Conventions used in every chapter

* **Real data.** Unless a caption says otherwise, images, numbers and coordinates come from running the program on the synthetic scene `img_1` (a 1200 x 1600 photo of an A4 sheet on a dark desk, rendered by [`tools/make_scenes.cpp`](tools/make_scenes.cpp) with exact ground truth). The original photographs listed in `data/ground_truth/coordinates.txt` are not part of the repository.
* **Working frame.** All coordinates are in the down-scaled 450 x 600 image on which detection runs (chapter 01 explains why).
* **"In the code" boxes** quote the exact lines of `src/` that implement a step, with file and line numbers.
* **Measured, not assumed.** Where the behaviour of the code differs from what a comment or a name suggests, the chapter says so and links to the evidence in chapter 08.
