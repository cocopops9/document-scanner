<p align="center">
  <img src="docs/assets/hero.webp" alt="A synthetic photo of a sheet on a desk: the detected outline is drawn while the values of a real run appear in a log" width="920">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white" alt="C++17">
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV 4">
  <img src="https://img.shields.io/badge/CMake-3.16%2B-064F8C?logo=cmake&logoColor=white" alt="CMake 3.16 or newer">
  <img src="https://img.shields.io/badge/training%20data-none-2ea44f" alt="No training data">
</p>

<p align="center">
  <a href="https://cocopops9.github.io/document-scanner/playground/"><b>Playground</b></a> ·
  <a href="https://cocopops9.github.io/document-scanner/playground/labs.html"><b>Concept labs</b></a> ·
  <a href="docs/README.md"><b>Guided tour</b></a> ·
  <a href="#usage"><b>Usage</b></a>
</p>

**document-scanner** takes a photo that contains one sheet of paper and finds its four corners. It uses classical computer vision only: no neural network and no training data, so every decision can be inspected, and this page shows you how.

| It does | It does not |
|---|---|
| find one quadrilateral per image and save its corners | flatten the page with a perspective warp |
| measure the overlap (IoU) with a reference outline, when you have one | clean up the page or read its text |
| draw the result and export it as JSON | handle several sheets in one photo |

**Contents:** [The pipeline](#the-pipeline-in-nine-frames) · [Try it interactively](#try-it-interactively) · [How it works](#how-it-works) · [Results](#results) · [Usage](#usage) · [Project layout](#project-layout) · [Documentation](#documentation) · [Known limitations](#known-limitations)

## The pipeline in nine frames

<p align="center"><img src="docs/assets/pipeline.webp" alt="The nine stages of the pipeline on a real run" width="860"></p>

These are the intermediate images of one real run, not illustrations. The same is true of every animation on this page: a script draws them from data dumped by the C++ code, and it stops if a figure disagrees with OpenCV ([how](docs/09-reproducing.md)).

```mermaid
flowchart LR
    A["photo"] --> B["resize<br/>longer side 600 px"]
    B --> C["edge map<br/>CLAHE, Sobel,<br/>Otsu, closing"]
    C --> D["contours"]
    D --> E["candidate<br/>quadrilaterals"]
    E --> F["score<br/>each one"]
    F --> G["best one,<br/>refined"]
    G --> H["corners, IoU,<br/>JSON, image"]
```

## Try it interactively

The detector also runs in your browser, on OpenCV compiled to WebAssembly. Photos you upload are processed locally and never leave your computer.

| Page | What you can do |
|---|---|
| [**Pipeline playground**](https://cocopops9.github.io/document-scanner/playground/) | step through the nine stages, hover over a pixel to see its Sobel computation, inspect every contour and candidate, move any parameter, drag the reference corners and watch IoU change, load your own photo |
| [**Concept labs**](https://cocopops9.github.io/document-scanner/playground/labs.html) | six small experiments: Otsu's threshold, Douglas-Peucker on a curve you draw, minimum-area rectangle, vertex order, refinement, IoU |

On the three bundled scenes the browser version selects the same candidate as the C++ program and gives the same IoU to six decimals.

> [!NOTE]
> GitHub does not run scripts inside a README, so these are separate pages. The links above work once GitHub Pages is enabled for the repository: *Settings*, *Pages*, *Deploy from a branch*, branch `main`, folder `/docs`. Without it, serve them locally:
> ```bash
> python3 -m http.server --directory docs 8000
> # then open http://localhost:8000/playground/
> ```

## How it works

Follow the steps in order: each one consumes the output of the previous one. Click a step to open or close it. All numbers refer to the scene `img_1`, shown at the top of the page.

<details open>
<summary><b>Step 1. Even out the light</b> (resize, grey, CLAHE)</summary>
<br>

The photo is reduced so that its longer side is 600 px, then converted to grey. **CLAHE** divides it into 9 x 9 tiles and stretches the contrast of each one separately, so a shadow on one side does not hide the edge of the sheet. The histogram is clipped first, to avoid amplifying noise.

<p align="center"><img src="docs/assets/fig_clahe.svg" alt="CLAHE on one real tile: histogram, clipping, redistribution, look-up table" width="860"></p>

Details: [chapter 02](docs/02-preprocessing.md#23-clahe-contrast-limited-adaptive-histogram-equalisation)
</details>

<details>
<summary><b>Step 2. Measure how fast brightness changes</b> (Sobel)</summary>
<br>

Two 3 x 3 kernels estimate the horizontal and vertical change around each pixel. The length of that vector is the gradient magnitude: large on edges, close to zero on flat areas.

<p align="center"><img src="docs/assets/fig_sobel.svg" alt="A 3 x 3 Sobel window sliding over real pixels" width="860"></p>

Details: [chapter 02](docs/02-preprocessing.md#24-sobel-derivatives-and-gradient-magnitude)
</details>

<details>
<summary><b>Step 3. Decide what counts as an edge</b> (Otsu)</summary>
<br>

No threshold is hard-coded. **Otsu's method** tries all of them and keeps the one that best separates weak from strong gradients. Here it chooses 79, and 11.4 % of the pixels become edge pixels.

<p align="center"><img src="docs/assets/fig_otsu.svg" alt="Threshold sweep over the real gradient histogram" width="860"></p>

Details: [chapter 02](docs/02-preprocessing.md#25-otsus-threshold)
</details>

<details>
<summary><b>Step 4. Close the gaps</b> (morphological closing)</summary>
<br>

An outline with holes cannot be followed. Four dilations bridge small gaps, then four erosions restore the original thickness.

<p align="center"><img src="docs/assets/fig_closing.svg" alt="Four dilations and four erosions on a real crop" width="860"></p>

Details: [chapter 02](docs/02-preprocessing.md#26-morphological-closing)
</details>

<details>
<summary><b>Step 5. Propose quadrilaterals</b> (contours, Douglas-Peucker, minimum-area rectangle)</summary>
<br>

`cv::findContours` traces every white region. Each contour can then propose two candidates. The first is its own outline, simplified by **Douglas-Peucker**, if exactly four corners remain and the shape is convex:

<p align="center"><img src="docs/assets/fig_dp.svg" alt="Douglas-Peucker recursion on the real outer contour" width="860"></p>

The second is the **smallest rotated rectangle** that encloses it, which always exists:

<p align="center"><img src="docs/assets/fig_minarearect.svg" alt="One enclosing rectangle per hull edge, the smallest highlighted" width="860"></p>

If OpenCV was installed with the `ximgproc` module, a third generator adds one rectangle built on the four longest line segments. On this scene there are 14 candidates in total.

Details: [chapter 03](docs/03-candidates.md)
</details>

<details>
<summary><b>Step 6. Score every candidate</b></summary>
<br>

Candidates that are too small (under 2.9 % of the image) or that lie mostly on the image border are rejected. The others receive a score that says how much they look like a sheet of paper:

```math
S = 0.329\,\text{areaFit} + 0.266\,\text{wFit} + 0.208\,\text{gradFit} + 0.197\,\text{ARfit}
```

| Term | Question | Best value |
|---|---|---|
| areaFit | does it cover a plausible part of the photo? | 45.8 % of the image |
| wFit | does the inside differ in brightness from the outside? | ratio of 1.5 or more |
| gradFit | do its sides lie on edges? | see the note below |
| ARfit | does it have the proportions of A4? | 1.414 |

<p align="center"><img src="docs/assets/fig_scoring.svg" alt="Leaderboard of the real candidates, with the contribution of every term" width="880"></p>

> **Note.** In the current code gradFit is always 0, because `edgeMean()` reads one byte of a floating-point value. The highest reachable score is therefore 0.792, and nothing checks that the sides follow real edges. [Proof and measurements](docs/08-implementation-notes.md#1-the-edge-term-is-always-zero).

Details: [chapter 04](docs/04-scoring.md)
</details>

<details>
<summary><b>Step 7. Select, refine, clip</b></summary>
<br>

The best score wins if it is at least 0.3. Otherwise the program falls back to the rectangle around the largest contour. A last step then moves the corners by a few pixels. The code calls it "Refine ±2 px", but its measured effect is a rotation of 0.645°, magnified 20 times here:

<p align="center"><img src="docs/assets/fig_refine.svg" alt="Measured displacement of the four corners during refinement" width="860"></p>

Details: [chapter 05](docs/05-selection-refinement.md)
</details>

<details>
<summary><b>Step 8. Compare with the truth</b> (IoU)</summary>
<br>

**Intersection over Union** divides the area shared by the detected and the reference outline by the area they cover together. It is 1 for a perfect match and 0 when they do not touch.

<p align="center"><img src="docs/assets/fig_iou.svg" alt="Construction of IoU from the real detection and ground truth" width="860"></p>

Details: [chapter 06](docs/06-evaluation.md)
</details>

## Results

<p align="center"><img src="docs/assets/results.jpg" alt="Program output for the three scenes: detection in red, ground truth in green" width="860"></p>

| Scene | Difficulty | Selected candidate | Score | IoU |
|---|---|---|---|---|
| `img_1` | dark desk | `minAreaRect #9` | 0.759 | 0.899 |
| `img_2` | low contrast, strong rotation | `minAreaRect #9` | 0.702 | 0.884 |
| `img_3` | a card and a phone as distractors | `minAreaRect #17` | 0.717 | 0.945 |
| | | | **mean** | **0.909** |

These three scenes are synthetic, rendered with exactly known corners. They show how the program behaves, but they are too few and too clean to predict its accuracy on real photos. In all three, a rectangle was preferred to a more accurate outline that was also among the candidates (IoU above 0.99): [chapter 04](docs/04-scoring.md#44-what-the-scores-reward-a-measured-observation) explains why.

## Usage

### 1. Install the requirements

You need a C++17 compiler, CMake 3.16 or newer and OpenCV 4.

```bash
# Debian, Ubuntu (the contrib package is optional: it adds the line-segment candidate)
sudo apt-get install build-essential cmake libopencv-dev libopencv-contrib-dev

# macOS
brew install cmake opencv
```

### 2. Build

```bash
git clone https://github.com/cocopops9/document-scanner.git
cd document-scanner
chmod +x build.sh
./build.sh
```

<details>
<summary>Build by hand</summary>

```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j4
```
</details>

The executable is `build/DocumentScanner`.

### 3. Run it on the demo scenes

The repository contains no photos, but it can render the three scenes used on this page (this step needs `pkg-config`):

```bash
cd build
g++ -O2 -std=c++17 ../docs/tools/make_scenes.cpp -o make_scenes $(pkg-config --cflags --libs opencv4)
./make_scenes scenes
./DocumentScanner --dataset scenes/input
```

The last line printed should be `Mean IoU=0.909263`; the last digits can vary with the OpenCV version. Look at `output/img_1_boxes.png` for the result.

### 4. Run it on your own photos

#### Single image

```bash
./DocumentScanner photo.jpg            # detection only
./DocumentScanner photo.jpg truth.txt  # and comparison with a reference
```

`truth.txt` contains four corners, in any order, expressed **in a 450 x 600 frame** whatever the size of the photo:

```text
(119,113),(378,130),(352,501),(92,484)
```

> [!WARNING]
> If `../data/ground_truth/coordinates.txt` exists relative to the current directory, it takes priority and `truth.txt` is ignored. This is the case when you run from `build/`. An image that is not listed in that file is compared with a placeholder square, so its IoU is meaningless (the detected corners are still valid). To avoid this, run the program from another directory, such as the repository root: `build/DocumentScanner photo.jpg truth.txt`.

#### Dataset mode

```bash
./DocumentScanner --dataset path/to/input
```

The program looks for `img_1` to `img_10` (`.png`, or else `.jpg`) and prints the mean IoU. The reference file is in a folder next to the images:

```text
path/to/
├── input/
│   ├── img_1.png
│   └── img_2.jpg
└── ground_truth/
    └── coordinates.txt
```

Each line of `coordinates.txt` gives the four corners of one image, in any order, in pixels of the **original** photo:

```text
img_1: "913 1513" "2932 1551" "637 4626" "3227 4560"
```

### 5. Read the output

Files are written to the current directory:

| File | Content |
|---|---|
| `<name>_predc.txt` | the four corners, clockwise from the top-most one |
| `json/<name>.json` (dataset mode: `path/to/input/json/`) | working size, detected corners, reference corners, IoU (-1 without a reference) |
| `output/<name>_boxes.png` | detection in red, reference in green |

> [!TIP]
> Corners are expressed in the reduced image, whose longer side is 600 px. To get pixels of the original photo, multiply them by `max(width, height) / 600`.

### Tests

`run_tests.sh` calls CTest, but the unit test source `tests/test_document_scanner.cpp` is not in the repository, so there is currently nothing to run. CMake skips the tests and builds normally; it will include them if the file is added.

## Project layout

```text
document-scanner/
├── src/
│   ├── main.cpp                  command line, resizing, output files
│   ├── image_preprocessing.cpp   photo to edge map         (steps 1 to 4)
│   ├── document_detector.cpp     candidates and selection  (steps 5 and 7)
│   ├── contour_analysis.cpp      gates and score           (step 6)
│   ├── geometry_utils.cpp        vertex order, clipping
│   ├── evaluation.cpp            IoU                       (step 8)
│   ├── file_io.cpp               ground truth, predictions
│   └── visualization.cpp         drawing
├── include/                      one header per module
├── data/ground_truth/            corners of the original photos (photos not included)
├── tests/                        CMake file for the unit tests
└── docs/
    ├── 01 to 09                  the guided tour
    ├── playground/               interactive pages
    ├── assets/                   generated figures
    └── tools/                    scripts that generate them
```

## Documentation

The [guided tour](docs/README.md) goes deeper into every step, with the mathematics, the exact lines of code and references to the original papers.

| | Chapter | Topic |
|---|---|---|
| 01 | [Overview](docs/01-overview.md) | modules, call order, coordinate frames |
| 02 | [Preprocessing](docs/02-preprocessing.md) | CLAHE, Sobel, Otsu, closing |
| 03 | [Candidates](docs/03-candidates.md) | contours, Douglas-Peucker, rotating calipers |
| 04 | [Scoring](docs/04-scoring.md) | gates, fitness terms, leaderboards |
| 05 | [Selection and refinement](docs/05-selection-refinement.md) | threshold, fallback, the ±2 px step |
| 06 | [Evaluation](docs/06-evaluation.md) | IoU, ground truth, output files |
| 07 | [Technologies](docs/07-technologies.md) | C++17, OpenCV, CMake, WebAssembly |
| 08 | [Implementation notes](docs/08-implementation-notes.md) | where the code differs from its intent, with evidence |
| 09 | [Reproducing the figures](docs/09-reproducing.md) | how the animations are generated and checked |

## Known limitations

* The edge term of the score is inactive, and the area term favours rectangles that are slightly too large ([notes 1 and 4](docs/08-implementation-notes.md)).
* The "±2 px" refinement rotates the outline and slightly lowers IoU on the bundled scenes ([note 3](docs/08-implementation-notes.md#3-the-refinement-rotates-the-quadrilateral)).
* A completely uniform image has no contours and leads to undefined behaviour ([note 7](docs/08-implementation-notes.md#7-empty-edge-map)).
* The weights assume a single light or dark sheet with A4 proportions that fills roughly half of the photo.
