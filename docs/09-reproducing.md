# 09 · Reproducing the figures

[Tour index](README.md) · previous: [08 Implementation notes](08-implementation-notes.md)

Every number and every picture of this tour is produced by a script from a real run of the code in `src/`. This chapter shows how to regenerate all of them, and which checks protect them from drifting away from the implementation.

## 9.1 One command

```bash
# requirements on Debian or Ubuntu
sudo apt-get install build-essential pkg-config libopencv-dev libopencv-contrib-dev
pip install numpy pillow opencv-python
# optional, for the same lettering in the two WebP animations (fallback: DejaVu)
sudo apt-get install fonts-inter fonts-jetbrains-mono

# from the repository root; intermediate files go to build/figures
docs/tools/regenerate.sh
```

The script overwrites `docs/assets/`, `docs/playground/scenes/` and `docs/playground/labs-data.json`. With unchanged sources and the same library versions, two consecutive runs gave byte-identical files; other versions of Pillow, OpenCV or the fonts can change the compressed bytes without changing the content.

## 9.2 What happens, step by step

```mermaid
flowchart LR
    A["make_scenes.cpp<br/>3 synthetic photos<br/>and exact corners"] --> B["DocumentScanner<br/>--dataset"]
    A --> C["stage_dump.cpp<br/>links src/, saves<br/>every stage"]
    B --> D["render_figures.py"]
    C --> D
    C --> E["export_scenes.py"]
    D --> F["docs/assets/<br/>labs-data.json"]
    E --> G["playground/scenes/"]
```

| Tool | Input | Output |
|---|---|---|
| [`make_scenes.cpp`](tools/make_scenes.cpp) | none (fixed random seed) | `input/img_1.png` to `img_3.png` and `ground_truth/coordinates.txt`, in the layout expected by `--dataset` |
| [`stage_dump.cpp`](tools/stage_dump.cpp) | one image and its ground truth | the image after every stage, and `stages.json`: histograms, contours, all candidates with every score term, the edge map of the score, the final quadrilateral |
| [`render_figures.py`](tools/render_figures.py) | the stage dumps and the output of the program | the animated figures, the data of the concept labs and the edge map of lab 5 |
| [`export_scenes.py`](tools/export_scenes.py) | the stage dumps | the playground scenes, with the C++ results used as reference |

## 9.3 Checks

A figure that disagrees with the code is worse than no figure, so the tools compare what they show with the implementation:

| What is checked | Against | On mismatch |
|---|---|---|
| decomposition of each score into its four terms | the score returned by `evalQuad()` | warning from `stage_dump` |
| final quadrilateral of the instrumented run | the result of `detect()` | warning from `stage_dump` |
| CLAHE look-up table at the highlighted pixel | the image produced by `cv::CLAHE` (tolerance 1 grey level) | the renderer stops |
| Sobel products of the sliding window | `cv::Sobel` | the renderer stops |
| maximum of the between-class variance | the threshold returned by `cv::threshold` | the renderer stops |
| four dilations and four erosions | the closed mask of `preprocessImage()` | the renderer stops |
| Douglas-Peucker vertices | `cv::approxPolyDP` | the renderer stops |
| smallest calipers rectangle | the area of `cv::minAreaRect` | the renderer stops |
| edge support, side pixel by side pixel | the edgeFit computed by the C++ code | the renderer stops |
| contrast and aspect-ratio curves | the terms of the real candidates | the renderer stops |
| IoU construction | the IoU printed by the program | the renderer stops |
| bundled playground scenes | the image seen by the detector, pixel by pixel | the exporter stops |

The playground adds one check of its own. When a bundled scene is run with the repository parameters, the page compares the browser result with the stored C++ result and reports whether they match.

## 9.4 Reference results

Obtained with OpenCV 4.6 on x86-64 Linux, `ximgproc` available:

| Scene | Otsu threshold | Contours | Candidates | Selected | IoU |
|---|---|---|---|---|---|
| `img_1` | 79 | 10 | 14 | `approxPolyDP #9` | 0.993706 |
| `img_2` | 79 | 10 | 13 | `approxPolyDP #9` | 0.990977 |
| `img_3` | 78 | 20 | 23 | `approxPolyDP #17` | 0.992308 |
| mean | | | | | 0.992330 |

Three rendered scenes are enough to illustrate the algorithm, not to estimate its accuracy.

## 9.5 Measuring the detector

[`benchmark.cpp`](tools/benchmark.cpp) draws random synthetic photos and compares `detect()` with the exact corners. Every photo has its own sheet size, format, pose, perspective, page content, background, distractors, shadow, light, noise and blur. The scenes depend only on the seed.

```bash
mkdir -p build/bench
SOURCES="$(ls src/*.cpp | grep -v main.cpp)"
g++ -O2 -std=c++17 -Iinclude docs/tools/benchmark.cpp $SOURCES -o build/bench/after $(pkg-config --cflags --libs opencv4)
for seed in 201 202 203 204; do build/bench/after $seed 250 build/bench/after_$seed.csv; done
```

To compare two versions, check out the other one in a second folder, compile the same `benchmark.cpp` against it, and pair the results scene by scene:

```bash
git worktree add build/bench/old 31d626a
OLD_SOURCES="$(ls build/bench/old/src/*.cpp | grep -v main.cpp)"
g++ -O2 -std=c++17 -Ibuild/bench/old/include docs/tools/benchmark.cpp $OLD_SOURCES -o build/bench/before $(pkg-config --cflags --libs opencv4)
for seed in 201 202 203 204; do build/bench/before $seed 250 build/bench/before_$seed.csv; done
python3 docs/tools/compare_benchmark.py --before build/bench/before_*.csv --after build/bench/after_*.csv
```

Those commands produce the tables of [chapter 08](08-implementation-notes.md#6-effect-on-accuracy). If you use the benchmark to choose a parameter, choose it on some seeds and report the result on others.

The benchmark measures the detector on photos that resemble its own assumptions. Accuracy on real photographs needs real photos with annotated corners: place them in the [dataset layout](https://github.com/cocopops9/document-scanner#dataset-mode) and run `--dataset`.

## 9.6 After changing the code

1. Build the project and run `./run_tests.sh`.
2. Run `docs/tools/regenerate.sh`. If you changed a stage, `stage_dump.cpp` repeats the logic of `detect()` to expose its intermediate results, so its warnings tell you what to update.
3. Port the change to [`playground/pipeline.js`](playground/pipeline.js) and check that the page still reports a match on the three scenes.
4. Update the "In the code" boxes: they quote line numbers of `src/`.

Back to the [tour index](README.md).
