#!/bin/bash
# Rebuilds every figure of README.md and docs/, and the data files of the
# playground, from scratch. See docs/09-reproducing.md.
#
# Requirements: a C++17 compiler, OpenCV 4 with pkg-config (opencv4),
# Python 3 with numpy, Pillow and opencv-python.
#
# Usage (from the repository root):  docs/tools/regenerate.sh [WORK_DIR]

set -e

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="${1:-$ROOT/build/figures}"
mkdir -p "$WORK"
CV_FLAGS="$(pkg-config --cflags --libs opencv4)"

echo "1/5 building the scene generator, the stage dumper and the program"
g++ -O2 -std=c++17 "$ROOT/docs/tools/make_scenes.cpp" -o "$WORK/make_scenes" $CV_FLAGS
g++ -O2 -std=c++17 -I"$ROOT/include" "$ROOT/docs/tools/stage_dump.cpp" \
    "$ROOT"/src/geometry_utils.cpp "$ROOT"/src/image_preprocessing.cpp "$ROOT"/src/contour_analysis.cpp \
    "$ROOT"/src/document_detector.cpp "$ROOT"/src/file_io.cpp "$ROOT"/src/evaluation.cpp \
    -o "$WORK/stage_dump" $CV_FLAGS
g++ -O2 -std=c++17 -I"$ROOT/include" "$ROOT"/src/*.cpp -o "$WORK/DocumentScanner" $CV_FLAGS

echo "2/5 rendering the synthetic scenes"
"$WORK/make_scenes" "$WORK/scenes"

echo "3/5 running the program on the scenes (dataset mode)"
mkdir -p "$WORK/run"
(cd "$WORK/run" && "$WORK/DocumentScanner" --dataset "$WORK/scenes/input")

echo "4/5 dumping every stage"
for k in 1 2 3; do
    "$WORK/stage_dump" "$WORK/scenes/input/img_$k.png" "$WORK/scenes/ground_truth/coordinates.txt" "$WORK/stages/img_$k"
done

echo "5/5 rendering the figures and the playground data"
python3 "$ROOT/docs/tools/render_figures.py" "$WORK/stages" "$WORK/run" "$ROOT/docs/assets"
python3 "$ROOT/docs/tools/export_scenes.py" "$WORK/stages" "$ROOT/docs/playground/scenes"
echo "done"
