# Documentation tools

These programs generate the figures of the documentation and the data of the playground. The detector does not need them.

```bash
docs/tools/regenerate.sh [WORK_DIR]     # default WORK_DIR: build/figures
```

| File | Role |
|---|---|
| `make_scenes.cpp` | renders the three synthetic scenes and their ground truth |
| `stage_dump.cpp` | runs the detector and saves every intermediate stage |
| `render_figures.py` | draws `docs/assets/` and `docs/playground/labs-data.json` from the dumps |
| `export_scenes.py` | writes `docs/playground/scenes/` from the dumps |
| `regenerate.sh` | builds and runs all of the above in order |
| `benchmark.cpp` | measures `detect()` on random synthetic photos |
| `compare_benchmark.py` | compares two versions of the detector scene by scene |

Requirements, checks and reference results are in [chapter 09](../09-reproducing.md).
