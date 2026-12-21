#!/usr/bin/env python3
"""
Writes the bundled scenes of the playground: the down-scaled input of each
scene as lossless WebP (pixel-identical to the image the C++ detector sees)
and scenes.json with the ground truth and the C++ reference result.

Usage: python3 export_scenes.py STAGES_DIR OUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DESCRIPTIONS = {
    "img_1": "dark desk, sheet tilted to the right",
    "img_2": "grey surface, low contrast, strong rotation",
    "img_3": "green surface with a card and a phone as distractors",
}


def main():
    stages, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    scenes = []
    for name in sorted(DESCRIPTIONS):
        d = json.loads((stages / name / "stages.json").read_text())
        src = Image.open(stages / name / "00_input.png").convert("RGB")
        dst = out / f"{name}.webp"
        src.save(dst, lossless=True, quality=100, method=6)
        assert np.array_equal(np.asarray(Image.open(dst).convert("RGB")), np.asarray(src)), "WebP is not lossless"
        win = next(c for c in d["candidates"] if c["source"] == d["chosen"])
        fld = next((c["score"] for c in d["candidates"] if c["source"] == "FastLineDetector"), None)
        scenes.append({
            "name": name,
            "file": f"scenes/{name}.webp",
            "description": DESCRIPTIONS[name],
            "gt": d["gt"],
            "reference": {
                "chosen": d["chosen"],
                "score": round(win["score"], 6),
                "final": [[round(x, 3), round(y, 3)] for x, y in d["final"]],
                "iou": round(d["iou"], 6),
                "otsu": d["otsuThreshold"],
                "contours": d["contours"],
                "candidates": len(d["candidates"]),
                "fld": None if fld is None else round(fld, 6),
            },
        })
    note = ("Synthetic scenes rendered by docs/tools/make_scenes.cpp and down-scaled by the C++ program "
            "(600 px frame). Reference values come from the C++ build (OpenCV 4.6 with ximgproc).")
    (out / "scenes.json").write_text(json.dumps({"note": note, "scenes": scenes}, indent=1))
    print(f"wrote {len(scenes)} scenes to {out}")


if __name__ == "__main__":
    main()
