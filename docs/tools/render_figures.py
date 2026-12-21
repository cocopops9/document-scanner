#!/usr/bin/env python3
"""
Renders every figure of README.md and docs/ from the data written by
stage_dump (see docs/tools/README.md). Nothing in the figures is hand-typed:
images, histograms, contours, candidate scores and coordinates are read from
the stage dumps, and the computations that are re-done here (Otsu, closing,
Sobel, CLAHE tile LUT, Douglas-Peucker, rotating calipers, IoU) are checked
against OpenCV before a figure is written.

Usage:
    python3 render_figures.py STAGES_DIR RUN_DIR OUT_DIR

    STAGES_DIR  directory with one sub-directory per scene (img_1, ...) made by stage_dump
    RUN_DIR     working directory of a "DocumentScanner --dataset" run (contains output/)
    OUT_DIR     docs/assets
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

BG = "#0d1117"
PANEL = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#39c5cf"
ORANGE = "#f0883e"
GREEN = "#3fb950"
RED = "#f85149"
PURPLE = "#a371f7"
YELLOW = "#d29922"
BLUE = "#58a6ff"

SANS = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"

FONT_DIR = Path("/usr/share/fonts")


def find_font(names):
    for name in names:
        hits = list(FONT_DIR.rglob(name))
        if hits:
            return str(hits[0])
    raise FileNotFoundError(names)


INTER_BOLD = find_font(["Inter-Bold.otf", "DejaVuSans-Bold.ttf"])
INTER = find_font(["Inter-Regular.otf", "DejaVuSans.ttf"])
JB_MONO = find_font(["JetBrainsMono-Regular.ttf", "DejaVuSansMono.ttf"])


def fmt(v, nd=2):
    return f"{v:.{nd}f}".rstrip("0").rstrip(".") if nd else str(int(round(v)))


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    """Tiny helper that accumulates SVG elements and CSS keyframes."""

    def __init__(self, w, h, title, subtitle=None):
        self.w, self.h = w, h
        self.body = []
        self.css = []
        self.n = 0
        self.body.append(f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="14" fill="{BG}" stroke="{BORDER}"/>')
        self.text(24, 36, title, size=18, weight=700)
        if subtitle:
            self.text(24, 58, subtitle, size=13, fill=MUTED)

    def add(self, s):
        self.body.append(s)

    def text(self, x, y, s, size=13, fill=TEXT, weight=400, anchor="start", mono=False, extra=""):
        fam = MONO if mono else SANS
        self.body.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}" {extra}>{esc(s)}</text>'
        )

    def uid(self, prefix="a"):
        self.n += 1
        return f"{prefix}{self.n}"

    def window(self, T, t_on, t_off, fade=0.25, lo=0.0, hi=1.0):
        """CSS class that shows an element during [t_on, t_off] of a T-second loop."""
        name = self.uid("w")
        p = lambda t: max(0.0, min(100.0, 100.0 * t / T))
        keys = [(0, lo)]
        if t_on > 0:
            keys.append((p(t_on), lo))
        keys.append((p(t_on + fade), hi))
        if t_off < T:
            keys.append((p(t_off), hi))
            keys.append((p(t_off + fade), lo))
        keys.append((100, keys[-1][1]))
        frames = " ".join(f"{k:.3f}% {{opacity:{v}}}" for k, v in keys)
        self.css.append(f"@keyframes {name} {{ {frames} }} .{name} {{ animation: {name} {T}s linear infinite; opacity:{lo}; }}")
        return name

    def draw(self, T, t0, t1, t_off=None):
        """CSS class that draws a stroke (pathLength=1) between t0 and t1."""
        name = self.uid("d")
        p = lambda t: max(0.0, min(100.0, 100.0 * t / T))
        keys = [(0, 1, 0), (p(t0), 1, 1), (p(t1), 0, 1)]
        if t_off is not None:
            keys += [(p(t_off), 0, 1), (p(t_off + 0.3), 0, 0)]
        keys.append((100, keys[-1][1], keys[-1][2]))
        frames = " ".join(f"{k:.3f}% {{stroke-dashoffset:{o};opacity:{a}}}" for k, o, a in keys)
        self.css.append(
            f"@keyframes {name} {{ {frames} }} .{name} {{ stroke-dasharray:1; stroke-dashoffset:1; animation: {name} {T}s linear infinite; }}"
        )
        return name

    def save(self, path):
        style = "<style>text { white-space: pre; }\n" + "\n".join(self.css) + "</style>"
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" xml:space="preserve" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}">'
            + style
            + "\n".join(self.body)
            + "</svg>\n"
        )
        Path(path).write_text(svg)
        print(f"wrote {path} ({len(svg) / 1024:.0f} KiB)")


def pts(q, fx, fy=None, ox=0.0, oy=0.0):
    fy = fx if fy is None else fy
    return " ".join(f"{ox + x * fx:.1f},{oy + y * fy:.1f}" for x, y in q)


def poly_area(P):
    P = np.asarray(P, float)
    return 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))


def clip_convex(subject, clipper):
    """Sutherland-Hodgman clipping of a polygon against a convex polygon."""

    def inside(p, a, b, sign):
        return sign * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) >= 0

    def cross_point(p1, p2, a, b):
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = a
        x4, y4 = b
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

    c = np.asarray(clipper, float)
    e0, e1 = c[1] - c[0], c[2] - c[1]
    sign = 1 if e0[0] * e1[1] - e0[1] * e1[0] > 0 else -1
    out = [tuple(p) for p in subject]
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        inp, out = out, []
        for j in range(len(inp)):
            cur, prev = inp[j], inp[j - 1]
            if inside(cur, a, b, sign):
                if not inside(prev, a, b, sign):
                    out.append(cross_point(prev, cur, a, b))
                out.append(cur)
            elif inside(prev, a, b, sign):
                out.append(cross_point(prev, cur, a, b))
    return out


# ---------------------------------------------------------------------------
# Raster animations (real images)
# ---------------------------------------------------------------------------


def load_rgb(path):
    return Image.open(path).convert("RGB")


def tint_mask(mask_img, color, alpha):
    m = np.asarray(mask_img.convert("L"), np.float32) / 255.0
    rgba = np.zeros(m.shape + (4,), np.uint8)
    rgba[..., :3] = color
    rgba[..., 3] = (m * alpha * 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def draw_poly(dr, q, scale, ox, oy, color, width, partial=1.0, dash=None):
    P = [(ox + x * scale, oy + y * scale) for x, y in q]
    P.append(P[0])
    seg = [math.dist(P[i], P[i + 1]) for i in range(4)]
    total = sum(seg) * partial
    for i in range(4):
        if total <= 0:
            break
        a, b = P[i], P[i + 1]
        f = min(1.0, total / seg[i])
        e = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
        if dash:
            n = max(1, int(seg[i] * f / dash))
            for k in range(0, n, 2):
                s0 = k / n
                s1 = min(1.0, (k + 1) / n)
                dr.line([(a[0] + (e[0] - a[0]) * s0, a[1] + (e[1] - a[1]) * s0),
                         (a[0] + (e[0] - a[0]) * s1, a[1] + (e[1] - a[1]) * s1)], fill=color, width=width)
        else:
            dr.line([a, e], fill=color, width=width)
        total -= seg[i]


def render_hero(stage_dir, out_path):
    """Top-of-README animation: the real run on scene img_1, phase by phase."""
    d = json.loads((stage_dir / "stages.json").read_text())
    SS = 2  # supersampling
    W, H = 920, 400
    img = load_rgb(stage_dir / "00_input.png")
    k = 360 / img.height
    pw, ph = int(img.width * k), 360
    ox, oy = 28, 20
    photo = img.resize((pw * SS, ph * SS), Image.LANCZOS)
    grad = Image.open(stage_dir / "03_gradient.png").resize((pw * SS, ph * SS), Image.LANCZOS)
    closed = Image.open(stage_dir / "05_closed.png").resize((pw * SS, ph * SS), Image.NEAREST)
    contours_img = load_rgb(stage_dir / "06_contours.png").resize((pw * SS, ph * SS), Image.LANCZOS)

    f_title = ImageFont.truetype(INTER_BOLD, 38 * SS)
    f_sub = ImageFont.truetype(INTER, 16 * SS)
    f_log = ImageFont.truetype(JB_MONO, 14 * SS)
    f_small = ImageFont.truetype(JB_MONO, 12 * SS)

    scored = sorted([c for c in d["candidates"] if c["status"] == "scored"], key=lambda c: c["score"])
    rejected = len(d["candidates"]) - len(scored)
    win = next(c for c in d["candidates"] if c["source"] == d["chosen"])

    log = [
        (8, f"resize {int(d['W'] / d['scale'] + .5)}x{int(d['H'] / d['scale'] + .5)} -> {d['W']}x{d['H']}  (INTER_AREA)"),
        (20, f"CLAHE 3.875, 9x9 | Sobel | Otsu t={int(d['otsuThreshold'])} | close x4"),
        (30, f"findContours (RETR_LIST): {d['contours']} contours"),
        (50, f"candidates: {len(scored)} scored, {rejected} rejected by gates"),
        (62, f"best: {d['chosen']}   S = {win['score']:.3f}"),
        (74, f"IoU vs ground truth: {d['iou']:.3f}"),
    ]

    frames, durations = [], []
    n_frames = 96
    for f in range(n_frames):
        canvas = Image.new("RGB", (W * SS, H * SS), hexrgb(BG))
        dr = ImageDraw.Draw(canvas, "RGBA")
        # photo panel
        a = min(1.0, f / 6)
        base = Image.blend(Image.new("RGB", photo.size, hexrgb(BG)), photo, a)
        layer = base.convert("RGBA")
        if 8 <= f < 30:
            # scan line reveals the gradient map, then the closed edge mask
            prog = min(1.0, (f - 8) / 12)
            yline = int(prog * ph * SS)
            over = tint_mask(grad, hexrgb(CYAN), 0.95) if f < 20 else tint_mask(closed, hexrgb(CYAN), 0.85)
            crop = Image.new("RGBA", layer.size, (0, 0, 0, 0))
            crop.paste(over.crop((0, 0, pw * SS, max(1, yline))), (0, 0))
            dark = Image.new("RGBA", layer.size, (0, 0, 0, 0))
            ImageDraw.Draw(dark).rectangle([0, 0, pw * SS, yline], fill=(13, 17, 23, 150))
            layer = Image.alpha_composite(Image.alpha_composite(layer, dark), crop)
            if prog < 1:
                ImageDraw.Draw(layer).rectangle([0, yline - 2 * SS, pw * SS, yline], fill=hexrgb(CYAN) + (255,))
        elif 30 <= f < 40:
            layer = Image.blend(layer.convert("RGB"), contours_img, 0.85).convert("RGBA")
        elif f >= 40:
            dim = Image.new("RGBA", layer.size, (13, 17, 23, 110 if f < 62 else 60))
            layer = Image.alpha_composite(layer, dim)
        canvas.paste(layer.convert("RGB"), (ox * SS, oy * SS))
        dr = ImageDraw.Draw(canvas, "RGBA")
        s = k * SS
        if 40 <= f < 62:
            # candidates appear one by one, weakest first, coloured by score
            shown = min(len(scored), 1 + (f - 40) * len(scored) // 16)
            for c in scored[:shown]:
                t = max(0.0, min(1.0, c["score"]))
                col = (int(88 + 152 * t), int(166 - 30 * t), int(255 - 193 * t), 230)
                draw_poly(dr, c["quad"], s, ox * SS, oy * SS, col, 2 * SS)
            c = scored[shown - 1]
            cx = ox * SS + np.mean([p[0] for p in c["quad"]]) * s
            cy = oy * SS + np.mean([p[1] for p in c["quad"]]) * s
            dr.text((cx, cy), f"S={c['score']:.3f}", font=f_small, fill=hexrgb(TEXT), anchor="mm")
        if f >= 62:
            partial = min(1.0, (f - 62) / 8)
            draw_poly(dr, d["gt"], s, ox * SS, oy * SS, hexrgb(GREEN) + (255,), 2 * SS, partial, dash=7 * SS)
            draw_poly(dr, d["final"], s, ox * SS, oy * SS, hexrgb(ORANGE) + (255,), 3 * SS, partial)
        if f >= 74:
            inter = clip_convex([tuple(p) for p in d["final"]], [tuple(p) for p in d["gt"]])
            dr.polygon([(ox * SS + x * s, oy * SS + y * s) for x, y in inter], fill=hexrgb(ORANGE) + (55,))
        dr.rounded_rectangle([ox * SS - 1, oy * SS - 1, (ox + pw) * SS, (oy + ph) * SS], radius=6 * SS, outline=hexrgb(BORDER), width=SS)

        # right side: title + live log
        tx = (ox + pw + 34) * SS
        dr.text((tx, 34 * SS), "document-scanner", font=f_title, fill=hexrgb(TEXT))
        dr.text((tx, 84 * SS), "Finds the four corners of a sheet of paper in a photo", font=f_sub, fill=hexrgb(MUTED))
        dr.text((tx, 106 * SS), "with classical computer vision.  C++17 · OpenCV 4", font=f_sub, fill=hexrgb(MUTED))
        dr.rounded_rectangle([tx, 140 * SS, (W - 28) * SS, (H - 22) * SS], radius=10 * SS, fill=hexrgb(PANEL), outline=hexrgb(BORDER), width=SS)
        dr.ellipse([tx + 14 * SS, 152 * SS, tx + 24 * SS, 162 * SS], fill=hexrgb(RED))
        dr.ellipse([tx + 30 * SS, 152 * SS, tx + 40 * SS, 162 * SS], fill=hexrgb(YELLOW))
        dr.ellipse([tx + 46 * SS, 152 * SS, tx + 56 * SS, 162 * SS], fill=hexrgb(GREEN))
        dr.text((tx + 70 * SS, 150 * SS), "pipeline trace, values from a real run", font=f_small, fill=hexrgb(MUTED))
        y = 180 * SS
        for t0, line in log:
            if f >= t0:
                col = hexrgb(ORANGE) if line.startswith("IoU") else hexrgb(TEXT)
                dr.text((tx + 16 * SS, y), ">", font=f_log, fill=hexrgb(GREEN))
                dr.text((tx + 34 * SS, y), line, font=f_log, fill=col)
            y += 27 * SS
        if (f // 4) % 2 == 0:
            cur_line = sum(1 for t0, _ in log if f >= t0)
            cy = 180 * SS + cur_line * 27 * SS
            if cur_line < len(log):
                dr.rectangle([tx + 16 * SS, cy + 2 * SS, tx + 25 * SS, cy + 18 * SS], fill=hexrgb(TEXT))
        # legend
        if f >= 62:
            ly = (H - 38) * SS
            dr.line([tx + 16 * SS, ly, tx + 46 * SS, ly], fill=hexrgb(ORANGE), width=3 * SS)
            dr.text((tx + 54 * SS, ly - 9 * SS), "detected", font=f_small, fill=hexrgb(TEXT))
            dr.line([tx + 140 * SS, ly, tx + 170 * SS, ly], fill=hexrgb(GREEN), width=2 * SS)
            dr.text((tx + 178 * SS, ly - 9 * SS), "ground truth", font=f_small, fill=hexrgb(TEXT))
            dr.text((tx + 300 * SS, ly - 9 * SS), "synthetic scene img_1", font=f_small, fill=hexrgb(MUTED))
        frames.append(canvas.resize((W, H), Image.LANCZOS))
        durations.append(2600 if f == n_frames - 1 else 90)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=durations, loop=0, quality=82, method=6)
    print(f"wrote {out_path} ({Path(out_path).stat().st_size / 1024:.0f} KiB)")


def render_pipeline(stage_dir, out_path):
    """Stage-by-stage slideshow of the real intermediate products."""
    d = json.loads((stage_dir / "stages.json").read_text())
    W, H = 860, 470
    SS = 2
    scored = [c for c in d["candidates"] if c["status"] == "scored"]
    win = next(c for c in d["candidates"] if c["source"] == d["chosen"])
    full_w, full_h = int(d["W"] / d["scale"] + 0.5), int(d["H"] / d["scale"] + 0.5)
    eq = cv2.imread(str(stage_dir / "02_clahe.png"), 0)
    max_grad = float(cv2.magnitude(cv2.Sobel(eq, cv2.CV_32F, 1, 0), cv2.Sobel(eq, cv2.CV_32F, 0, 1)).max())
    stages = [
        ("00_input.png", "Resize", f"cv::resize(src, mini, {{}}, s, s, INTER_AREA)",
         [f"s = 600 / max(cols, rows) = {d['scale']:.3f}", f"{full_w}x{full_h} -> {d['W']}x{d['H']}",
          "All later coordinates live in this 600 px frame."]),
        ("01_gray.png", "Grayscale", "cv::cvtColor(img, gray, COLOR_BGR2GRAY)",
         ["Y = 0.299 R + 0.587 G + 0.114 B", "Colour is discarded; only luminance is used."]),
        ("02_clahe.png", "CLAHE", "cv::createCLAHE(3.875, Size(9, 9))->apply(gray, eq)",
         ["Histogram equalisation in 9x9 tiles,", "contrast limited by a clip on each tile histogram.",
          "Faint edges become stronger (so does texture)."]),
        ("03_gradient.png", "Gradient magnitude", "Sobel x, Sobel y -> cv::magnitude",
         ["|G| = sqrt(Gx^2 + Gy^2), 3x3 Sobel kernels", "rescaled to 0..255 by the global maximum",
          f"(max |G| on this image = {max_grad:.1f})"]),
        ("04_otsu.png", "Otsu threshold", "cv::threshold(mag, mag, 0, 255, BINARY | OTSU)",
         [f"automatic threshold t* = {int(d['otsuThreshold'])}", "maximises the between-class variance",
          "of the gradient histogram."]),
        ("05_closed.png", "Morphological closing", "cv::morphologyEx(mag, mag, MORPH_CLOSE, Mat(), {-1,-1}, 4)",
         ["4 dilations then 4 erosions, 3x3 square", "bridges gaps in the paper outline and",
          "merges text strokes into blobs."]),
        ("06_contours.png", "Contours", "cv::findContours(mag, C, RETR_LIST, CHAIN_APPROX_SIMPLE)",
         [f"{d['contours']} contours (outer and inner borders)", "every contour feeds two candidate generators."]),
        ("07_candidates.png", "Candidates & score", "approxPolyDP  |  minAreaRect  |  FastLineDetector",
         [f"{len(d['candidates'])} quadrilaterals, {len(scored)} pass the gates",
          "S = .329 area + .266 white + .208 edge + .197 AR", f"winner: {d['chosen']}  (S = {win['score']:.3f})"]),
        ("00_input.png", "Result", "clip to the image, compare with ground truth",
         ["orange: detected quadrilateral", "green: ground truth", f"IoU = {d['iou']:.3f}"]),
    ]
    f_h = ImageFont.truetype(INTER_BOLD, 26 * SS)
    f_code = ImageFont.truetype(JB_MONO, 12 * SS)
    f_txt = ImageFont.truetype(INTER, 15 * SS)
    f_idx = ImageFont.truetype(JB_MONO, 13 * SS)
    f_dot = ImageFont.truetype(INTER, 10 * SS)
    k = 400 / d["H"]
    pw, ph = int(d["W"] * k), 400
    ox, oy = 26, 34

    def stage_image(i):
        im = load_rgb(stage_dir / stages[i][0]).resize((pw * SS, ph * SS), Image.LANCZOS)
        if i == len(stages) - 1:
            dr = ImageDraw.Draw(im, "RGBA")
            draw_poly(dr, d["gt"], k * SS, 0, 0, hexrgb(GREEN) + (255,), 2 * SS, dash=7 * SS)
            draw_poly(dr, d["final"], k * SS, 0, 0, hexrgb(ORANGE) + (255,), 3 * SS)
        return im

    def frame(i, img=None):
        name, title, code, lines = stages[i]
        c = Image.new("RGB", (W * SS, H * SS), hexrgb(BG))
        c.paste(img if img is not None else stage_image(i), (ox * SS, oy * SS))
        dr = ImageDraw.Draw(c, "RGBA")
        dr.rounded_rectangle([ox * SS, oy * SS, (ox + pw) * SS, (oy + ph) * SS], radius=4 * SS, outline=hexrgb(BORDER), width=SS)
        tx = (ox + pw + 30) * SS
        dr.text((tx, 40 * SS), f"STAGE {i + 1} / {len(stages)}", font=f_idx, fill=hexrgb(CYAN))
        dr.text((tx, 62 * SS), title, font=f_h, fill=hexrgb(TEXT))
        dr.rounded_rectangle([tx, 108 * SS, (W - 24) * SS, 138 * SS], radius=6 * SS, fill=hexrgb(PANEL), outline=hexrgb(BORDER), width=SS)
        dr.text((tx + 10 * SS, 116 * SS), code, font=f_code, fill=hexrgb(ORANGE))
        y = 162
        for line in lines:
            dr.text((tx, y * SS), line, font=f_txt, fill=hexrgb(TEXT))
            y += 26
        # progress rail
        ry = (H - 40) * SS
        x0, x1 = tx, (W - 40) * SS
        dr.line([x0, ry, x1, ry], fill=hexrgb(BORDER), width=2 * SS)
        for j in range(len(stages)):
            x = x0 + (x1 - x0) * j / (len(stages) - 1)
            col = hexrgb(CYAN) if j <= i else hexrgb(BORDER)
            r = 7 if j == i else 5
            dr.ellipse([x - r * SS, ry - r * SS, x + r * SS, ry + r * SS], fill=col)
            if j == i:
                dr.text((x, ry + 14 * SS), str(j + 1), font=f_dot, fill=hexrgb(TEXT), anchor="mt")
        return c.resize((W, H), Image.LANCZOS)

    # only the picture cross-fades; the text of the next stage appears at once
    frames, durations = [], []
    images = [stage_image(i) for i in range(len(stages))]
    for i in range(len(stages)):
        frames.append(frame(i))
        durations.append(2400 if i < len(stages) - 1 else 3600)
        j = (i + 1) % len(stages)
        for a in (0.25, 0.5, 0.75):
            frames.append(frame(j, Image.blend(images[i], images[j], a)))
            durations.append(70)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=durations, loop=0, quality=85, method=6)
    print(f"wrote {out_path} ({Path(out_path).stat().st_size / 1024:.0f} KiB)")


def render_results(run_dir, stages_dir, out_path):
    """Side-by-side drawBoxes() outputs of the real run (red: detected, green: GT)."""
    tiles = []
    f = ImageFont.truetype(INTER_BOLD, 17)
    for name in ("img_1", "img_2", "img_3"):
        d = json.loads((stages_dir / name / "stages.json").read_text())
        im = load_rgb(run_dir / "output" / f"{name}_boxes.png")
        im = im.resize((300, 400), Image.LANCZOS)
        tile = Image.new("RGB", (300, 440), hexrgb(BG))
        tile.paste(im, (0, 0))
        dr = ImageDraw.Draw(tile)
        dr.text((150, 420), f"{name}   IoU = {d['iou']:.3f}", font=f, fill=hexrgb(TEXT), anchor="mm")
        tiles.append(tile)
    out = Image.new("RGB", (3 * 300 + 2 * 12, 440), hexrgb(BG))
    for i, t in enumerate(tiles):
        out.paste(t, (i * 312, 0))
    out.save(out_path, quality=86)
    print(f"wrote {out_path}")


# ---------------------------------------------------------------------------
# Vector figures
# ---------------------------------------------------------------------------


def fig_clahe(stage_dir, out):
    gray = cv2.imread(str(stage_dir / "01_gray.png"), 0)
    eq = cv2.imread(str(stage_dir / "02_clahe.png"), 0)
    rows, cols = gray.shape
    tiles = 9
    pad_r = (tiles - rows % tiles) % tiles
    pad_c = (tiles - cols % tiles) % tiles
    src = cv2.copyMakeBorder(gray, 0, pad_r, 0, pad_c, cv2.BORDER_REFLECT_101)
    th, tw = src.shape[0] // tiles, src.shape[1] // tiles
    total = th * tw
    clip = max(int(3.875 * total / 256), 1)
    # tile (row 6, col 1) contains the left border of the sheet: background and paper
    ty, tx = 6, 1
    tile = src[ty * th:(ty + 1) * th, tx * tw:(tx + 1) * tw]
    hist = np.bincount(tile.ravel(), minlength=256).astype(int)
    clipped = hist.copy()
    excess = int(np.maximum(hist - clip, 0).sum())
    clipped = np.minimum(hist, clip)
    batch = excess // 256
    residual = excess - batch * 256
    clipped += batch
    if residual:
        step = max(256 // residual, 1)
        i = 0
        while i < 256 and residual > 0:
            clipped[i] += 1
            i += step
            residual -= 1
    scale = 255.0 / total
    lut = np.clip(np.rint(np.cumsum(clipped) * scale), 0, 255)
    lut_he = np.clip(np.rint(np.cumsum(hist) * scale), 0, 255)
    # check: at the centre of the tile the output equals this LUT (bilinear weights ~ 1)
    cy, cx = int((ty + 0.5) * th), int((tx + 0.5) * tw)
    assert abs(int(eq[cy, cx]) - int(lut[gray[cy, cx]])) <= 1, (eq[cy, cx], lut[gray[cy, cx]])

    T = 12.0
    svg = Svg(860, 450, "CLAHE on one real tile",
              f"tile ({ty},{tx}) of the 9x9 grid, {tw}x{th} px  |  clip limit = int(3.875 * {total} / 256) = {clip} counts per bin")
    # left: histogram panel
    X0, Y0, PW, PH = 40, 90, 512, 270
    ymax = clip * 3.2
    svg.add(f'<rect x="{X0}" y="{Y0}" width="{PW}" height="{PH}" fill="{PANEL}" stroke="{BORDER}" rx="6"/>')
    base = Y0 + PH - 20
    sy = (PH - 40) / ymax
    bw = PW / 256
    w_bars = svg.window(T, 0.0, T - 0.6)
    w_clip = svg.window(T, 2.0, T - 0.6)
    bars_before, bars_after, tops = [], [], []
    for i in range(256):
        h0 = min(hist[i], ymax) * sy
        h1 = min(clipped[i], ymax) * sy
        x = X0 + i * bw
        # SMIL: bar shrinks to the clip and rises by the redistributed batch
        anim = (f'<animate attributeName="height" dur="{T}s" repeatCount="indefinite" '
                f'values="{h0:.1f};{h0:.1f};{h1:.1f};{h1:.1f}" keyTimes="0;{3.2 / T:.3f};{4.6 / T:.3f};1"/>'
                f'<animate attributeName="y" dur="{T}s" repeatCount="indefinite" '
                f'values="{base - h0:.1f};{base - h0:.1f};{base - h1:.1f};{base - h1:.1f}" keyTimes="0;{3.2 / T:.3f};{4.6 / T:.3f};1"/>')
        bars_before.append(f'<rect x="{x:.2f}" y="{base - h0:.1f}" width="{bw * 0.9:.2f}" height="{h0:.1f}" fill="{BLUE}">{anim}</rect>')
        if hist[i] > clip:
            ex = (min(hist[i], ymax) - clip) * sy
            tops.append(f'<rect x="{x:.2f}" y="{base - clip * sy - ex:.1f}" width="{bw * 0.9:.2f}" height="{ex:.1f}" fill="{RED}"/>')
    svg.add(f'<g class="{w_bars}">' + "".join(bars_before) + "</g>")
    w_red = svg.window(T, 2.2, 3.3)
    svg.add(f'<g class="{w_red}">' + "".join(tops) + "</g>")
    peak = int(np.argmax(hist))
    if hist[peak] > ymax:
        svg.add(f'<text class="{w_bars}" x="{X0 + peak * bw:.1f}" y="{Y0 + 54}" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">peak {hist[peak]} (truncated)</text>')
    svg.add(f'<line class="{w_clip}" x1="{X0}" x2="{X0 + PW}" y1="{base - clip * sy:.1f}" y2="{base - clip * sy:.1f}" stroke="{RED}" stroke-dasharray="5 4" stroke-width="1.5"/>')
    svg.add(f'<text class="{w_clip}" x="{X0 + PW - 6}" y="{base - clip * sy - 6:.1f}" font-family="{MONO}" font-size="11" fill="{RED}" text-anchor="end">clip = {clip}</text>')
    w_red2 = svg.window(T, 3.3, T - 0.6)
    svg.add(f'<text class="{w_red2}" x="{X0 + 10}" y="{Y0 + 34}" font-family="{MONO}" font-size="11" fill="{TEXT}">excess {excess} counts -&gt; +{batch} to every bin (+1 to {excess - batch * 256} bins)</text>')
    svg.add(f'<line x1="{X0}" x2="{X0 + PW}" y1="{base}" y2="{base}" stroke="{MUTED}"/>')
    for v in (0, 64, 128, 192, 255):
        svg.text(X0 + v * bw, base + 14, str(v), size=10, fill=MUTED, anchor="middle", mono=True)
    svg.text(X0, Y0 + PH + 22, "grey level of the tile (bars: pixel counts)", size=11, fill=MUTED)

    # right: LUT panel
    LX, LY, LS = 600, 90, 230
    svg.add(f'<rect x="{LX}" y="{LY}" width="{LS}" height="{LS}" fill="{PANEL}" stroke="{BORDER}" rx="6"/>')
    def curve(l):
        return " ".join(f"{LX + i * LS / 255:.1f},{LY + LS - l[i] * LS / 255:.1f}" for i in range(256))
    svg.add(f'<polyline points="{LX},{LY + LS} {LX + LS},{LY}" fill="none" stroke="{BORDER}" stroke-dasharray="3 3"/>')
    d_he = svg.draw(T, 5.0, 6.6)
    d_cl = svg.draw(T, 6.6, 8.4)
    svg.add(f'<polyline class="{d_he}" pathLength="1" points="{curve(lut_he)}" fill="none" stroke="{MUTED}" stroke-width="1.5"/>')
    svg.add(f'<polyline class="{d_cl}" pathLength="1" points="{curve(lut)}" fill="none" stroke="{ORANGE}" stroke-width="2.5"/>')
    svg.text(LX + LS / 2, LY + LS + 18, "input grey level", size=11, fill=MUTED, anchor="middle")
    svg.text(LX - 8, LY + LS / 2, "output", size=11, fill=MUTED, anchor="middle", extra=f'transform="rotate(-90 {LX - 8} {LY + LS / 2})"')
    w_l1 = svg.window(T, 5.0, T - 0.6)
    w_l2 = svg.window(T, 6.6, T - 0.6)
    svg.add(f'<g class="{w_l1}"><line x1="{LX + 10}" x2="{LX + 30}" y1="{LY + LS + 40}" y2="{LY + LS + 40}" stroke="{MUTED}" stroke-width="2"/>'
            f'<text x="{LX + 36}" y="{LY + LS + 44}" font-family="{SANS}" font-size="11" fill="{TEXT}">plain equalisation (no clip)</text></g>')
    svg.add(f'<g class="{w_l2}"><line x1="{LX + 10}" x2="{LX + 30}" y1="{LY + LS + 60}" y2="{LY + LS + 60}" stroke="{ORANGE}" stroke-width="2.5"/>'
            f'<text x="{LX + 36}" y="{LY + LS + 64}" font-family="{SANS}" font-size="11" fill="{TEXT}">CLAHE look-up table of this tile</text></g>')
    # phase captions
    caps = [(0.0, 2.0, "1  histogram of the tile"), (2.0, 3.3, "2  bins above the clip limit"),
            (3.3, 5.0, "3  excess is redistributed uniformly"), (5.0, T - 0.6, "4  LUT = scaled cumulative histogram (slope limited by the clip)")]
    for a, b, s in caps:
        w = svg.window(T, a, b)
        svg.add(f'<text class="{w}" x="40" y="408" font-family="{SANS}" font-size="14" font-weight="600" fill="{CYAN}">{esc(s)}</text>')
    svg.text(40, 432, "Each output pixel blends the LUTs of its 4 nearest tiles (bilinear), so tile borders do not show.", size=11, fill=MUTED)
    svg.save(out)


def fig_sobel(stage_dir, d, out):
    eq = cv2.imread(str(stage_dir / "02_clahe.png"), 0)
    sx = cv2.Sobel(eq, cv2.CV_32F, 1, 0)
    sy_ = cv2.Sobel(eq, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(sx, sy_)
    mx = float(mag.max())
    # patch on the left border of the sheet, between ground-truth TL and BL
    gt = np.array(d["gt"])
    left = sorted(gt, key=lambda p: p[0])[:2]
    t = 0.5
    px = int(left[0][0] + t * (left[1][0] - left[0][0]))
    py = int(left[0][1] + t * (left[1][1] - left[0][1]))
    N = 7
    x0, y0 = px - N // 2, py - N // 2
    P = eq[y0:y0 + N, x0:x0 + N].astype(int)
    KX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    KY = KX.T
    T_slot = 0.55
    M = N - 2
    T = M * M * T_slot + 2.5
    svg = Svg(880, 470, "Sobel gradient on a real 7x7 patch",
              f"CLAHE image around ({px}, {py}), on the left border of the sheet  |  |G| rescaled by 255 / max|G| = 255 / {mx:.1f}")
    cs = 40
    GX, GY = 40, 110
    for r in range(N):
        for c in range(N):
            v = P[r, c]
            svg.add(f'<rect x="{GX + c * cs}" y="{GY + r * cs}" width="{cs - 2}" height="{cs - 2}" rx="3" fill="rgb({v},{v},{v})"/>')
            svg.text(GX + c * cs + cs / 2 - 1, GY + r * cs + cs / 2 + 4, str(v), size=11, fill="#000" if v > 110 else "#fff", anchor="middle", mono=True)
    svg.text(GX, GY - 12, "input pixels (eq)", size=12, fill=MUTED)
    # kernels
    KXp, KYp = 360, 110
    for kk, (K, name, col) in enumerate(((KX, "Kx", ORANGE), (KY, "Ky", PURPLE))):
        bx = KXp + kk * 140
        svg.text(bx, KYp - 12, name, size=12, fill=col, weight=700)
        for r in range(3):
            for c in range(3):
                svg.add(f'<rect x="{bx + c * 34}" y="{KYp + r * 34}" width="32" height="32" rx="3" fill="{PANEL}" stroke="{col}" stroke-opacity="0.5"/>')
                svg.text(bx + c * 34 + 16, KYp + r * 34 + 21, str(K[r, c]), size=12, fill=TEXT, anchor="middle", mono=True)
    # output grid
    OX, OY = 640, 150
    ocs = 40
    svg.text(OX, OY - 12, "|G| (0..255 after rescale)", size=12, fill=MUTED)
    for r in range(M):
        for c in range(M):
            svg.add(f'<rect x="{OX + c * ocs}" y="{OY + r * ocs}" width="{ocs - 2}" height="{ocs - 2}" rx="3" fill="{PANEL}" stroke="{BORDER}"/>')
    for idx in range(M * M):
        r, c = divmod(idx, M)
        win = P[r:r + 3, c:c + 3]
        gx = int((win * KX).sum())
        gy = int((win * KY).sum())
        assert gx == int(sx[y0 + r + 1, x0 + c + 1]) and gy == int(sy_[y0 + r + 1, x0 + c + 1])
        g = math.hypot(gx, gy)
        g8 = int(np.clip(np.rint(g * 255 / (mx + 1e-3)), 0, 255))
        t_on = idx * T_slot
        w_slot = svg.window(T, t_on, t_on + T_slot, fade=0.08)
        w_keep = svg.window(T, t_on, T - 0.5, fade=0.15)
        svg.add(f'<rect class="{w_slot}" x="{GX + c * cs - 2}" y="{GY + r * cs - 2}" width="{3 * cs + 2}" height="{3 * cs + 2}" rx="5" fill="none" stroke="{CYAN}" stroke-width="3"/>')
        svg.add(f'<g class="{w_slot}">'
                f'<text x="360" y="260" font-family="{MONO}" font-size="14" fill="{ORANGE}">Gx = {gx:+d}</text>'
                f'<text x="360" y="284" font-family="{MONO}" font-size="14" fill="{PURPLE}">Gy = {gy:+d}</text>'
                f'<text x="360" y="312" font-family="{MONO}" font-size="14" fill="{TEXT}">|G| = sqrt(Gx² + Gy²) = {g:.1f}</text>'
                f'<text x="360" y="336" font-family="{MONO}" font-size="14" fill="{CYAN}">-&gt; {g:.1f} * 255 / {mx:.1f} = {g8}</text>'
                f'<rect x="{OX + c * ocs - 2}" y="{OY + r * ocs - 2}" width="{ocs + 2}" height="{ocs + 2}" rx="4" fill="none" stroke="{CYAN}" stroke-width="2"/>'
                f'</g>')
        svg.add(f'<g class="{w_keep}"><rect x="{OX + c * ocs}" y="{OY + r * ocs}" width="{ocs - 2}" height="{ocs - 2}" rx="3" fill="rgb({g8},{g8},{g8})"/>'
                f'<text x="{OX + c * ocs + ocs / 2 - 1}" y="{OY + r * ocs + ocs / 2 + 4}" font-family="{MONO}" font-size="11" fill="{"#000" if g8 > 110 else "#fff"}" text-anchor="middle">{g8}</text></g>')
    svg.text(40, 418, "OpenCV computes Gx and Gy as CV_32F images; they are exact integers because the input is 8-bit.", size=12, fill=MUTED)
    svg.text(40, 438, "At the image border the kernel reads mirrored pixels (BORDER_REFLECT_101).", size=12, fill=MUTED)
    svg.save(out)
    return mx


def fig_otsu(stage_dir, d, out):
    mag8 = cv2.imread(str(stage_dir / "03_gradient.png"), 0)
    h = np.bincount(mag8.ravel(), minlength=256).astype(float)
    p = h / h.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sb = np.nan_to_num(sb)
    t_star = int(np.argmax(sb))
    assert t_star == int(d["otsuThreshold"]), (t_star, d["otsuThreshold"])
    frac = (mag8 > t_star).mean()
    T = 11.0
    svg = Svg(860, 400, "Otsu's threshold on the real gradient histogram",
              f"t* = argmax σ²_B(t) = {t_star}  ->  {100 * frac:.1f} % of the pixels become edge pixels (255)")
    X0, Y0, PW, PH = 50, 90, 760, 230
    svg.add(f'<rect x="{X0}" y="{Y0}" width="{PW}" height="{PH}" fill="{PANEL}" stroke="{BORDER}" rx="6"/>')
    base = Y0 + PH - 16
    lh = np.log10(1 + h)
    sy = (PH - 36) / lh.max()
    bw = PW / 256
    bars0, bars1 = [], []
    for i in range(256):
        hh = lh[i] * sy
        r = f'<rect x="{X0 + i * bw:.2f}" y="{base - hh:.1f}" width="{bw * 0.85:.2f}" height="{hh:.1f}"/>'
        (bars0 if i <= t_star else bars1).append(r)
    w_cls = svg.window(T, 7.6, T - 0.4)
    svg.add(f'<g fill="{MUTED}">' + "".join(bars0 + bars1) + "</g>")
    svg.add(f'<g class="{w_cls}" fill="{BLUE}">' + "".join(bars0) + "</g>")
    svg.add(f'<g class="{w_cls}" fill="{ORANGE}">' + "".join(bars1) + "</g>")
    # sigma_B curve revealed by an animated clip rectangle
    sbn = sb / sb.max()
    curve = " ".join(f"{X0 + i * bw:.1f},{base - sbn[i] * (PH - 40):.1f}" for i in range(256))
    sweep_end = 6.0
    kt = f"0;{sweep_end / T:.3f};1"
    svg.add(f'<clipPath id="reveal"><rect x="{X0}" y="{Y0}" width="0" height="{PH}">'
            f'<animate attributeName="width" dur="{T}s" repeatCount="indefinite" values="0;{PW};{PW}" keyTimes="{kt}"/></rect></clipPath>')
    svg.add(f'<polyline clip-path="url(#reveal)" points="{curve}" fill="none" stroke="{CYAN}" stroke-width="2.5"/>')
    xs = X0 + t_star * bw
    svg.add(f'<line x1="{X0}" x2="{X0}" y1="{Y0 + 6}" y2="{base}" stroke="{TEXT}" stroke-width="1.5">'
            f'<animate attributeName="x1" dur="{T}s" repeatCount="indefinite" values="{X0};{X0 + PW};{xs:.1f};{xs:.1f}" keyTimes="0;{sweep_end / T:.3f};{7.2 / T:.3f};1"/>'
            f'<animate attributeName="x2" dur="{T}s" repeatCount="indefinite" values="{X0};{X0 + PW};{xs:.1f};{xs:.1f}" keyTimes="0;{sweep_end / T:.3f};{7.2 / T:.3f};1"/></line>')
    w_star = svg.window(T, 7.2, T - 0.4)
    svg.add(f'<g class="{w_star}"><circle cx="{xs:.1f}" cy="{base - (PH - 40):.1f}" r="5" fill="{CYAN}"/>'
            f'<text x="{xs + 10:.1f}" y="{base - (PH - 40) + 4:.1f}" font-family="{MONO}" font-size="13" fill="{TEXT}">t* = {t_star}</text></g>')
    for v in (0, 64, 128, 192, 255):
        svg.text(X0 + v * bw, base + 13, str(v), size=10, fill=MUTED, anchor="middle", mono=True)
    svg.text(X0, Y0 + PH + 24, "bars: log10(1 + count) of the rescaled gradient magnitude    cyan: between-class variance σ²_B(t), normalised", size=11, fill=MUTED)
    w1 = svg.window(T, 0, 7.2)
    w2 = svg.window(T, 7.6, T - 0.4)
    svg.add(f'<text class="{w1}" x="50" y="370" font-family="{MONO}" font-size="13" fill="{TEXT}">σ²_B(t) = ω0(t) ω1(t) [μ0(t) − μ1(t)]²     scanning t = 0 … 255</text>')
    svg.add(f'<text class="{w2}" x="50" y="370" font-family="{MONO}" font-size="13" fill="{TEXT}">'
            f'<tspan fill="{BLUE}">class 0: |G| ≤ {t_star} -&gt; 0</tspan>     <tspan fill="{ORANGE}">class 1: |G| &gt; {t_star} -&gt; 255</tspan></text>')
    svg.save(out)
    return t_star, frac


def runs_path(mask, cs, ox, oy):
    parts = []
    for r in range(mask.shape[0]):
        c = 0
        row = mask[r]
        while c < len(row):
            if row[c]:
                s = c
                while c < len(row) and row[c]:
                    c += 1
                parts.append(f"M{ox + s * cs:.1f} {oy + r * cs:.1f}h{(c - s) * cs:.1f}v{cs:.1f}h{-(c - s) * cs:.1f}z")
            else:
                c += 1
    return "".join(parts)


def fig_closing(stage_dir, out):
    otsu = cv2.imread(str(stage_dir / "04_otsu.png"), 0) > 0
    closed = cv2.imread(str(stage_dir / "05_closed.png"), 0) > 0

    def shift_or(a, fill, op):
        P = np.pad(a, 1, constant_values=fill)
        o = np.full_like(a, fill)
        for dy in range(3):
            for dx in range(3):
                o = op(o, P[dy:dy + a.shape[0], dx:dx + a.shape[1]])
        return o

    seq = [otsu]
    for _ in range(4):
        seq.append(shift_or(seq[-1], False, np.logical_or))
    for _ in range(4):
        seq.append(shift_or(seq[-1], True, np.logical_and))
    assert np.array_equal(seq[-1], closed)
    # crop at the end of a paragraph: glyph outlines above, empty margin below
    y0, x0 = 396, 280
    Hc, Wc = 36, 56
    crop = [s[y0:y0 + Hc, x0:x0 + Wc] for s in seq]
    labels = ["Otsu output"] + [f"dilate {i}/4" for i in range(1, 5)] + [f"erode {i}/4" for i in range(1, 5)]
    labels[-1] += "  =  closed"
    cs = 10
    svg = Svg(860, 540, "Morphological closing, 4 iterations, on a real crop",
              f"pixels x {x0}..{x0 + Wc - 1}, y {y0}..{y0 + Hc - 1} of the Otsu mask  |  3x3 square, dilate x4 then erode x4")
    GX, GY = 40, 86
    slot = 1.15
    T = len(crop) * slot + 1.5
    svg.add(f'<rect x="{GX - 2}" y="{GY - 2}" width="{Wc * cs + 4}" height="{Hc * cs + 4}" fill="#000" stroke="{BORDER}"/>')
    for k, m in enumerate(crop):
        t_on = k * slot
        t_off = (k + 1) * slot if k < len(crop) - 1 else T - 0.3
        w = svg.window(T, t_on, t_off, fade=0.12)
        path = runs_path(m, cs, GX, GY)
        extra = ""
        if k > 0:
            added = m & ~crop[k - 1]
            removed = crop[k - 1] & ~m
            if added.any():
                extra += f'<path d="{runs_path(added, cs, GX, GY)}" fill="{CYAN}"/>'
            if removed.any():
                extra += f'<path d="{runs_path(removed, cs, GX, GY)}" fill="{RED}" fill-opacity="0.65"/>'
        svg.add(f'<g class="{w}"><path d="{path}" fill="{TEXT}"/>{extra}'
                f'<text x="{GX}" y="{GY + Hc * cs + 30}" font-family="{SANS}" font-size="16" font-weight="700" fill="{CYAN}">{esc(labels[k])}</text></g>')
    # grid lines
    gl = "".join(f"M{GX + c * cs} {GY}v{Hc * cs}" for c in range(Wc + 1)) + "".join(f"M{GX} {GY + r * cs}h{Wc * cs}" for r in range(Hc + 1))
    svg.add(f'<path d="{gl}" stroke="{BG}" stroke-width="1" stroke-opacity="0.6"/>')
    lx = GX + Wc * cs + 30
    svg.text(lx, 100, "structuring element", size=12, fill=MUTED)
    for r in range(3):
        for c in range(3):
            svg.add(f'<rect x="{lx + c * 18}" y="{110 + r * 18}" width="16" height="16" fill="{TEXT}"/>')
    svg.add(f'<rect x="{lx + 18}" y="{128}" width="16" height="16" fill="none" stroke="{ORANGE}" stroke-width="2"/>')
    svg.text(lx, 190, "dilate: a pixel turns on if", size=12)
    svg.text(lx, 206, "any of its 9 neighbours is on", size=12)
    svg.text(lx, 236, "erode: a pixel stays on only", size=12)
    svg.text(lx, 252, "if all 9 neighbours are on", size=12)
    svg.add(f'<rect x="{lx}" y="280" width="12" height="12" fill="{CYAN}"/>')
    svg.text(lx + 18, 290, "just switched on", size=12)
    svg.add(f'<rect x="{lx}" y="300" width="12" height="12" fill="{RED}" fill-opacity="0.65"/>')
    svg.text(lx + 18, 310, "just switched off", size=12)
    svg.text(lx, 350, "Net effect: gaps narrower than", size=12, fill=MUTED)
    svg.text(lx, 366, "~8 px are filled; text strokes", size=12, fill=MUTED)
    svg.text(lx, 382, "fuse into solid blobs.", size=12, fill=MUTED)
    svg.save(out)


def dp_open(P, a, b, eps, steps, depth=0):
    """Recursive Douglas-Peucker on P[a..b] (inclusive); records each decision."""
    if b - a < 2:
        return [a, b]
    A, B = P[a], P[b]
    AB = B - A
    L = np.hypot(*AB)
    idx = np.arange(a + 1, b)
    dist = np.abs(AB[0] * (P[idx, 1] - A[1]) - AB[1] * (P[idx, 0] - A[0])) / L
    j = int(np.argmax(dist))
    far, dmax = idx[j], float(dist[j])
    steps.append({"a": a, "b": b, "far": int(far), "d": dmax, "split": dmax > eps})
    if dmax > eps:
        left = dp_open(P, a, far, eps, steps, depth + 1)
        right = dp_open(P, far, b, eps, steps, depth + 1)
        return left[:-1] + right
    return [a, b]


def fig_dp(d, out):
    C = np.array(d["largestContourPoints"], float)
    n = len(C)
    peri = cv2.arcLength(C.astype(np.int32).reshape(-1, 1, 2), True)
    eps = 0.005 * peri
    approx = np.array(d["largestContourApprox"])
    # start point: OpenCV picks approximately the two mutually farthest points
    s = 0
    for _ in range(3):
        dd = ((C - C[s]) ** 2).sum(1)
        s2 = int(np.argmax(dd))
        s, e = s2, s
    i0, i1 = sorted((s, e))
    R = np.roll(C, -i0, axis=0)
    k = i1 - i0
    steps = []
    chainA = dp_open(R, 0, k, eps, steps)
    R2 = np.vstack([R[k:], R[:1]])
    steps2 = []
    chainB = dp_open(R2, 0, len(R2) - 1, eps, steps2)
    keep = [tuple(R[i]) for i in chainA[:-1]] + [tuple(R2[i]) for i in chainB[:-1]]
    assert set(map(tuple, approx.astype(float))) == set(keep), (keep, approx)

    svg = Svg(860, 520, "Douglas–Peucker (approxPolyDP) on the real outer contour",
              f"{n} contour points (CHAIN_APPROX_SIMPLE)  |  perimeter {peri:.1f} px  |  ε = 0.005 · perimeter = {eps:.2f} px")
    sc = 420 / 600 * 0.95
    ox, oy = 40, 80
    def P(p):
        return ox + p[0] * sc, oy + p[1] * sc
    pts_all = " ".join(f"{P(p)[0]:.1f},{P(p)[1]:.1f}" for p in C)
    svg.add(f'<polygon points="{pts_all}" fill="none" stroke="{BORDER}" stroke-width="1"/>')
    for p in C:
        x, y = P(p)
        svg.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.6" fill="{MUTED}"/>')
    allsteps = [(R, st) for st in steps] + [(R2, st) for st in steps2]
    slot = 1.7
    T = len(allsteps) * slot + 4.5
    for i, (src, st) in enumerate(allsteps):
        A, B, F = src[st["a"]], src[st["b"]], src[st["far"]]
        (ax, ay), (bx, by), (fx, fy) = P(A), P(B), P(F)
        # foot of the perpendicular
        ab = B - A
        tt = np.dot(F - A, ab) / np.dot(ab, ab)
        foot = A + tt * ab
        qx, qy = P(foot)
        t_on = i * slot
        w = svg.window(T, t_on, t_on + slot, fade=0.1)
        col = ORANGE if st["split"] else GREEN
        verdict = f"d = {st['d']:.2f} &gt; ε  -&gt; split" if st["split"] else f"d = {st['d']:.2f} ≤ ε  -&gt; keep chord"
        svg.add(f'<g class="{w}"><line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{col}" stroke-width="{2 * eps * sc:.1f}" stroke-opacity="0.18" stroke-linecap="round"/>'
                f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{col}" stroke-width="2"/>'
                f'<line x1="{fx:.1f}" y1="{fy:.1f}" x2="{qx:.1f}" y2="{qy:.1f}" stroke="{TEXT}" stroke-dasharray="3 2"/>'
                f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="5" fill="none" stroke="{TEXT}" stroke-width="2"/>'
                f'<text x="470" y="150" font-family="{MONO}" font-size="14" fill="{TEXT}">step {i + 1} / {len(allsteps)}</text>'
                f'<text x="470" y="176" font-family="{MONO}" font-size="14" fill="{col}">{verdict}</text></g>')
        if st["split"]:
            wk = svg.window(T, t_on + 0.4, T - 0.3, fade=0.15)
            svg.add(f'<circle class="{wk}" cx="{fx:.1f}" cy="{fy:.1f}" r="4.5" fill="{ORANGE}"/>')
    for p in (R[0], R[k]):
        x, y = P(p)
        svg.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{ORANGE}"/>')
    t_fin = len(allsteps) * slot
    wf = svg.window(T, t_fin, T - 0.3)
    q = [P(p) for p in approx]
    svg.add(f'<g class="{wf}"><polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in q)}" fill="{ORANGE}" fill-opacity="0.12" stroke="{ORANGE}" stroke-width="2.5"/>'
            f'<text x="470" y="150" font-family="{MONO}" font-size="14" fill="{ORANGE}">result: {len(approx)} vertices</text>'
            f'<text x="470" y="176" font-family="{MONO}" font-size="13" fill="{TEXT}">{esc(str(approx.tolist()))}</text></g>')
    svg.text(470, 230, "1. start from two far-apart contour points", size=13)
    svg.text(470, 252, "2. for a chord, find the farthest point between", size=13)
    svg.text(470, 274, "3. farther than ε: keep it and recurse on both halves", size=13)
    svg.text(470, 296, "4. within ε: the chord replaces those points", size=13)
    svg.text(470, 340, "detect() keeps the result only if it has exactly 4", size=13, fill=MUTED)
    svg.text(470, 358, "vertices and isContourConvex() is true.", size=13, fill=MUTED)
    svg.text(470, 400, "The shaded band has half-width ε.", size=13, fill=MUTED)
    svg.save(out)
    return eps, peri


def fig_minarearect(d, out):
    C = np.array(d["largestContourPoints"], np.float64)
    hull = cv2.convexHull(C.astype(np.float32).reshape(-1, 1, 2)).reshape(-1, 2).astype(float)
    rr = cv2.minAreaRect(C.astype(np.float32).reshape(-1, 1, 2))
    ref_area = rr[1][0] * rr[1][1]
    rects = []
    m = len(hull)
    for i in range(m):
        a, b = hull[i], hull[(i + 1) % m]
        u = (b - a) / np.linalg.norm(b - a)
        v = np.array([-u[1], u[0]])
        pu, pv = hull @ u, hull @ v
        area = (pu.max() - pu.min()) * (pv.max() - pv.min())
        corners = [u * pu.min() + v * pv.min(), u * pu.max() + v * pv.min(), u * pu.max() + v * pv.max(), u * pu.min() + v * pv.max()]
        ang = math.degrees(math.atan2(u[1], u[0]))
        rects.append((area, corners, ang, i))
    best = min(rects, key=lambda r: r[0])
    assert abs(best[0] - ref_area) / ref_area < 1e-3, (best[0], ref_area)

    svg = Svg(860, 520, "minAreaRect: rotating calipers on the same contour",
              f"convex hull has {m} edges; the minimum-area enclosing rectangle has one side on a hull edge (Freeman & Shapira, 1975)")
    sc = 420 / 600 * 0.95
    ox, oy = 40, 80
    P = lambda p: (ox + p[0] * sc, oy + p[1] * sc)
    svg.add(f'<polygon points="{" ".join(f"{P(p)[0]:.1f},{P(p)[1]:.1f}" for p in C)}" fill="none" stroke="{BORDER}"/>')
    svg.add(f'<polygon points="{" ".join(f"{P(p)[0]:.1f},{P(p)[1]:.1f}" for p in hull)}" fill="{CYAN}" fill-opacity="0.06" stroke="{CYAN}" stroke-width="1.5"/>')
    slot = 0.6
    T = m * slot + 4
    run_min = float("inf")
    for k, (area, corners, ang, i) in enumerate(rects):
        run_min = min(run_min, area)
        a, b = hull[i], hull[(i + 1) % m]
        w = svg.window(T, k * slot, (k + 1) * slot, fade=0.08)
        is_best = area == best[0]
        col = ORANGE if is_best else PURPLE
        svg.add(f'<g class="{w}"><polygon points="{" ".join(f"{P(c)[0]:.1f},{P(c)[1]:.1f}" for c in corners)}" fill="none" stroke="{col}" stroke-width="2"/>'
                f'<line x1="{P(a)[0]:.1f}" y1="{P(a)[1]:.1f}" x2="{P(b)[0]:.1f}" y2="{P(b)[1]:.1f}" stroke="{YELLOW}" stroke-width="4"/>'
                f'<text x="470" y="150" font-family="{MONO}" font-size="14" fill="{TEXT}">hull edge {k + 1}/{m}   angle {ang:7.2f}°</text>'
                f'<text x="470" y="176" font-family="{MONO}" font-size="14" fill="{col}">area {area:10.1f} px²</text>'
                f'<text x="470" y="202" font-family="{MONO}" font-size="14" fill="{MUTED}">best so far {run_min:10.1f} px²</text></g>')
    wf = svg.window(T, m * slot, T - 0.3)
    svg.add(f'<g class="{wf}"><polygon points="{" ".join(f"{P(c)[0]:.1f},{P(c)[1]:.1f}" for c in best[1])}" fill="{ORANGE}" fill-opacity="0.12" stroke="{ORANGE}" stroke-width="2.5"/>'
            f'<polygon points="{" ".join(f"{P(p)[0]:.1f},{P(p)[1]:.1f}" for p in d["largestContourApprox"])}" fill="none" stroke="{GREEN}" stroke-width="1.5" stroke-dasharray="5 3"/>'
            f'<text x="470" y="150" font-family="{MONO}" font-size="14" fill="{ORANGE}">minimum: {best[0]:.1f} px²</text>'
            f'<text x="470" y="176" font-family="{MONO}" font-size="13" fill="{TEXT}">cv::minAreaRect -&gt; {rr[1][0]:.1f} x {rr[1][1]:.1f}, {rr[2]:.2f}°</text>'
            f'<text x="470" y="202" font-family="{MONO}" font-size="13" fill="{GREEN}">dashed: approxPolyDP quadrilateral</text></g>')
    svg.text(470, 250, "Every contour also yields this rectangle as a", size=13)
    svg.text(470, 272, "candidate. A rectangle cannot follow perspective,", size=13)
    svg.text(470, 294, "so it overshoots the tapered side of the sheet,", size=13)
    svg.text(470, 316, "which costs it points in the edge term of the score.", size=13)
    svg.save(out)
    return best[0]


def fig_order(d, out):
    raw = np.array(d["largestContourApprox"], float)
    c = raw.mean(0)
    ang = np.arctan2(raw[:, 1] - c[1], raw[:, 0] - c[0])
    order = np.argsort(ang, kind="stable")
    srt = raw[order]
    tl = 0
    for i in range(1, 4):
        if srt[i, 1] < srt[tl, 1] or (srt[i, 1] == srt[tl, 1] and srt[i, 0] < srt[tl, 0]):
            tl = i
    fin = np.roll(srt, -tl, axis=0)
    svg = Svg(860, 470, "orderCCW(): a canonical vertex order",
              "real approxPolyDP output of scene img_1; image coordinates (y grows downward)")
    sc = 0.62
    ox, oy = 60, 76
    P = lambda p: (ox + p[0] * sc, oy + p[1] * sc)
    T = 12.0
    svg.add(f'<polygon points="{" ".join(f"{P(p)[0]:.1f},{P(p)[1]:.1f}" for p in raw)}" fill="{CYAN}" fill-opacity="0.06" stroke="{CYAN}" stroke-width="1.5"/>')
    cx, cy = P(c)
    w_c = svg.window(T, 2.0, T - 0.3)
    svg.add(f'<g class="{w_c}"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{YELLOW}"/>'
            f'<text x="{cx + 8:.1f}" y="{cy - 6:.1f}" font-family="{MONO}" font-size="12" fill="{YELLOW}">c = mean</text></g>')
    for i, p in enumerate(raw):
        x, y = P(p)
        w_r = svg.window(T, 2.6 + 0.3 * i, T - 0.3)
        svg.add(f'<g class="{w_r}"><line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x:.1f}" y2="{y:.1f}" stroke="{YELLOW}" stroke-dasharray="4 3"/>'
                f'<text x="{(cx + x) / 2 + 6:.1f}" y="{(cy + y) / 2:.1f}" font-family="{MONO}" font-size="11" fill="{YELLOW}">{math.degrees(ang[i]):.1f}°</text></g>')
    # labels: phase 1 raw index, phase 2 sorted index, phase 3 final index
    phases = [(0.0, 4.5, raw, MUTED, "input order (as returned by approxPolyDP)"),
              (4.5, 8.0, srt, PURPLE, "sorted by atan2(y − cy, x − cx), ascending"),
              (8.0, T - 0.3, fin, ORANGE, "rotated so that the top-most vertex is index 0")]
    for a, b, arr, col, cap in phases:
        w = svg.window(T, a, b, fade=0.2)
        g = []
        for i, p in enumerate(arr):
            x, y = P(p)
            dx = 18 if x > cx else -18
            dy = 18 if y > cy else -10
            g.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{col}"/>'
                     f'<text x="{x:.1f}" y="{y + 4:.1f}" font-family="{MONO}" font-size="12" font-weight="700" fill="{BG}" text-anchor="middle">{i}</text>'
                     f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">({int(p[0])},{int(p[1])})</text>')
        svg.add(f'<g class="{w}">' + "".join(g) +
                f'<text x="400" y="110" font-family="{SANS}" font-size="15" font-weight="700" fill="{col}">{esc(cap)}</text></g>')
    # traversal arrows for the final order
    wa = svg.window(T, 8.6, T - 0.3)
    arr = []
    for i in range(4):
        a, b = P(fin[i]), P(fin[(i + 1) % 4])
        mx_, my_ = a[0] + 0.55 * (b[0] - a[0]), a[1] + 0.55 * (b[1] - a[1])
        an = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        arr.append(f'<path d="M-7,-5 L3,0 L-7,5 z" fill="{ORANGE}" transform="translate({mx_:.1f},{my_:.1f}) rotate({an:.1f})"/>')
    svg.add(f'<g class="{wa}">' + "".join(arr) + "</g>")
    svg.text(400, 160, "Ascending atan2 in image coordinates visits left, top,", size=13)
    svg.text(400, 180, "right, bottom: the order is clockwise on screen", size=13)
    svg.text(400, 200, "(counter-clockwise only in a y-up frame, hence the name).", size=13)
    svg.text(400, 240, "Index 0 is the vertex with the smallest y (ties: smallest x);", size=13)
    svg.text(400, 260, "in this photo the top-right corner is the highest one,", size=13)
    svg.text(400, 280, "so index 0 is the top-right corner, not the top-left.", size=13)
    svg.text(400, 330, "Why it matters: evalQuad() measures the aspect ratio", size=13, fill=MUTED)
    svg.text(400, 350, "from |q0 q1| and |q1 q2|, which must be adjacent sides,", size=13, fill=MUTED)
    svg.text(400, 370, "and crossSelf() tests the opposite edges q0q1 and q2q3.", size=13, fill=MUTED)
    svg.save(out)


def fig_scoring(d, out, title_scene="img_1"):
    scored = sorted([c for c in d["candidates"] if c["status"] == "scored"], key=lambda c: -c["score"])
    rejected = [c for c in d["candidates"] if c["status"] != "scored"]
    terms = [("areaFit", 0.329, BLUE, "0.329 · areaFit"), ("wFit", 0.266, CYAN, "0.266 · wFit"),
             ("edgeFit", 0.208, PURPLE, "0.208 · edgeFit"), ("arFit", 0.197, YELLOW, "0.197 · ARfit")]
    rowh = 30
    H = 150 + len(scored) * rowh + 90
    svg = Svg(880, H, f"Candidate leaderboard of scene {title_scene} (real scores)",
              f"{len(d['candidates'])} quadrilaterals generated, {len(scored)} pass the gates, threshold S ≥ 0.3")
    X0, Y0 = 210, 110
    BW = 520  # px per score unit
    T = 10.0
    for j, (k, wgt, col, lab) in enumerate(terms):
        svg.add(f'<rect x="{X0 + j * 150}" y="70" width="12" height="12" fill="{col}"/>')
        svg.text(X0 + j * 150 + 18, 80, lab, size=12, mono=True)
    for i, c in enumerate(scored):
        y = Y0 + i * rowh
        is_best = c["source"] == d["chosen"]
        if is_best:
            svg.add(f'<rect x="20" y="{y - 4}" width="840" height="{rowh - 2}" rx="5" fill="{ORANGE}" fill-opacity="0.10" stroke="{ORANGE}" stroke-opacity="0.6"/>')
        svg.text(30, y + 15, c["source"], size=12, mono=True, fill=ORANGE if is_best else TEXT)
        x = X0
        for j, (k, wgt, col, lab) in enumerate(terms):
            wpx = max(0.0, wgt * c[k]) * BW
            t0 = 0.4 + j * 1.2 + i * 0.05
            if wpx > 0:
                svg.add(f'<rect x="{x:.1f}" y="{y}" width="0" height="{rowh - 12}" fill="{col}">'
                        f'<animate attributeName="width" dur="{T}s" repeatCount="indefinite" values="0;0;{wpx:.1f};{wpx:.1f};0" keyTimes="0;{t0 / T:.3f};{(t0 + 1.0) / T:.3f};{(T - 0.5) / T:.3f};1"/></rect>')
            x += wpx
        wsc = svg.window(T, 5.2, T - 0.5)
        svg.add(f'<text class="{wsc}" x="{x + 8:.1f}" y="{y + 14}" font-family="{MONO}" font-size="12" fill="{TEXT}">{c["score"]:.3f}</text>')
        if is_best:
            svg.add(f'<text class="{wsc}" x="850" y="{y + 15}" font-family="{SANS}" font-size="12" font-weight="700" fill="{ORANGE}" text-anchor="end">selected</text>')
    yb = Y0 + len(scored) * rowh
    tx = X0 + 0.3 * BW
    svg.add(f'<line x1="{tx}" x2="{tx}" y1="{Y0 - 8}" y2="{yb}" stroke="{RED}" stroke-dasharray="4 3"/>')
    svg.text(tx + 4, yb + 14, "S = 0.3 (minimum accepted)", size=11, fill=RED, mono=True)
    svg.add(f'<line x1="{X0}" x2="{X0}" y1="{Y0 - 8}" y2="{yb}" stroke="{MUTED}"/>')
    reasons = {}
    for c in rejected:
        reasons[c["status"]] = reasons.get(c["status"], 0) + 1
    rtxt = ", ".join(f"{v} x {k}" for k, v in reasons.items()) or "none"
    svg.text(30, yb + 44, f"rejected before scoring: {rtxt}", size=12, fill=MUTED)
    rect = next((c for c in scored if c["source"] == d["chosen"].replace("approxPolyDP", "minAreaRect")), None)
    if rect is not None and rect["source"] != d["chosen"]:
        win = scored[0]
        svg.text(30, yb + 64, f"Same contour, two shapes: the selected quadrilateral has edgeFit {win['edgeFit']:.2f}, "
                 f"its enclosing rectangle {rect['edgeFit']:.2f}.", size=12, fill=MUTED)
    svg.save(out)


def fig_fitness(d, stage_dir, out):
    img = cv2.imread(str(stage_dir / "00_input.png"))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    Aimg = d["W"] * d["H"]
    scored = [c for c in d["candidates"] if c["status"] == "scored"]
    vals = []
    for c in scored:
        q = np.array(c["quad"], np.float32)
        r = c["area"] / Aimg
        l01 = np.linalg.norm(q[0] - q[1])
        l12 = np.linalg.norm(q[1] - q[2])
        ar = max(l01, l12) / min(l01, l12)
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.rint(q).astype(np.int32), 255)
        mdoc = cv2.mean(gray, mask)[0]
        mbg = cv2.mean(gray, 255 - mask)[0]
        w = mdoc / mbg if mbg > 1 else 1
        w = 1 / w if w < 1 else w
        wfit = min(max((w - 1) / 0.5, 0), 1)
        assert abs(wfit - c["wFit"]) < 1e-3, (wfit, c["wFit"])
        assert abs((1 - min(abs(ar - 1.414), 1)) - c["arFit"]) < 1e-3
        vals.append((r, ar, w, c["source"] == d["chosen"], c["edgeFit"]))
    svg = Svg(880, 330, "The fitness terms as functions, with the real candidates of img_1",
              "dots: scored candidates (orange: selected); shaded: rejected by a gate")
    panels = [
        ("areaFit(r), r = A / A_img", 0, 1, -0.25, 1, lambda r: 1 - abs(r - 0.458) / 0.458, [v[0] for v in vals], 0.029),
        ("ARfit(ar), ar = long / short side", 1, 3, -0.05, 1, lambda a: 1 - min(abs(a - 1.414), 1), [v[1] for v in vals], None),
        ("wFit(w), w = in / out mean ratio", 1, 2.2, -0.05, 1, lambda w: min(max((w - 1) / 0.5, 0), 1), [v[2] for v in vals], None),
        ("edgeFit, share of sides on edges", 0, 1, -0.05, 1, lambda e: e, [v[4] for v in vals], None),
    ]
    PW, PH = 190, 160
    T = 8.0
    for k, (title, xa, xb, ya, yb, f, xs, gate) in enumerate(panels):
        X0 = 30 + k * 212
        Y0 = 100
        svg.add(f'<rect x="{X0}" y="{Y0}" width="{PW}" height="{PH}" fill="{PANEL}" stroke="{BORDER}" rx="5"/>')
        svg.text(X0, Y0 - 12, title, size=11, fill=TEXT)
        X = lambda x: X0 + (x - xa) / (xb - xa) * PW
        Y = lambda y: Y0 + PH - (y - ya) / (yb - ya) * PH
        if gate:
            svg.add(f'<rect x="{X0}" y="{Y0}" width="{X(gate) - X0:.1f}" height="{PH}" fill="{RED}" fill-opacity="0.18"/>')
        svg.add(f'<line x1="{X0}" x2="{X0 + PW}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="{BORDER}"/>')
        xsamp = np.linspace(xa, xb, 200)
        dcls = svg.draw(T, 0.2 + 0.4 * k, 1.4 + 0.4 * k)
        svg.add(f'<polyline class="{dcls}" pathLength="1" points="{" ".join(f"{X(x):.1f},{Y(f(x)):.1f}" for x in xsamp)}" fill="none" stroke="{CYAN}" stroke-width="2"/>')
        for j, x in enumerate(xs):
            xc = min(max(x, xa), xb)
            best = vals[j][3]
            wd = svg.window(T, 2.6 + 0.12 * j, T - 0.4, fade=0.2)
            svg.add(f'<circle class="{wd}" cx="{X(xc):.1f}" cy="{Y(f(xc)):.1f}" r="{5 if best else 3.5}" fill="{ORANGE if best else TEXT}" stroke="{BG}"/>')
        for xv in (xa, xb):
            svg.text(X(xv), Y0 + PH + 14, fmt(xv, 3), size=10, fill=MUTED, anchor="middle", mono=True)
    svg.text(30, 300, "areaFit peaks at r = 0.458 and is negative above r = 0.916;  ARfit peaks at √2 ≈ 1.414 (ISO 216 paper);", size=11, fill=MUTED)
    svg.text(30, 316, "wFit saturates at w = 1.5;  edgeFit is used as it is: the fraction of side pixels that lie on the dilated edge map.", size=11, fill=MUTED)
    svg.save(out)


def line_pixels(a, b):
    """Pixels visited by cv::LineIterator (8-connected) between two rounded points."""
    x1, y1 = (int(np.rint(v)) for v in a)
    x2, y2 = (int(np.rint(v)) for v in b)
    dx, dy = abs(x2 - x1), abs(y2 - y1)
    sx, sy = (1 if x2 >= x1 else -1), (1 if y2 >= y1 else -1)
    steep = dy > dx
    if steep:
        dx, dy = dy, dx
    err = dx - 2 * dy
    out, x, y = [], x1, y1
    for _ in range(dx + 1):
        out.append((x, y))
        step = err < 0
        err += -2 * dy + (2 * dx if step else 0)
        if steep:
            y += sy
            x += sx if step else 0
        else:
            x += sx
            y += sy if step else 0
    return out


def fig_support(d, stage_dir, out):
    """edgeSupport() walked pixel by pixel for two candidates of the same contour."""
    edge = cv2.imread(str(stage_dir / "08_edgemap.png"), 0)
    win = next(c for c in d["candidates"] if c["source"] == d["chosen"])
    rect = next(c for c in d["candidates"] if c["source"] == d["chosen"].replace("approxPolyDP", "minAreaRect"))
    assert win is not rect
    svg = Svg(880, 560, "edgeFit: how much of the outline lies on edges?",
              "white: closed edge map of img_1, dilated by 1 px; green: side pixels on an edge, red: side pixels off every edge")
    T = 14.0
    sc = 0.66
    small = cv2.resize(edge, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA) > 127
    for k, (cand, col) in enumerate(((rect, TEXT), (win, ORANGE))):
        ox, oy = 40 + k * 430, 100
        svg.text(ox, 88, cand["source"] + (" (selected)" if cand is win else " (same contour)"), size=13, mono=True, fill=col)
        svg.add(f'<rect x="{ox}" y="{oy}" width="{d["W"] * sc:.1f}" height="{d["H"] * sc:.1f}" fill="{PANEL}" stroke="{BORDER}"/>')
        svg.add(f'<path d="{runs_path(small, 3 * sc, ox, oy)}" fill="{TEXT}" fill-opacity="0.28"/>')
        q = cand["quad"]
        sides = [line_pixels(q[i], q[(i + 1) % 4]) for i in range(4)]
        total = sum(len(px) for px in sides)
        flags = [[0 <= x < d["W"] and 0 <= y < d["H"] and edge[y, x] > 0 for x, y in px] for px in sides]
        on = sum(sum(fl) for fl in flags)
        assert abs(on / total - cand["edgeFit"]) < 1e-4, (on / total, cand["edgeFit"])
        done = 0
        for i, (px, fl) in enumerate(zip(sides, flags)):
            start = 0
            while start < len(px):
                end = start
                while end + 1 < len(px) and fl[end + 1] == fl[start]:
                    end += 1
                t0 = 0.5 + 8.0 * (done + start) / total
                t1 = max(0.5 + 8.0 * (done + end + 1) / total, t0 + 0.05)
                (x1, y1), (x2, y2) = px[start], px[end]
                cls = svg.draw(T, t0, t1)
                svg.add(f'<line class="{cls}" pathLength="1" x1="{ox + (x1 + 0.5) * sc:.1f}" y1="{oy + (y1 + 0.5) * sc:.1f}" '
                        f'x2="{ox + (x2 + 0.5) * sc + 0.1:.1f}" y2="{oy + (y2 + 0.5) * sc:.1f}" stroke="{GREEN if fl[start] else RED}" stroke-width="3.5"/>')
                start = end + 1
            done += len(px)
            mid = np.mean([q[i], q[(i + 1) % 4]], axis=0)
            c = np.mean(q, axis=0)
            pos = mid + (c - mid) * 0.24
            w = svg.window(T, 0.5 + 8.0 * done / total, T - 0.3)
            svg.add(f'<text class="{w}" x="{ox + pos[0] * sc:.1f}" y="{oy + pos[1] * sc:.1f}" font-family="{MONO}" font-size="12" '
                    f'font-weight="700" fill="{TEXT}" stroke="{BG}" stroke-width="4" paint-order="stroke" text-anchor="middle">{sum(fl)}/{len(px)}</text>')
        w = svg.window(T, 8.7, T - 0.3)
        svg.add(f'<text class="{w}" x="{ox}" y="{oy + d["H"] * sc + 28:.1f}" font-family="{MONO}" font-size="15" font-weight="700" fill="{col}">'
                f'edgeFit = {on} / {total} = {on / total:.3f}</text>')
    svg.text(40, 548, "The rectangle cannot follow the perspective of the sheet, so parts of its sides cross flat regions.", size=12, fill=MUTED)
    svg.save(out)
    return on / total, rect["edgeFit"]


def fig_iou(d, out):
    # The selected quadrilateral nearly covers the ground truth, so the picture
    # uses the enclosing rectangle of the same contour, a rejected candidate.
    rect = next(c for c in d["candidates"] if c["source"] == d["chosen"].replace("approxPolyDP", "minAreaRect"))
    det = [tuple(np.rint(p)) for p in rect["quad"]]
    gt = [tuple(np.rint(p)) for p in d["gt"]]
    inter = clip_convex(det, gt)
    ai, a1, a2 = poly_area(inter), poly_area(det), poly_area(gt)
    iou = ai / (a1 + a2 - ai)
    sel = [tuple(np.rint(p)) for p in d["final"]]
    sel_inter = poly_area(clip_convex(sel, gt))
    sel_iou = sel_inter / (poly_area(sel) + a2 - sel_inter)
    assert abs(sel_iou - d["iou"]) < 1e-3, (sel_iou, d["iou"])
    svg = Svg(860, 470, "Intersection over Union, measured on img_1",
              f"A is the losing candidate {rect['source']}; corners are rounded to integers, then cv::intersectConvexConvex gives the overlap")
    sc = 0.66
    ox, oy = 60, 74
    P = lambda q: " ".join(f"{ox + x * sc:.1f},{oy + y * sc:.1f}" for x, y in q)
    T = 10.0
    dg = svg.draw(T, 0.3, 1.6)
    dd = svg.draw(T, 1.6, 2.9)
    wi = svg.window(T, 3.2, T - 0.3)
    wu = svg.window(T, 4.6, T - 0.3)
    svg.add(f'<polygon class="{wu}" points="{P(det)}" fill="{PURPLE}" fill-opacity="0.25"/>')
    svg.add(f'<polygon class="{wu}" points="{P(gt)}" fill="{PURPLE}" fill-opacity="0.25"/>')
    svg.add(f'<polygon class="{wi}" points="{P(inter)}" fill="{ORANGE}" fill-opacity="0.45"/>')
    svg.add(f'<polygon class="{dg}" pathLength="1" points="{P(gt)}" fill="none" stroke="{GREEN}" stroke-width="2.5"/>')
    svg.add(f'<polygon class="{dd}" pathLength="1" points="{P(det)}" fill="none" stroke="{RED}" stroke-width="2.5"/>')
    tx = 420
    svg.text(tx, 120, "ground truth  B", size=14, fill=GREEN, weight=700)
    svg.text(tx + 170, 120, f"|B| = {a2:,.0f} px²", size=13, mono=True)
    svg.text(tx, 146, "rectangle  A", size=14, fill=RED, weight=700)
    svg.text(tx + 170, 146, f"|A| = {a1:,.0f} px²", size=13, mono=True)
    wt = svg.window(T, 3.2, T - 0.3)
    svg.add(f'<g class="{wt}"><text x="{tx}" y="172" font-family="{SANS}" font-size="14" font-weight="700" fill="{ORANGE}">A ∩ B</text>'
            f'<text x="{tx + 170}" y="172" font-family="{MONO}" font-size="13" fill="{TEXT}">{ai:,.0f} px²</text></g>')
    svg.add(f'<g class="{wu}"><text x="{tx}" y="198" font-family="{SANS}" font-size="14" font-weight="700" fill="{PURPLE}">A ∪ B</text>'
            f'<text x="{tx + 170}" y="198" font-family="{MONO}" font-size="13" fill="{TEXT}">|A| + |B| − |A∩B| = {a1 + a2 - ai:,.0f} px²</text></g>')
    we = svg.window(T, 6.0, T - 0.3)
    svg.add(f'<g class="{we}"><text x="{tx}" y="250" font-family="{MONO}" font-size="20" fill="{TEXT}">IoU = {ai:,.0f} / {a1 + a2 - ai:,.0f}</text>'
            f'<text x="{tx}" y="282" font-family="{MONO}" font-size="28" font-weight="700" fill="{ORANGE}">    = {iou:.3f}</text></g>')
    svg.text(tx, 340, "1.0 means perfect overlap, 0 means disjoint.", size=13, fill=MUTED)
    svg.text(tx, 360, "IoU is symmetric and scale invariant, but it does", size=13, fill=MUTED)
    svg.text(tx, 380, "not say which corner is wrong: here the loss is the", size=13, fill=MUTED)
    svg.text(tx, 400, "overshoot of the rectangle around the sheet.", size=13, fill=MUTED)
    svg.text(tx, 432, f"the selected quadrilateral reaches IoU = {sel_iou:.3f}", size=13, fill=ORANGE)
    svg.save(out)
    return iou, sel_iou


def fig_architecture(out):
    svg = Svg(880, 470, "Module map and call flow", "arrows follow one call of exec() in src/main.cpp; moving dots show the order of the calls")
    boxes = {
        "main": (30, 200, 170, 64, "main.cpp", "main(), exec()"),
        "det": (270, 200, 190, 64, "document_detector", "detect()"),
        "pre": (540, 84, 236, 64, "image_preprocessing", "preprocessImage()"),
        "con": (540, 184, 236, 74, "contour_analysis", "evalQuad(), edgeSupport(),"),
        "geo": (540, 300, 236, 64, "geometry_utils", "orderCCW(), crossSelf(), clipPt()"),
        "io": (270, 76, 190, 64, "file_io", "saveTxt(), readGt*()"),
        "eva": (270, 330, 190, 56, "evaluation", "IoU()"),
        "vis": (30, 360, 170, 56, "visualization", "drawBoxes()"),
    }
    for k, (x, y, w, h, name, fn) in boxes.items():
        svg.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{PANEL}" stroke="{CYAN if k in ("main", "det") else BORDER}"/>')
        svg.text(x + 12, y + 24, name, size=13, weight=700)
        svg.text(x + 12, y + 44, fn, size=11, mono=True, fill=MUTED)
        if k == "con":
            svg.text(x + 12, y + 60, "borderFrac(), whiteness()", size=11, mono=True, fill=MUTED)
    calls = [
        ("main", "det", "1"),
        ("det", "pre", "2"),
        ("det", "con", "3"),
        ("det", "geo", "4"),
        ("main", "io", "5  saveTxt / readGt"),
        ("main", "eva", "6  IoU"),
        ("main", "vis", "7  drawBoxes"),
    ]

    def anchor(a, b):
        ax, ay, aw, ah = boxes[a][:4]
        bx, by, bw, bh = boxes[b][:4]
        acx, acy, bcx, bcy = ax + aw / 2, ay + ah / 2, bx + bw / 2, by + bh / 2
        if abs(bcx - acx) > abs(bcy - acy) * 1.2:
            return (ax + aw if bcx > acx else ax, acy), (bx if bcx > acx else bx + bw, bcy)
        return (acx, ay + ah if bcy > acy else ay), (bcx, by if bcy > acy else by + bh)

    T = 8.0
    svg.add(f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker></defs>')
    for i, (a, b, lab) in enumerate(calls):
        (x1, y1), (x2, y2) = anchor(a, b)
        mx_ = (x1 + x2) / 2
        path = f"M{x1:.1f},{y1:.1f} C{mx_:.1f},{y1:.1f} {mx_:.1f},{y2:.1f} {x2:.1f},{y2:.1f}"
        svg.add(f'<path id="c{i}" d="{path}" fill="none" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#ah)"/>')
        t0 = i * 1.0
        svg.add(f'<circle r="5" fill="{ORANGE}" opacity="0">'
                f'<animateMotion dur="{T}s" repeatCount="indefinite" keyPoints="0;0;1;1" keyTimes="0;{t0 / T:.3f};{(t0 + 0.9) / T:.3f};1" calcMode="linear"><mpath href="#c{i}"/></animateMotion>'
                f'<animate attributeName="opacity" dur="{T}s" repeatCount="indefinite" values="0;0;1;1;0;0" keyTimes="0;{t0 / T:.3f};{(t0 + 0.05) / T:.3f};{(t0 + 0.85) / T:.3f};{(t0 + 0.95) / T:.3f};1"/></circle>')
        svg.text((x1 + x2) / 2 + 6, (y1 + y2) / 2 - 6, lab, size=11, mono=True, fill=TEXT)
    outs = [("<stem>_predc.txt", "cwd"), ("<json dir>/<stem>.json", "FileStorage JSON"), ("output/<stem>_boxes.png", "red: det, green: GT")]
    oy = 410
    svg.text(270, oy + 8, "writes:", size=12, fill=MUTED)
    x = 330
    for name, note in outs:
        svg.text(x, oy + 8, name, size=12, mono=True, fill=ORANGE)
        x += len(name) * 7.3 + 24
    svg.text(270, oy + 32, "headers in include/, sources in src/; one executable: DocumentScanner", size=12, fill=MUTED)
    svg.save(out)


def fig_frames(d, out):
    full_w, full_h = int(d["W"] / d["scale"] + 0.5), int(d["H"] / d["scale"] + 0.5)
    svg = Svg(860, 360, "Coordinate frames used by the program",
              "detection runs on the down-scaled image; ground truth is mapped into that frame before IoU")
    T = 8.0
    # full res box
    s_full = 200 / full_h
    X1, Y1 = 40, 90
    svg.add(f'<rect x="{X1}" y="{Y1}" width="{full_w * s_full:.1f}" height="200" fill="{PANEL}" stroke="{BORDER}"/>')
    svg.text(X1, Y1 - 10, f"original photo {full_w} x {full_h}", size=12)
    svg.text(X1, Y1 + 220, "coordinates.txt (dataset mode)", size=11, fill=MUTED)
    X2 = 330
    s_m = 200 / d["H"]
    svg.add(f'<rect x="{X2}" y="{Y1}" width="{d["W"] * s_m:.1f}" height="{d["H"] * s_m:.1f}" fill="{PANEL}" stroke="{CYAN}"/>')
    svg.text(X2, Y1 - 10, f"working frame {d['W']} x {d['H']}", size=12, fill=CYAN)
    svg.text(X2, Y1 + 220, "detection, IoU, JSON, _predc.txt, _boxes.png", size=11, fill=MUTED)
    X3 = 640
    svg.add(f'<rect x="{X3}" y="{Y1}" width="150" height="200" fill="{PANEL}" stroke="{BORDER}"/>')
    svg.text(X3, Y1 - 10, "450 x 600 reference frame", size=12)
    svg.text(X3, Y1 + 220, "single-image gt.txt", size=11, fill=MUTED)
    w1 = svg.window(T, 0.5, T - 0.3)
    w2 = svg.window(T, 2.5, T - 0.3)
    svg.add(f'<g class="{w1}"><path d="M{X1 + full_w * s_full + 10:.1f},180 L{X2 - 10},180" stroke="{ORANGE}" stroke-width="2" marker-end="url(#a2)"/>'
            f'<text x="{(X1 + full_w * s_full + X2) / 2:.1f}" y="170" font-family="{MONO}" font-size="12" fill="{ORANGE}" text-anchor="middle">× s = {d["scale"]:.3f}</text></g>')
    svg.add(f'<g class="{w2}"><path d="M{X3 - 10},180 L{X2 + d["W"] * s_m + 10:.1f},180" stroke="{PURPLE}" stroke-width="2" marker-end="url(#a3)"/>'
            f'<text x="{(X3 + X2 + d["W"] * s_m) / 2:.1f}" y="170" font-family="{MONO}" font-size="11" fill="{PURPLE}" text-anchor="middle">x·(W−1)/449</text>'
            f'<text x="{(X3 + X2 + d["W"] * s_m) / 2:.1f}" y="200" font-family="{MONO}" font-size="11" fill="{PURPLE}" text-anchor="middle">y·(H−1)/599</text></g>')
    svg.add(f'<defs><marker id="a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{ORANGE}"/></marker>'
            f'<marker id="a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{PURPLE}"/></marker></defs>')
    svg.text(40, 342, "s = 600 / max(cols, rows).  Predictions are written in the working frame and are not scaled back.", size=12, fill=MUTED)
    svg.save(out)


def main():
    stages_root, run_dir, out_dir = map(Path, sys.argv[1:4])
    out_dir.mkdir(parents=True, exist_ok=True)
    s1 = stages_root / "img_1"
    d1 = json.loads((s1 / "stages.json").read_text())
    render_hero(s1, out_dir / "hero.webp")
    render_pipeline(s1, out_dir / "pipeline.webp")
    render_results(run_dir, stages_root, out_dir / "results.jpg")
    fig_architecture(out_dir / "fig_architecture.svg")
    fig_frames(d1, out_dir / "fig_frames.svg")
    fig_clahe(s1, out_dir / "fig_clahe.svg")
    mx = fig_sobel(s1, d1, out_dir / "fig_sobel.svg")
    t_star, frac = fig_otsu(s1, d1, out_dir / "fig_otsu.svg")
    fig_closing(s1, out_dir / "fig_closing.svg")
    eps, peri = fig_dp(d1, out_dir / "fig_dp.svg")
    fig_minarearect(d1, out_dir / "fig_minarearect.svg")
    fig_order(d1, out_dir / "fig_order.svg")
    fig_scoring(d1, out_dir / "fig_scoring.svg")
    d3 = json.loads((stages_root / "img_3" / "stages.json").read_text())
    fig_scoring(d3, out_dir / "fig_scoring_img3.svg", "img_3")
    fig_fitness(d1, s1, out_dir / "fig_fitness.svg")
    e_sel, e_rect = fig_support(d1, s1, out_dir / "fig_support.svg")
    iou_rect, iou = fig_iou(d1, out_dir / "fig_iou.svg")
    mag8 = cv2.imread(str(s1 / "03_gradient.png"), 0)
    rect = next(c for c in d1["candidates"] if c["source"] == d1["chosen"].replace("approxPolyDP", "minAreaRect"))
    labs = {"note": "Real data of scene img_1, written by render_figures.py", "W": d1["W"], "H": d1["H"],
            "gradientHistogram": np.bincount(mag8.ravel(), minlength=256).tolist(), "otsu": int(d1["otsuThreshold"]),
            "contour": d1["largestContourPoints"], "approx": d1["largestContourApprox"],
            "final": d1["final"], "gt": d1["gt"], "rect": rect["quad"]}
    (out_dir.parent / "playground" / "labs-data.json").write_text(json.dumps(labs))
    # closed edge map used by the edge support lab, 1 bit per pixel
    closed = Image.open(s1 / "05_closed.png").convert("L").point(lambda v: 255 if v else 0).convert("1")
    closed.save(out_dir.parent / "playground" / "scenes" / "img_1_edges.png", optimize=True)
    summary = {"maxGrad": mx, "otsu": t_star, "edgeFraction": frac, "dpEpsilon": eps, "perimeter": peri,
               "edgeFitSelected": e_sel, "edgeFitRectangle": e_rect, "iouRectangle": iou_rect, "iou": iou}
    (out_dir / "figures_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
