// docs/playground/pipeline.js
//
// Line-by-line port of src/document_detector.cpp (and the helpers it calls)
// to OpenCV.js, so that the playground runs the same algorithm as the C++
// program. Every OpenCV call uses the same function and the same parameters
// as the C++ code; the few helpers that OpenCV.js does not expose
// (cv::LineIterator, cv::clipLine, cv::intersectConvexConvex,
// RotatedRect::points) are re-implemented below.
//
// Differences from the C++ build, all of them visible in the UI:
//   * the optional FastLineDetector candidate (ximgproc) is not available in
//     OpenCV.js, so that candidate source is skipped;
//   * "what-if" switches can change the behaviour on purpose; they are off by
//     default and are never part of the repository's algorithm.

(function (root) {
  'use strict';

  const DEFAULTS = {
    maxSide: 600,        // main.cpp: sc = 600 / max(cols, rows)
    claheClip: 3.875,    // image_preprocessing.cpp
    claheTiles: 9,
    closeIter: 4,
    epsFactor: 0.005,    // document_detector.cpp: approxPolyDP epsilon
    minArea: 0.029,      // contour_analysis.cpp: evalQuad gates
    maxBorder: 0.476,
    areaTarget: 0.458,
    arTarget: 1.414,
    wNorm: 0.5,
    wArea: 0.329,
    wWhite: 0.266,
    wGrad: 0.208,
    wAR: 0.197,
    minScore: 0.3,       // document_detector.cpp: accept threshold
    refineBorder: 0.2,
    refinePx: 2,
  };

  const WHAT_IF = {
    edgeMeanFloat: false,   // read the Sobel value as float instead of its first byte
    refineOutward: false,   // move both endpoints of each edge outward
  };

  // ---------------------------------------------------------------- helpers

  const f32 = Math.fround;

  // cvRound: round half to even (default FPU rounding mode)
  function cvRound(v) {
    const r = Math.round(v);
    return (Math.abs(v % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r;
  }

  function clamp(v, lo, hi) { return Math.min(Math.max(v, lo), hi); }
  function norm(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }

  // geometry_utils.cpp: orderCCW
  function orderCCW(q) {
    if (q.length !== 4) return q;
    let cx = 0, cy = 0;
    for (const p of q) { cx = f32(cx + p.x); cy = f32(cy + p.y); }
    cx = f32(cx * 0.25); cy = f32(cy * 0.25);
    const s = q.slice().sort((a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx));
    let tl = 0;
    for (let i = 1; i < 4; i++) {
      if (s[i].y < s[tl].y || (s[i].y === s[tl].y && s[i].x < s[tl].x)) tl = i;
    }
    return s.slice(tl).concat(s.slice(0, tl));
  }

  // geometry_utils.cpp: crossSelf (tests the opposite edges q0q1 and q2q3)
  function crossSelf(q) {
    const z = (a, b, c) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    return z(q[0], q[1], q[2]) * z(q[0], q[1], q[3]) < 0 &&
           z(q[2], q[3], q[0]) * z(q[2], q[3], q[1]) < 0;
  }

  function clipPt(p, W, H) {
    return { x: clamp(p.x, 0, W - 1), y: clamp(p.y, 0, H - 1) };
  }

  // cv::contourArea for a closed polygon (shoelace in double precision)
  function polyArea(q) {
    let a = 0;
    for (let i = 0; i < q.length; i++) {
      const p = q[i], n = q[(i + 1) % q.length];
      a += p.x * n.y - p.y * n.x;
    }
    return Math.abs(a) * 0.5;
  }

  // RotatedRect::points, single precision as in OpenCV
  function rotatedRectPoints(rr) {
    const ang = rr.angle * Math.PI / 180;
    const b = f32(f32(Math.cos(ang)) * 0.5);
    const a = f32(f32(Math.sin(ang)) * 0.5);
    const c = rr.center, w = rr.size.width, h = rr.size.height;
    const p0 = { x: f32(c.x - a * h - b * w), y: f32(c.y + b * h - a * w) };
    const p1 = { x: f32(c.x + a * h - b * w), y: f32(c.y - b * h - a * w) };
    const p2 = { x: f32(2 * c.x - p0.x), y: f32(2 * c.y - p0.y) };
    const p3 = { x: f32(2 * c.x - p1.x), y: f32(2 * c.y - p1.y) };
    return [p0, p1, p2, p3];
  }

  // cv::clipLine(Size, Point&, Point&)
  function clipLine(W, H, p1, p2) {
    let x1 = p1.x, y1 = p1.y, x2 = p2.x, y2 = p2.y;
    const right = W - 1, bottom = H - 1;
    let c1 = (x1 < 0) + (x1 > right) * 2 + (y1 < 0) * 4 + (y1 > bottom) * 8;
    let c2 = (x2 < 0) + (x2 > right) * 2 + (y2 < 0) * 4 + (y2 > bottom) * 8;
    if ((c1 & c2) === 0 && (c1 | c2) !== 0) {
      let a;
      if (c1 & 12) {
        a = c1 < 8 ? 0 : bottom;
        x1 += Math.trunc((a - y1) * (x2 - x1) / (y2 - y1));
        y1 = a;
        c1 = (x1 < 0) + (x1 > right) * 2;
      }
      if (c2 & 12) {
        a = c2 < 8 ? 0 : bottom;
        x2 += Math.trunc((a - y2) * (x2 - x1) / (y2 - y1));
        y2 = a;
        c2 = (x2 < 0) + (x2 > right) * 2;
      }
      if ((c1 & c2) === 0 && (c1 | c2) !== 0) {
        if (c1) {
          a = c1 === 1 ? 0 : right;
          y1 += Math.trunc((a - x1) * (y2 - y1) / (x2 - x1));
          x1 = a;
          c1 = 0;
        }
        if (c2) {
          a = c2 === 1 ? 0 : right;
          y2 += Math.trunc((a - x2) * (y2 - y1) / (x2 - x1));
          x2 = a;
          c2 = 0;
        }
      }
    }
    return { ok: (c1 | c2) === 0, p1: { x: x1, y: y1 }, p2: { x: x2, y: y2 } };
  }

  // cv::LineIterator(img, pt1, pt2, 8): the pixels visited, in order
  function linePixels(W, H, a, b) {
    let p1 = { x: cvRound(a.x), y: cvRound(a.y) };
    let p2 = { x: cvRound(b.x), y: cvRound(b.y) };
    const outside = (p) => p.x < 0 || p.x >= W || p.y < 0 || p.y >= H;
    if (outside(p1) || outside(p2)) {
      const c = clipLine(W, H, p1, p2);
      if (!c.ok) return [];
      p1 = c.p1; p2 = c.p2;
    }
    let dx = p2.x - p1.x, dy = p2.y - p1.y;
    let sx = 1, sy = 1;
    if (dx < 0) { dx = -dx; sx = -1; }
    if (dy < 0) { dy = -dy; sy = -1; }
    const vert = dy > dx;
    if (vert) { const t = dx; dx = dy; dy = t; }
    let err = dx - (dy + dy);
    const plusDelta = dx + dx, minusDelta = -(dy + dy);
    const out = [];
    let x = p1.x, y = p1.y;
    for (let i = 0; i <= dx; i++) {
      out.push(x, y);
      const step = err < 0;
      err += minusDelta + (step ? plusDelta : 0);
      if (vert) { y += sy; if (step) x += sx; } else { x += sx; if (step) y += sy; }
    }
    return out;
  }

  // Sutherland-Hodgman clipping; equals cv::intersectConvexConvex for convex input
  function intersectConvex(A, B) {
    const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let sign = 0;
    for (let i = 0; i < B.length && sign === 0; i++) sign = Math.sign(cross(B[i], B[(i + 1) % B.length], B[(i + 2) % B.length]));
    let out = A.slice();
    for (let i = 0; i < B.length && out.length; i++) {
      const a = B[i], b = B[(i + 1) % B.length];
      const inp = out; out = [];
      const inside = (p) => sign * cross(a, b, p) >= 0;
      const hit = (p, q) => {
        const den = (p.x - q.x) * (a.y - b.y) - (p.y - q.y) * (a.x - b.x);
        const t = ((p.x - a.x) * (a.y - b.y) - (p.y - a.y) * (a.x - b.x)) / den;
        return { x: p.x + t * (q.x - p.x), y: p.y + t * (q.y - p.y) };
      };
      for (let j = 0; j < inp.length; j++) {
        const cur = inp[j], prev = inp[(j + inp.length - 1) % inp.length];
        if (inside(cur)) {
          if (!inside(prev)) out.push(hit(prev, cur));
          out.push(cur);
        } else if (inside(prev)) {
          out.push(hit(prev, cur));
        }
      }
    }
    return out;
  }

  // evaluation.cpp: IoU (points are rounded to int first, as in the C++ code)
  function IoU(a, b) {
    if (!a || !b || a.length !== 4 || b.length !== 4) return { iou: -1 };
    const A = a.map(p => ({ x: cvRound(p.x), y: cvRound(p.y) }));
    const B = b.map(p => ({ x: cvRound(p.x), y: cvRound(p.y) }));
    const a1 = polyArea(A), a2 = polyArea(B);
    const inter = intersectConvex(A, B);
    const ai = inter.length >= 3 ? polyArea(inter) : 0;
    const iou = (a1 + a2 - ai) > 1e-5 ? ai / (a1 + a2 - ai) : 0;
    return { iou, inter, areaA: a1, areaB: a2, areaI: ai };
  }

  // ------------------------------------------------------------- the scorer

  function matFromPoints(cv, q, type) {
    const flat = [];
    for (const p of q) flat.push(p.x, p.y);
    return cv.matFromArray(q.length, 1, type, flat);
  }

  function makeScorer(cv, ctx, P, whatIf) {
    const { W, H, eq, gray, medGrad } = ctx;
    const Aimg = W * H;
    // cv::Sobel(eq, sob, CV_32F, 1, 1) is recomputed on every call in C++;
    // the result is identical, so it is computed once here.
    const sob = new cv.Mat();
    cv.Sobel(eq, sob, cv.CV_32F, 1, 1);
    const sobBytes = sob.data;       // what (*it)[0] reads in C++
    const sobFloat = sob.data32F;
    ctx.mats.push(sob);

    function edgeMean(q) {
      let s = 0, n = 0;
      for (let i = 0; i < 4; i++) {
        const px = linePixels(W, H, q[i], q[(i + 1) & 3]);
        for (let k = 0; k < px.length; k += 2) {
          const idx = px[k + 1] * W + px[k];
          s += whatIf.edgeMeanFloat ? Math.abs(sobFloat[idx]) : sobBytes[idx * 4];
          n++;
        }
      }
      return n ? s / n : 0;
    }

    function borderFrac(q) {
      let touch = 0, per = 0;
      for (let i = 0; i < 4; i++) {
        const a = q[i], b = q[(i + 1) & 3];
        const len = norm(a, b);
        per += len;
        if ((a.x < 2 && b.x < 2) || (a.x > W - 3 && b.x > W - 3) ||
            (a.y < 2 && b.y < 2) || (a.y > H - 3 && b.y > H - 3)) touch += len;
      }
      return touch / per;
    }

    function whiteness(q) {
      const poly = matFromPoints(cv, q.map(p => ({ x: cvRound(p.x), y: cvRound(p.y) })), cv.CV_32SC2);
      const mask = cv.Mat.zeros(H, W, cv.CV_8U);
      cv.fillConvexPoly(mask, poly, new cv.Scalar(255));
      const inv = new cv.Mat();
      cv.bitwise_not(mask, inv);
      const mDoc = cv.mean(gray, mask)[0];
      const mBg = cv.mean(gray, inv)[0];
      poly.delete(); mask.delete(); inv.delete();
      let w = mBg > 1 ? mDoc / mBg : 1;
      if (w < 1) w = 1 / w;
      return { wFit: clamp((w - 1) / P.wNorm, 0, 1), ratio: w, mDoc, mBg };
    }

    function evalQuad(source, q) {
      const rec = { source, quad: q, status: 'scored', area: 0, areaFit: 0, wFit: 0, gradFit: 0, arFit: 0, score: 0 };
      if (crossSelf(q)) { rec.status = 'self-intersecting'; return rec; }
      rec.area = polyArea(q);
      if (rec.area < P.minArea * Aimg) { rec.status = `area < ${(100 * P.minArea).toFixed(1)}%`; return rec; }
      rec.borderFrac = borderFrac(q);
      if (rec.borderFrac > P.maxBorder) { rec.status = `border > ${(100 * P.maxBorder).toFixed(1)}%`; return rec; }
      rec.areaFit = 1 - Math.abs(rec.area - P.areaTarget * Aimg) / (P.areaTarget * Aimg);
      const l01 = norm(q[0], q[1]), l12 = norm(q[1], q[2]);
      rec.ar = Math.max(l01, l12) / Math.min(l01, l12);
      rec.arFit = 1 - Math.min(Math.abs(rec.ar - P.arTarget) / 1.0, 1.0);
      rec.edge = edgeMean(q);
      rec.gradFit = medGrad > 1 ? clamp(rec.edge / (rec.edge + medGrad), 0, 1) : 0.5;
      const wh = whiteness(q);
      rec.wFit = wh.wFit;
      rec.whiteRatio = wh.ratio;
      rec.score = P.wArea * rec.areaFit + P.wWhite * rec.wFit + P.wGrad * rec.gradFit + P.wAR * rec.arFit;
      return rec;
    }

    return { evalQuad, borderFrac, edgeMean };
  }

  // ----------------------------------------------------------- the pipeline

  // src: cv.Mat (RGBA, as read from a canvas). Returns plain JS data plus the
  // stage images as cv.Mat objects (call result.dispose() when done).
  function run(cv, src, params, whatIfIn) {
    const P = Object.assign({}, DEFAULTS, params || {});
    const whatIf = Object.assign({}, WHAT_IF, whatIfIn || {});
    const t0 = (typeof performance !== 'undefined' ? performance : Date).now();
    const mats = [];
    const keep = (m) => { mats.push(m); return m; };

    // main.cpp: down-scale so that the longer side is 600 px
    const sc = P.maxSide / Math.max(src.cols, src.rows);
    const img = keep(new cv.Mat());
    cv.resize(src, img, new cv.Size(0, 0), sc, sc, cv.INTER_AREA);
    const W = img.cols, H = img.rows;

    // image_preprocessing.cpp: preprocessImage
    const gray = keep(new cv.Mat());
    cv.cvtColor(img, gray, cv.COLOR_RGBA2GRAY);
    const eq = keep(new cv.Mat());
    const clahe = new cv.CLAHE(P.claheClip, new cv.Size(P.claheTiles, P.claheTiles));
    clahe.apply(gray, eq);
    clahe.delete();
    const sx = new cv.Mat(), sy = new cv.Mat(), magF = new cv.Mat();
    cv.Sobel(eq, sx, cv.CV_32F, 1, 0);
    cv.Sobel(eq, sy, cv.CV_32F, 0, 1);
    cv.magnitude(sx, sy, magF);
    const mx = cv.minMaxLoc(magF).maxVal;
    const grad8 = keep(new cv.Mat());
    magF.convertTo(grad8, cv.CV_8U, 255.0 / (mx + 1e-3), 0);
    sx.delete(); sy.delete(); magF.delete();
    const otsu = keep(new cv.Mat());
    const otsuT = cv.threshold(grad8, otsu, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU);
    const closed = keep(new cv.Mat());
    const kernel = new cv.Mat();
    cv.morphologyEx(otsu, closed, cv.MORPH_CLOSE, kernel, new cv.Point(-1, -1), P.closeIter,
                    cv.BORDER_CONSTANT, cv.morphologyDefaultBorderValue());
    kernel.delete();
    // "median gradient": element n/2 of the non-zero pixels in raster order (no sort in C++)
    const cd = closed.data;
    let nz = 0;
    for (let i = 0; i < cd.length; i++) if (cd[i]) nz++;
    let medGrad = 0;
    if (nz) {
      let k = -1, target = Math.floor(nz / 2);
      for (let i = 0; i < cd.length; i++) if (cd[i] && ++k === target) { medGrad = cd[i]; break; }
    }

    // document_detector.cpp: detect
    const contoursVec = new cv.MatVector(), hier = new cv.Mat();
    cv.findContours(closed, contoursVec, hier, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
    hier.delete();
    const contours = [];
    for (let i = 0; i < contoursVec.size(); i++) {
      const c = contoursVec.get(i);
      const pts = [];
      for (let k = 0; k < c.data32S.length; k += 2) pts.push({ x: c.data32S[k], y: c.data32S[k + 1] });
      contours.push(pts);
      c.delete();
    }

    const ctx = { W, H, eq, gray, medGrad, mats };
    const scorer = makeScorer(cv, ctx, P, whatIf);
    const cands = [];

    // 1. polygon approximation with 4 vertices
    const approxInfo = [];
    contours.forEach((pts, i) => {
      const cm = matFromPoints(cv, pts, cv.CV_32SC2);
      const ap = new cv.Mat();
      cv.approxPolyDP(cm, ap, P.epsFactor * cv.arcLength(cm, true), true);
      const n = ap.rows;
      const convex = n === 4 && cv.isContourConvex(ap);
      approxInfo.push(n);
      if (convex) {
        const q = [];
        for (let k = 0; k < 8; k += 2) q.push({ x: ap.data32S[k], y: ap.data32S[k + 1] });
        cands.push(scorer.evalQuad(`approxPolyDP #${i}`, orderCCW(q)));
      }
      cm.delete(); ap.delete();
    });

    // 2. minimum-area rectangle of every contour
    contours.forEach((pts, i) => {
      const cm = matFromPoints(cv, pts, cv.CV_32SC2);
      const rr = cv.minAreaRect(cm);
      cm.delete();
      cands.push(scorer.evalQuad(`minAreaRect #${i}`, orderCCW(rotatedRectPoints(rr))));
    });

    // 3. FastLineDetector: not available in OpenCV.js

    // choose the best score (first maximum, as std::max_element)
    let top = null;
    for (const c of cands) if (c.status === 'scored' && (!top || c.score > top.score)) top = c;
    let best = null, chosen = null, fallback = false;
    if (top && top.score >= P.minScore) { best = top.quad.slice(); chosen = top.source; }
    if (!best) {
      if (!contours.length) {
        return finish({ error: 'no contours: the C++ code would dereference an empty vector here' });
      }
      let bi = 0, ba = -1;
      contours.forEach((pts, i) => {
        const a = polyArea(pts);
        if (a > ba) { ba = a; bi = i; }
      });
      const cm = matFromPoints(cv, contours[bi], cv.CV_32SC2);
      best = orderCCW(rotatedRectPoints(cv.minAreaRect(cm)));
      cm.delete();
      chosen = `fallback: minAreaRect #${bi}`;
      fallback = true;
    }

    // refine +-2 px if border safe (literal port, including the in-place update)
    const beforeRefine = best.map(p => ({ x: p.x, y: p.y }));
    const bf = scorer.borderFrac(best);
    const refined = bf < P.refineBorder;
    if (refined) {
      for (let i = 0; i < 4; i++) {
        const j = (i + 1) & 3;
        const dx = f32(best[j].x - best[i].x), dy = f32(best[j].y - best[i].y);
        const L = Math.hypot(dx, dy);
        if (L > 0) {
          const nx = f32(dy / L), ny = f32(-dx / L);
          const s = P.refinePx;
          if (whatIf.refineOutward) {
            best[i] = { x: f32(best[i].x + s * nx), y: f32(best[i].y + s * ny) };
          } else {
            best[i] = { x: f32(best[i].x - s * nx), y: f32(best[i].y - s * ny) };
          }
          best[j] = { x: f32(best[j].x + s * nx), y: f32(best[j].y + s * ny) };
        }
      }
    }
    const final = best.map(p => clipPt(p, W, H));

    return finish({ final, beforeRefine, chosen, fallback, refined, borderFracBest: bf });

    function finish(extra) {
      const t1 = (typeof performance !== 'undefined' ? performance : Date).now();
      contoursVec.delete();
      return Object.assign({
        params: P, whatIf, scale: sc, W, H, otsuThreshold: otsuT, medGrad, maxGrad: mx,
        contours, approxVertexCounts: approxInfo, candidates: cands, ms: t1 - t0,
        mats: { input: img, gray, clahe: eq, gradient: grad8, otsu, closed },
        dispose() { for (const m of mats) if (!m.isDeleted()) m.delete(); },
      }, extra);
    }
  }

  const api = { DEFAULTS, WHAT_IF, run, IoU, orderCCW, crossSelf, polyArea, intersectConvex, linePixels, rotatedRectPoints, cvRound };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.DocScan = api;
})(typeof self !== 'undefined' ? self : this);
