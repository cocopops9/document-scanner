// docs/playground/app.js: user interface of the pipeline playground.
// The algorithm itself lives in pipeline.js.

'use strict';

const $ = (id) => document.getElementById(id);
const DS = window.DocScan;

let cv = null;
let scenes = [];
const state = {
  src: null,          // cv.Mat RGBA of the current photo
  scene: 0,           // index into scenes, or -1 for an uploaded photo
  gt: null,           // ground truth in the working frame [{x, y}] x4
  result: null,
  stage: 8,
  hover: null,        // highlighted candidate
  hoverContour: -1,
  params: Object.assign({}, DS.DEFAULTS),
  whatIf: Object.assign({}, DS.WHAT_IF),
  playing: null,
};

// ------------------------------------------------------------------ params

const PARAMS = [
  ['Preprocessing', [
    ['claheClip', 'CLAHE clip limit', 0.5, 10, 0.125, 'createCLAHE(clipLimit, ...)'],
    ['claheTiles', 'CLAHE tiles per side', 2, 16, 1, 'Size(tiles, tiles)'],
    ['closeIter', 'closing iterations', 1, 8, 1, 'morphologyEx(..., MORPH_CLOSE, ..., iterations)'],
  ]],
  ['Candidate generation', [
    ['epsFactor', 'approxPolyDP epsilon / perimeter', 0.001, 0.05, 0.001, 'epsilon = factor * arcLength(contour)'],
  ]],
  ['Gates', [
    ['minArea', 'minimum area / image area', 0, 0.3, 0.001, 'A < minArea * A_img is rejected'],
    ['maxBorder', 'maximum border fraction', 0, 1, 0.001, 'perimeter share lying on the image border'],
  ]],
  ['Score', [
    ['areaTarget', 'area target (fraction of image)', 0.05, 1, 0.001, 'areaFit = 1 - |A - t A_img| / (t A_img)'],
    ['arTarget', 'aspect ratio target', 1, 3, 0.001, 'ARfit = 1 - min(|ar - t|, 1)'],
    ['wNorm', 'whiteness normaliser', 0.1, 2, 0.05, 'wFit = clamp((w - 1) / n, 0, 1)'],
    ['wArea', 'weight of areaFit', 0, 1, 0.001, ''],
    ['wWhite', 'weight of wFit', 0, 1, 0.001, ''],
    ['wEdge', 'weight of edgeFit', 0, 1, 0.001, ''],
    ['wAR', 'weight of ARfit', 0, 1, 0.001, ''],
    ['minScore', 'acceptance threshold', 0, 1, 0.01, 'below it the fallback rectangle is used'],
  ]],
];

function decimals(step) {
  const s = String(step);
  return s.includes('.') ? s.split('.')[1].length : 0;
}

function buildParams() {
  const host = $('params');
  PARAMS.forEach(([group, items], gi) => {
    const det = document.createElement('details');
    det.className = 'group';
    if (gi === 0 || gi === 3) det.open = true;
    det.innerHTML = `<summary>${group}</summary><div class="body"></div>`;
    const body = det.querySelector('.body');
    for (const [key, label, min, max, step, hint] of items) {
      const div = document.createElement('div');
      div.className = 'param';
      const id = 'p-' + key;
      div.innerHTML = `<label for="${id}">${label}</label><output id="${id}-o"></output>` +
        `<input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${DS.DEFAULTS[key]}">` +
        (hint ? `<span class="hint">${hint}</span>` : '');
      body.appendChild(div);
      const input = div.querySelector('input');
      input.addEventListener('input', () => {
        state.params[key] = parseFloat(input.value);
        syncParams();
        scheduleRun();
      });
    }
    host.appendChild(det);
  });
  $('reset').addEventListener('click', () => {
    state.params = Object.assign({}, DS.DEFAULTS);
    state.whatIf = Object.assign({}, DS.WHAT_IF);
    $('wf-edge').checked = false;
    $('wf-refine').checked = false;
    syncParams();
    scheduleRun();
  });
  $('wf-edge').addEventListener('change', (e) => { state.whatIf.originalEdgeTerm = e.target.checked; syncParams(); scheduleRun(); });
  $('wf-refine').addEventListener('change', (e) => { state.whatIf.originalRefinement = e.target.checked; syncParams(); scheduleRun(); });
  syncParams();
}

function isDefault() {
  return Object.keys(DS.DEFAULTS).every((k) => state.params[k] === DS.DEFAULTS[k]) &&
    !state.whatIf.originalEdgeTerm && !state.whatIf.originalRefinement;
}

function syncParams() {
  let changed = 0;
  for (const [, items] of PARAMS) {
    for (const [key, , , , step] of items) {
      const v = state.params[key];
      $('p-' + key).value = v;
      const o = $('p-' + key + '-o');
      const dflt = DS.DEFAULTS[key];
      o.textContent = v.toFixed(decimals(step)) + (v !== dflt ? `  (repo ${dflt})` : '');
      o.classList.toggle('changed', v !== dflt);
      if (v !== dflt) changed++;
    }
  }
  if (state.whatIf.originalEdgeTerm) changed++;
  if (state.whatIf.originalRefinement) changed++;
  const pill = $('changed');
  pill.textContent = changed ? `${changed} changed` : 'repository values';
  pill.className = 'pill' + (changed ? ' warn' : ' ok');
}

let runTimer = null;
function scheduleRun() {
  clearTimeout(runTimer);
  runTimer = setTimeout(runPipeline, 90);
}

// ------------------------------------------------------------------ input

async function loadScenes() {
  const res = await fetch('scenes/scenes.json');
  const data = await res.json();
  scenes = data.scenes;
  const host = $('scenes');
  scenes.forEach((s, i) => {
    const b = document.createElement('button');
    b.className = 'scene';
    b.title = `${s.name}: ${s.description}`;
    b.innerHTML = `<img src="${s.file}" alt="${s.name}">`;
    b.addEventListener('click', () => selectScene(i));
    host.appendChild(b);
  });
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = url;
  });
}

function matFromImage(im) {
  const c = document.createElement('canvas');
  c.width = im.naturalWidth;
  c.height = im.naturalHeight;
  c.getContext('2d').drawImage(im, 0, 0);
  return cv.imread(c);
}

async function selectScene(i) {
  const s = scenes[i];
  const im = await loadImage(s.file);
  if (state.src) state.src.delete();
  state.src = matFromImage(im);
  state.scene = i;
  state.gt = s.gt.map(([x, y]) => ({ x, y }));
  [...$('scenes').children].forEach((b, k) => b.classList.toggle('active', k === i));
  $('scenedesc').textContent = `${s.name}: ${s.description}. Synthetic photo with exact ground truth.`;
  runPipeline();
}

async function selectFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const url = URL.createObjectURL(file);
  const im = await loadImage(url);
  URL.revokeObjectURL(url);
  if (state.src) state.src.delete();
  state.src = matFromImage(im);
  state.scene = -1;
  state.gt = null;
  [...$('scenes').children].forEach((b) => b.classList.remove('active'));
  $('scenedesc').textContent = `${file.name}: ${im.naturalWidth}x${im.naturalHeight}. Drag the green corners onto the sheet on the Result stage.`;
  runPipeline();
}

function bindInput() {
  const drop = $('drop');
  $('file').addEventListener('change', (e) => selectFile(e.target.files[0]));
  drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (e) => {
    e.preventDefault();
    drop.classList.remove('over');
    selectFile(e.dataTransfer.files[0]);
  });
}

// ------------------------------------------------------------------ run

function runPipeline() {
  if (!cv || !state.src) return;
  if (state.result) state.result.dispose();
  state.result = DS.run(cv, state.src, state.params, state.whatIf);
  const r = state.result;
  if (!state.gt && r.W) {
    const mx = r.W * 0.12, my = r.H * 0.12;
    state.gt = [{ x: mx, y: my }, { x: r.W - mx, y: my }, { x: r.W - mx, y: r.H - my }, { x: mx, y: r.H - my }];
  }
  state.hover = null;
  renderThumbs();
  renderStage();
  renderTable();
  renderCards();
}

// ------------------------------------------------------------------ stages

const STAGES = [
  {
    key: 'input', title: 'Resize',
    code: 'double sc = 600.0 / std::max(src.cols, src.rows);\ncv::resize(src, mini, {}, sc, sc, cv::INTER_AREA);',
    text: 'The photo is scaled so that its longer side is 600 px; INTER_AREA averages the source pixels covered by each output pixel. Everything that follows, including the coordinates the program saves, lives in this working frame.',
    hint: '',
  },
  {
    key: 'gray', title: 'Grayscale',
    code: 'cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);',
    text: 'Y = 0.299 R + 0.587 G + 0.114 B. Colour is not used anywhere else in the detector.',
    hint: '',
  },
  {
    key: 'clahe', title: 'CLAHE',
    code: 'cv::createCLAHE(3.875, cv::Size(9, 9))->apply(gray, eq);',
    text: 'Contrast Limited Adaptive Histogram Equalisation. The image is split into a grid of tiles (lines on the image); each tile gets its own equalisation curve, whose slope is limited by clipping the tile histogram at clipLimit x (tile pixels) / 256 counts per bin. Faint paper edges become stronger, and so does the texture of the surface.',
    hint: 'Grid lines show the tiles (the image is padded by reflection when its size is not a multiple of the grid).',
  },
  {
    key: 'gradient', title: 'Gradient magnitude',
    code: 'cv::Sobel(eq, sx, CV_32F, 1, 0);\ncv::Sobel(eq, sy, CV_32F, 0, 1);\ncv::magnitude(sx, sy, mag);\nmag.convertTo(mag, CV_8U, 255.0 / (mx + 1e-3));',
    text: '3x3 Sobel derivatives in x and y, combined into |G| = sqrt(Gx² + Gy²) and rescaled so that the strongest gradient of the image maps to 255.',
    hint: 'Hover over the image: the lens shows the 3x3 neighbourhood in the CLAHE image and the computation for that pixel.',
  },
  {
    key: 'otsu', title: 'Otsu threshold',
    code: 'cv::threshold(mag, mag, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);',
    text: "Otsu's method chooses the threshold t* that maximises the between-class variance of the gradient histogram (below). Pixels with |G| > t* become edge pixels (255).",
    hint: 'Histogram: log scale, blue = class 0, orange = class 1, cyan curve = between-class variance.',
  },
  {
    key: 'closed', title: 'Morphological closing',
    code: 'cv::morphologyEx(mag, mag, cv::MORPH_CLOSE, Mat(), {-1, -1}, 4);',
    text: 'Closing is a dilation followed by an erosion with a 3x3 square, here 4 times each. It bridges small gaps in the outline of the sheet and fuses text strokes into solid blobs.',
    hint: 'Cyan: pixels switched on by the closing (they were 0 after Otsu).',
  },
  {
    key: 'contours', title: 'Contours',
    code: 'cv::findContours(mag, C, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);',
    text: 'Every border of every white region, outer and inner, without hierarchy (RETR_LIST). CHAIN_APPROX_SIMPLE keeps only the end points of horizontal, vertical and diagonal runs.',
    hint: 'Hover near a contour to inspect it.',
  },
  {
    key: 'candidates', title: 'Candidates and score',
    code: 'approxPolyDP(cont, ap, 0.005 * arcLength(cont, true), true);  // 4 vertices, convex\nminAreaRect(cont);                                           // every contour\nevalQuad(q, ...);  // gates, then S = .329 areaFit + .266 wFit + .208 edgeFit + .197 ARfit',
    text: 'Every contour yields up to two quadrilaterals: its Douglas-Peucker approximation (kept only with exactly 4 vertices and convex) and its minimum-area rectangle. Each passes three gates (not self-intersecting, area >= 2.9 % of the image, at most 47.6 % of the perimeter on the image border) and then receives the score S. Its edge term, edgeFit, is the share of side pixels that lie on the edge map of stage 6, dilated by 1 px.',
    hint: 'Colour encodes S (blue low, orange high). Hover a candidate or a table row: green side pixels lie on an edge, red ones do not.',
  },
  {
    key: 'result', title: 'Selection and IoU',
    code: 'if (top.sc >= 0.3) best = top.q;   // else: minAreaRect of the largest contour\nclipPt(p, W, H);  IoU(quad, gt);',
    text: 'The highest S wins if S >= 0.3. Otherwise the minimum-area rectangle of the largest contour is used, and an image without contours gives no document. Every corner is clipped to the image. IoU compares the result with the ground truth.',
    hint: 'Drag the green corners to edit the ground truth; IoU updates live.',
  },
];

function renderThumbs() {
  const host = $('stagebar');
  if (!host.children.length) {
    STAGES.forEach((s, i) => {
      const b = document.createElement('button');
      b.className = 'stagebtn';
      b.innerHTML = `<canvas></canvas><span>${i + 1} ${s.title}</span>`;
      b.addEventListener('click', () => { stopPlay(); state.stage = i; renderStage(); });
      host.appendChild(b);
    });
  }
  [...host.children].forEach((b, i) => {
    const c = b.querySelector('canvas');
    drawStage(c, i, true);
  });
}

function stageMat(i) {
  const m = state.result.mats;
  return [m.input, m.gray, m.clahe, m.gradient, m.otsu, m.closed][i];
}

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function scoreColor(s, alpha = 1) {
  const t = Math.max(0, Math.min(1, s));
  const r = Math.round(88 + 152 * t), g = Math.round(166 - 30 * t), b = Math.round(255 - 193 * t);
  return `rgba(${r},${g},${b},${alpha})`;
}

function polyPath(ctx, q) {
  ctx.beginPath();
  q.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
  ctx.closePath();
}

// Side pixels of q as edgeSupport() counts them: green on the edge map, red off it.
function drawEdgeSupport(ctx, q) {
  const r = state.result;
  const edge = r.mats.edgeMap.data;
  for (let i = 0; i < 4; i++) {
    const px = DS.linePixels(r.W, r.H, q[i], q[(i + 1) & 3]);
    for (let k = 0; k < px.length; k += 2) {
      ctx.fillStyle = edge[px[k + 1] * r.W + px[k]] ? '#3fb950' : '#f85149';
      ctx.fillRect(px[k] - 1, px[k + 1] - 1, 3, 3);
    }
  }
}

// Draws stage i of the current result into canvas c (working-frame pixels).
function drawStage(c, i, thumb) {
  const r = state.result;
  if (!r) return;
  if (i <= 5) {
    cv.imshow(c, stageMat(i));
  } else {
    cv.imshow(c, r.mats.input);
  }
  const ctx = c.getContext('2d');
  const lw = thumb ? 3 : 1.6;
  if (i === 5 && !thumb) {
    // pixels added by the closing
    const o = r.mats.otsu.data, cl = r.mats.closed.data;
    const img = ctx.getImageData(0, 0, r.W, r.H);
    for (let k = 0; k < cl.length; k++) {
      if (cl[k] && !o[k]) { img.data[4 * k] = 57; img.data[4 * k + 1] = 197; img.data[4 * k + 2] = 207; }
    }
    ctx.putImageData(img, 0, 0);
  }
  if (i >= 6) {
    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.fillRect(0, 0, r.W, r.H);
  }
  if (i === 6) {
    r.contours.forEach((pts, k) => {
      ctx.strokeStyle = `hsl(${(k * 67) % 360} 85% 62%)`;
      ctx.lineWidth = k === state.hoverContour ? lw * 2.5 : lw;
      polyPath(ctx, pts);
      ctx.stroke();
    });
  }
  if (i === 7) {
    const scored = r.candidates.filter((k) => k.status === 'scored').sort((a, b) => a.score - b.score);
    for (const k of scored) {
      ctx.strokeStyle = scoreColor(k.score, state.hover && state.hover !== k ? 0.35 : 0.95);
      ctx.lineWidth = state.hover === k ? lw * 2.4 : lw;
      polyPath(ctx, k.quad);
      ctx.stroke();
    }
    if (state.hover && state.hover.status !== 'scored') {
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = 'rgba(255,255,255,0.9)';
      ctx.lineWidth = lw * 1.6;
      polyPath(ctx, state.hover.quad);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (state.hover && state.hover.status === 'scored' && !thumb) drawEdgeSupport(ctx, state.hover.quad);
  }
  if (i === 8) {
    cv.imshow(c, r.mats.input);
    if (state.gt) {
      const iou = DS.IoU(r.final, state.gt);
      if (iou.inter && iou.inter.length >= 3) {
        ctx.fillStyle = 'rgba(240,136,62,0.16)';
        polyPath(ctx, iou.inter);
        ctx.fill();
      }
      ctx.strokeStyle = '#3fb950';
      ctx.lineWidth = lw * 1.3;
      polyPath(ctx, state.gt);
      ctx.stroke();
    }
    if (!thumb && r.beforeRotation) {   // what-if switch only
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = 'rgba(255,255,255,0.8)';
      ctx.lineWidth = 1;
      polyPath(ctx, r.beforeRotation);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.strokeStyle = '#f0883e';
    ctx.lineWidth = lw * 1.5;
    polyPath(ctx, r.final);
    ctx.stroke();
    if (!thumb) {
      r.final.forEach((p, k) => {
        ctx.fillStyle = '#f0883e';
        ctx.font = '600 13px ui-monospace, monospace';
        ctx.fillText(`q${k}`, p.x + 6, p.y - 6);
      });
    }
  }
  if (i === 2 && !thumb) {
    const n = state.params.claheTiles;
    const tw = Math.ceil(r.W / n), th = Math.ceil(r.H / n);
    ctx.strokeStyle = 'rgba(57,197,207,0.55)';
    ctx.lineWidth = 1;
    for (let k = 1; k < n; k++) {
      ctx.beginPath(); ctx.moveTo(k * tw, 0); ctx.lineTo(k * tw, r.H); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, k * th); ctx.lineTo(r.W, k * th); ctx.stroke();
    }
  }
}

function renderStage() {
  const r = state.result;
  if (!r) return;
  const i = state.stage;
  const s = STAGES[i];
  [...$('stagebar').children].forEach((b, k) => b.classList.toggle('active', k === i));
  const view = $('view');
  drawStage(view, i, false);
  const ov = $('overlay');
  ov.width = r.W;
  ov.height = r.H;
  drawOverlay();
  $('sidx').textContent = `STAGE ${i + 1} / ${STAGES.length}`;
  $('stitle').textContent = s.title;
  $('scode').textContent = s.code;
  $('stext').textContent = s.text;
  $('shint').textContent = s.hint;
  $('sfacts').innerHTML = facts(i).map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
  const hist = $('hist');
  hist.hidden = i !== 4;
  if (i === 4) drawHistogram(hist);
}

function fmt(v, d = 3) {
  return Number.isFinite(v) ? v.toFixed(d) : String(v);
}

// As in main.cpp: a missed document counts as IoU 0.
function currentIoU() {
  if (!state.gt) return NaN;
  const quad = state.result.final;
  return quad.length ? DS.IoU(quad, state.gt).iou : 0;
}

function facts(i) {
  const r = state.result;
  const scored = r.candidates.filter((c) => c.status === 'scored');
  const src = state.src;
  switch (i) {
    case 0: return [['original', `${src.cols} x ${src.rows}`], ['scale s', fmt(r.scale, 4)], ['working frame', `${r.W} x ${r.H}`]];
    case 1: return [['channels', '1 (8-bit)']];
    case 2: return [['clip limit', state.params.claheClip], ['tiles', `${state.params.claheTiles} x ${state.params.claheTiles}`]];
    case 3: return [['max |G|', fmt(r.maxGrad, 1)], ['rescale factor', fmt(255 / (r.maxGrad + 1e-3), 4)]];
    case 4: {
      const d = r.mats.otsu.data;
      let on = 0;
      for (let k = 0; k < d.length; k++) if (d[k]) on++;
      return [['t*', r.otsuThreshold], ['edge pixels', `${(100 * on / d.length).toFixed(1)} %`]];
    }
    case 5: return [['iterations', state.params.closeIter]];
    case 6: return [['contours', r.contours.length], ['points (total)', r.contours.reduce((a, c) => a + c.length, 0)]];
    case 7: return [['candidates', r.candidates.length], ['scored', scored.length], ['rejected', r.candidates.length - scored.length], ['FastLineDetector', 'not in OpenCV.js']];
    case 8: {
      const iou = currentIoU();
      const win = r.candidates.find((c) => c.source === r.chosen);
      return [['selected', r.chosen], ['score S', win ? fmt(win.score) : (r.fallback ? 'fallback' : 'none')], ['IoU', fmt(iou)]];
    }
  }
  return [];
}

function drawHistogram(c) {
  const r = state.result;
  const d = r.mats.gradient.data;
  const h = new Float64Array(256);
  for (let k = 0; k < d.length; k++) h[d[k]]++;
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const lh = Array.from(h, (v) => Math.log10(1 + v));
  const mx = Math.max(...lh);
  const t = r.otsuThreshold;
  const bw = W / 256;
  for (let i = 0; i < 256; i++) {
    const bh = (lh[i] / mx) * (H - 20);
    ctx.fillStyle = i <= t ? css('--blue') : css('--orange');
    ctx.fillRect(i * bw, H - bh, Math.max(1, bw - 0.6), bh);
  }
  // between-class variance
  const tot = d.length;
  let w0 = 0, s0 = 0, sum = 0;
  for (let i = 0; i < 256; i++) sum += i * h[i];
  const sb = [];
  for (let i = 0; i < 256; i++) {
    w0 += h[i]; s0 += i * h[i];
    const w1 = tot - w0;
    sb.push(w0 && w1 ? w0 * w1 * Math.pow(s0 / w0 - (sum - s0) / w1, 2) : 0);
  }
  const smax = Math.max(...sb);
  ctx.strokeStyle = css('--accent');
  ctx.lineWidth = 3;
  ctx.beginPath();
  sb.forEach((v, i) => {
    const y = H - (v / smax) * (H - 20);
    i ? ctx.lineTo(i * bw, y) : ctx.moveTo(i * bw, y);
  });
  ctx.stroke();
  ctx.fillStyle = css('--text');
  ctx.font = '600 22px ui-monospace, monospace';
  ctx.fillText(`t* = ${t}`, (t + 3) * bw, 26);
  ctx.fillRect(t * bw, 0, 2, H);
}

// ------------------------------------------------------------------ overlay and pointer

let drag = -1;

function drawOverlay() {
  const r = state.result;
  const ov = $('overlay');
  const ctx = ov.getContext('2d');
  ctx.clearRect(0, 0, ov.width, ov.height);
  if (state.stage === 8 && state.gt) {
    state.gt.forEach((p, k) => {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 7, 0, 2 * Math.PI);
      ctx.fillStyle = k === drag ? '#ffffff' : '#3fb950';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#0d1117';
      ctx.stroke();
    });
  }
}

function toImage(e) {
  const ov = $('overlay');
  const rect = ov.getBoundingClientRect();
  return { x: (e.clientX - rect.left) * ov.width / rect.width, y: (e.clientY - rect.top) * ov.height / rect.height, rect };
}

function distToSegment(p, a, b) {
  const dx = b.x - a.x, dy = b.y - a.y;
  const L = dx * dx + dy * dy;
  const t = L ? Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / L)) : 0;
  return Math.hypot(p.x - a.x - t * dx, p.y - a.y - t * dy);
}

function distToPoly(p, q) {
  let d = Infinity;
  for (let i = 0; i < q.length; i++) d = Math.min(d, distToSegment(p, q[i], q[(i + 1) % q.length]));
  return d;
}

function reflect101(i, n) {
  if (i < 0) return -i;
  if (i >= n) return 2 * n - i - 2;
  return i;
}

function lensGradient(p) {
  const r = state.result;
  const eq = r.mats.clahe.data;
  const x = Math.floor(p.x), y = Math.floor(p.y);
  const v = [];
  for (let dy = -1; dy <= 1; dy++) {
    const row = [];
    for (let dx = -1; dx <= 1; dx++) row.push(eq[reflect101(y + dy, r.H) * r.W + reflect101(x + dx, r.W)]);
    v.push(row);
  }
  const gx = (v[0][2] + 2 * v[1][2] + v[2][2]) - (v[0][0] + 2 * v[1][0] + v[2][0]);
  const gy = (v[2][0] + 2 * v[2][1] + v[2][2]) - (v[0][0] + 2 * v[0][1] + v[0][2]);
  const g = Math.hypot(gx, gy);
  const g8 = Math.min(255, Math.round(g * 255 / (r.maxGrad + 1e-3)));
  const stored = r.mats.gradient.data[y * r.W + x];
  return `pixel (${x}, ${y}) in the CLAHE image<table>${v.map((row) => '<tr>' + row.map((c) => `<td>${c}</td>`).join('') + '</tr>').join('')}</table>` +
    `<span style="color:var(--orange)">Gx = ${gx}</span>   <span style="color:var(--purple)">Gy = ${gy}</span><br>` +
    `|G| = ${g.toFixed(1)}  -> x 255 / ${r.maxGrad.toFixed(1)} = ${g8}<br><span class="muted">stored value: ${stored}</span>`;
}

function bindPointer() {
  const ov = $('overlay');
  const lens = $('lens');
  ov.addEventListener('pointermove', (e) => {
    const r = state.result;
    if (!r) return;
    const p = toImage(e);
    if (drag >= 0) {
      state.gt[drag] = { x: Math.max(0, Math.min(r.W - 1, p.x)), y: Math.max(0, Math.min(r.H - 1, p.y)) };
      drawStage($('view'), 8, false);
      drawOverlay();
      $('sfacts').innerHTML = facts(8).map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
      renderCards();
      return;
    }
    lens.style.display = 'none';
    ov.style.cursor = 'default';
    if (state.stage === 3) {
      lens.innerHTML = lensGradient(p);
      lens.style.display = 'block';
      const box = $('stagebox').getBoundingClientRect();
      let lx = e.clientX - box.left + 16, ly = e.clientY - box.top + 16;
      if (lx + 230 > box.width) lx -= 260;
      if (ly + 170 > box.height) ly -= 190;
      lens.style.left = lx + 'px';
      lens.style.top = ly + 'px';
    } else if (state.stage === 6) {
      let best = -1, bd = 8;
      r.contours.forEach((c, k) => { const d = distToPoly(p, c); if (d < bd) { bd = d; best = k; } });
      if (best !== state.hoverContour) {
        state.hoverContour = best;
        drawStage($('view'), 6, false);
      }
      if (best >= 0) {
        const c = r.contours[best];
        lens.innerHTML = `contour #${best}<br>${c.length} points<br>area ${DS.polyArea(c).toFixed(0)} px²<br>approxPolyDP: ${r.approxVertexCounts[best]} vertices`;
        lens.style.display = 'block';
        const box = $('stagebox').getBoundingClientRect();
        lens.style.left = Math.min(e.clientX - box.left + 14, box.width - 200) + 'px';
        lens.style.top = (e.clientY - box.top + 14) + 'px';
      }
    } else if (state.stage === 7) {
      let best = null, bd = 6;
      for (const c of r.candidates) {
        if (c.status !== 'scored') continue;
        const d = distToPoly(p, c.quad);
        if (d < bd) { bd = d; best = c; }
      }
      if (best !== state.hover) {
        state.hover = best;
        drawStage($('view'), 7, false);
        highlightRow();
      }
    } else if (state.stage === 8 && state.gt) {
      const near = state.gt.some((q) => Math.hypot(q.x - p.x, q.y - p.y) < 12);
      ov.style.cursor = near ? 'grab' : 'default';
    }
  });
  ov.addEventListener('pointerleave', () => { lens.style.display = 'none'; });
  ov.addEventListener('pointerdown', (e) => {
    if (state.stage !== 8 || !state.gt) return;
    const p = toImage(e);
    let bd = 14;
    state.gt.forEach((q, k) => { const d = Math.hypot(q.x - p.x, q.y - p.y); if (d < bd) { bd = d; drag = k; } });
    if (drag >= 0) { ov.setPointerCapture(e.pointerId); drawOverlay(); }
  });
  ov.addEventListener('pointerup', () => {
    if (drag >= 0) { drag = -1; drawOverlay(); renderThumbs(); }
  });
}

// ------------------------------------------------------------------ table and cards

function renderTable() {
  const r = state.result;
  const tb = $('table').querySelector('tbody');
  const rows = r.candidates.slice().sort((a, b) => {
    const sa = a.status === 'scored', sb = b.status === 'scored';
    if (sa !== sb) return sa ? -1 : 1;
    return b.score - a.score;
  });
  const Aimg = r.W * r.H;
  tb.innerHTML = '';
  rows.forEach((c, k) => {
    const tr = document.createElement('tr');
    const scored = c.status === 'scored';
    tr.className = (c.source === r.chosen ? 'best' : '') + (scored ? '' : ' rejected');
    const p = state.params;
    const seg = scored ? [
      [p.wArea * c.areaFit, 'var(--blue)'], [p.wWhite * c.wFit, 'var(--accent)'],
      [p.wEdge * c.edgeFit, 'var(--purple)'], [p.wAR * c.arFit, 'var(--yellow)'],
    ] : [];
    const bar = `<span class="bar">${seg.map(([v, col]) => `<i style="width:${Math.max(0, v) * 120}px;background:${col}"></i>`).join('')}</span>`;
    const n = (v) => (scored ? fmt(v) : '');
    tr.innerHTML = `<td>${k + 1}</td><td class="mono">${c.source}</td><td>${scored ? (c.source === r.chosen ? '<b style="color:var(--orange)">selected</b>' : 'scored') : c.status}</td>` +
      `<td>${fmt(c.area / Aimg)}</td><td>${n(c.areaFit)}</td><td>${n(c.wFit)}</td><td>${n(c.edgeFit)}</td><td>${n(c.arFit)}</td>` +
      `<td><b>${scored ? fmt(c.score) : ''}</b></td><td>${bar}</td>`;
    tr.addEventListener('mouseenter', () => {
      state.hover = c;
      if (state.stage === 7) drawStage($('view'), 7, false);
      highlightRow();
    });
    tr.addEventListener('click', () => { state.hover = c; state.stage = 7; renderStage(); highlightRow(); });
    tr._cand = c;
    tb.appendChild(tr);
  });
}

function highlightRow() {
  [...$('table').querySelectorAll('tbody tr')].forEach((tr) => tr.classList.toggle('hover', tr._cand === state.hover));
}

function renderCards() {
  const r = state.result;
  const win = r.candidates.find((c) => c.source === r.chosen);
  const iou = currentIoU();
  const cards = [
    ['selected', r.chosen || '-', ''],
    ['score S', win ? fmt(win.score) : (r.fallback ? 'fallback' : 'none'), ''],
    ['IoU vs ground truth', fmt(iou), 'orange'],
    ['contours / candidates', `${r.contours.length} / ${r.candidates.length}`, ''],
    ['run time', `${r.ms.toFixed(0)} ms`, ''],
  ];
  $('cards').innerHTML = cards.map(([k, v, cls]) => `<div class="card"><div class="k">${k}</div><div class="v ${cls}">${v}</div></div>`).join('');
  const ref = $('ref');
  if (state.scene < 0) { ref.hidden = true; return; }
  const s = scenes[state.scene].reference;
  ref.hidden = false;
  if (!isDefault()) {
    ref.className = 'ref differ';
    ref.innerHTML = `Parameters or switches differ from the repository, so the C++ reference (selected <code>${s.chosen}</code>, IoU ${s.iou.toFixed(3)}) does not apply.`;
    return;
  }
  const gtSame = scenes[state.scene].gt.every(([x, y], k) => Math.abs(x - state.gt[k].x) < 1e-6 && Math.abs(y - state.gt[k].y) < 1e-6);
  const same = r.chosen === s.chosen && (!gtSame || Math.abs(iou - s.iou) < 1e-4);
  ref.className = 'ref ' + (same ? 'match' : 'differ');
  ref.innerHTML = (same ? '<b style="color:var(--green)">Matches the C++ program.</b> ' : '<b style="color:var(--orange)">Differs from the C++ program.</b> ') +
    `C++ reference: selected <code>${s.chosen}</code> (S = ${s.score.toFixed(3)}), IoU ${s.iou.toFixed(4)}, Otsu t* = ${s.otsu}, ${s.contours} contours. ` +
    (s.fld !== null ? `The C++ build also scored a FastLineDetector candidate (S = ${s.fld.toFixed(3)}), which OpenCV.js does not provide; it did not win.` : '');
}

// ------------------------------------------------------------------ playback

function stopPlay() {
  if (state.playing) { clearInterval(state.playing); state.playing = null; $('play').textContent = 'Play all stages'; }
}

function bindPlayback() {
  $('prev').addEventListener('click', () => { stopPlay(); state.stage = (state.stage + STAGES.length - 1) % STAGES.length; renderStage(); });
  $('next').addEventListener('click', () => { stopPlay(); state.stage = (state.stage + 1) % STAGES.length; renderStage(); });
  $('play').addEventListener('click', () => {
    if (state.playing) { stopPlay(); return; }
    state.stage = 0;
    renderStage();
    $('play').textContent = 'Stop';
    state.playing = setInterval(() => {
      if (state.stage === STAGES.length - 1) { stopPlay(); return; }
      state.stage++;
      renderStage();
    }, 1800);
  });
}

// ------------------------------------------------------------------ boot

window.onOpenCvScript = async function () {
  try {
    let c = window.cv;
    if (c instanceof Promise) c = await c;
    else if (!c.Mat) await new Promise((res) => { c.onRuntimeInitialized = res; });
    cv = c;
    await scenesReady;
    $('loading').hidden = true;
    await selectScene(0);
  } catch (err) {
    $('loadmsg').textContent = 'OpenCV.js failed to initialise: ' + err;
  }
};

window.onOpenCvError = function () {
  $('loadmsg').textContent = 'OpenCV.js could not be downloaded from cdn.jsdelivr.net. Check the network and reload.';
  document.querySelector('#loading .spinner').hidden = true;
};

buildParams();
bindInput();
bindPointer();
bindPlayback();
const scenesReady = loadScenes();
