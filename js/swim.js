/**
 * The carp and its tracker.
 *
 * The carp is one flat painting bent along a spine. The tracker is an honest
 * constant-velocity filter: ten times a second it is told where the carp is,
 * and in between it can only guess from the speed it last believed in. So it
 * lags when the carp starts and overshoots when it turns.
 *
 * Nothing runs while the carp is still or off screen.
 */
import { program, texture } from './gl.js';

const W = 1800, H = 1160;          // the pond's own units
const LENGTH = 560;                // carp, nose to tail
const JOINTS = 40;
const RATIO = 560 / 1200;          // the fish picture, height / width
const NOSE = 0.985, TAIL = 0.095;  // where it starts and ends in that picture
const SPRITE = LENGTH / (NOSE - TAIL);
// Half-width of the silhouette, fins included, from nose to tail, as a share of the picture's width.
const GIRTH = [0.02, 0.05, 0.12, 0.16, 0.08, 0.06, 0.09, 0.05, 0.02, 0.05, 0.1];

const VERTEX = `#version 300 es
in vec4 v; out vec2 uv;
void main() { uv = v.zw; gl_Position = vec4(v.xy, 0., 1.); }`;
const FRAGMENT = `#version 300 es
precision mediump float;
in vec2 uv; out vec4 color; uniform sampler2D ink;
void main() { color = texture(ink, uv); }`;

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));

export async function swim(pond) {
  const picture = pond.querySelector('.fish');
  const box = pond.querySelector('.box rect');
  const label = pond.querySelector('.iou');
  const canvas = document.createElement('canvas');
  canvas.setAttribute('aria-hidden', 'true');
  const gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: true });
  if (!gl) return;

  let vertices;
  try {
    picture.loading = 'eager';
    await picture.decode();
    const p = program(gl, VERTEX, FRAGMENT);
    gl.useProgram(p);
    texture(gl, picture);
    vertices = new Float32Array(JOINTS * 2 * 4);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    const v = gl.getAttribLocation(p, 'v');
    gl.enableVertexAttribArray(v);
    gl.vertexAttribPointer(v, 4, gl.FLOAT, false, 0, 0);
  } catch {
    return;
  }

  const seg = LENGTH / (JOINTS - 1);
  const fish = { x: 1540, y: 250, a: Math.PI, v: 0, beat: 0 };
  const spine = Array.from({ length: JOINTS }, (_, i) => ({ x: fish.x + i * seg, y: fish.y }));
  const drawn = spine.map((s) => ({ ...s }));
  const track = { x: 0, y: 0, w: 0, h: 0, vx: 0, vy: 0, wait: 0 };
  let tour = [[1180, 290], [820, 330], [860, 610], [1270, 520]];
  let goal = null, last = 0, running = false, onScreen = false, started = false, size = { w: 0, h: 0, left: 0, right: W };

  function measure() {
    const r = pond.getBoundingClientRect();
    const view = pond.parentElement.getBoundingClientRect();
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(r.width * dpr);
    canvas.height = Math.round(r.height * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
    // On a narrow screen only part of the pond shows.
    size = {
      w: r.width, h: r.height,
      left: (Math.max(0, view.left) - r.left) / r.width * W,
      right: (Math.min(view.right, innerWidth) - r.left) / r.width * W,
    };
  }

  function outline() {
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (let i = 0; i < JOINTS; i++) {
      const f = i / (JOINTS - 1) * (GIRTH.length - 1), k = Math.min(GIRTH.length - 2, Math.floor(f));
      const r = (GIRTH[k] + (GIRTH[k + 1] - GIRTH[k]) * (f - k)) * SPRITE;
      const { x, y, nx, ny } = drawn[i];
      x0 = Math.min(x0, x - Math.abs(nx) * r); x1 = Math.max(x1, x + Math.abs(nx) * r);
      y0 = Math.min(y0, y - Math.abs(ny) * r); y1 = Math.max(y1, y + Math.abs(ny) * r);
    }
    return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, w: x1 - x0, h: y1 - y0 };
  }

  function step(dt) {
    if (!goal && tour.length) {
      const [x, y] = tour[0];
      goal = { x: clamp(x, size.left + 150, size.right - 120), y, tour: true };
    }
    let want = 0;
    if (goal) {
      const dx = goal.x - fish.x, dy = goal.y - fish.y, d = Math.hypot(dx, dy);
      const passing = goal.tour && tour.length > 1;
      if (d < (passing ? 130 : 46)) {
        if (goal.tour) tour.shift();
        goal = null;
      } else {
        const turn = wrap(Math.atan2(dy, dx) - fish.a);
        fish.a += clamp(turn, -1, 1) * Math.min(1, 3.4 * dt) * (0.35 + fish.v / 420);
        want = clamp(d * 1.7, 90, 560) * (0.45 + 0.55 * Math.max(0, Math.cos(turn)));
      }
    }
    fish.v += (want - fish.v) * (1 - Math.exp(-dt * (want > fish.v ? 2.6 : 1.7)));
    fish.x = clamp(fish.x + Math.cos(fish.a) * fish.v * dt, 60, W - 60);
    fish.y = clamp(fish.y + Math.sin(fish.a) * fish.v * dt, 60, H - 60);
    fish.beat += dt * (3.2 + fish.v * 0.017);

    // Each joint is pulled along by the one ahead of it.
    spine[0].x = fish.x; spine[0].y = fish.y;
    for (let i = 1; i < JOINTS; i++) {
      const a = spine[i - 1], b = spine[i];
      const d = Math.hypot(b.x - a.x, b.y - a.y) || 1;
      b.x = a.x + (b.x - a.x) / d * seg;
      b.y = a.y + (b.y - a.y) / d * seg;
    }
    const swing = 30 * clamp(fish.v / 260, 0, 1);
    for (let i = 0; i < JOINTS; i++) {
      const a = spine[Math.max(0, i - 1)], b = spine[Math.min(JOINTS - 1, i + 1)];
      const d = Math.hypot(b.x - a.x, b.y - a.y) || 1, f = i / (JOINTS - 1);
      const nx = -(b.y - a.y) / d, ny = (b.x - a.x) / d;
      const o = swing * (0.05 + 0.95 * f ** 1.7) * Math.sin(fish.beat - f * 4.6);
      drawn[i] = { x: spine[i].x + nx * o, y: spine[i].y + ny * o, nx, ny };
    }
  }

  function follow(dt, truth) {
    if (!track.w) Object.assign(track, truth);
    track.x += track.vx * dt;
    track.y += track.vy * dt;
    track.wait += dt;
    if (track.wait >= 0.1) {
      const ex = truth.x - track.x, ey = truth.y - track.y;
      track.x += 0.34 * ex; track.y += 0.34 * ey;
      track.vx += 0.085 * ex / track.wait; track.vy += 0.085 * ey / track.wait;
      track.w += 0.3 * (truth.w - track.w); track.h += 0.3 * (truth.h - track.h);
      track.wait = 0;
    }
  }

  function draw(truth) {
    for (let i = 0; i < JOINTS; i++) {
      const { x, y, nx, ny } = drawn[i], u = NOSE - (NOSE - TAIL) * i / (JOINTS - 1), r = SPRITE * RATIO / 2;
      vertices.set([(x - nx * r) / W * 2 - 1, 1 - (y - ny * r) / H * 2, u, 0,
        (x + nx * r) / W * 2 - 1, 1 - (y + ny * r) / H * 2, u, 1], i * 8);
    }
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.DYNAMIC_DRAW);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, JOINTS * 2);

    const left = track.x - track.w / 2, top = track.y - track.h / 2;
    box.setAttribute('x', left); box.setAttribute('y', top);
    box.setAttribute('width', track.w); box.setAttribute('height', track.h);
    const ow = Math.max(0, Math.min(left + track.w, truth.x + truth.w / 2) - Math.max(left, truth.x - truth.w / 2));
    const oh = Math.max(0, Math.min(top + track.h, truth.y + truth.h / 2) - Math.max(top, truth.y - truth.h / 2));
    const iou = ow * oh / (track.w * track.h + truth.w * truth.h - ow * oh);
    label.textContent = `IoU ${iou.toFixed(2)}`;
    label.style.transform = `translate(${left / W * size.w}px, calc(${top / H * size.h}px - 1.45em))`;
    return iou;
  }

  function frame(now) {
    const dt = Math.min(0.033, (now - last) / 1000 || 0.016);
    last = now;
    step(dt);
    const truth = outline();
    follow(dt, truth);
    const iou = draw(truth);
    const settled = !goal && !tour.length && fish.v < 3 && iou > 0.985 && Math.hypot(track.vx, track.vy) < 3;
    running = onScreen && !settled;
    if (running) requestAnimationFrame(frame);
  }
  function wake() {
    if (running || !onScreen || !started) return;
    running = true;
    last = performance.now();
    requestAnimationFrame(frame);
  }

  function lead(event) {
    const r = pond.getBoundingClientRect();
    tour = [];
    goal = { x: (event.clientX - r.left) / r.width * W, y: (event.clientY - r.top) / r.height * H };
    wake();
  }

  measure();
  pond.prepend(canvas);
  pond.closest('figure').classList.add('swimming');
  step(0.001);
  Object.assign(track, outline());
  draw(outline());
  pond.addEventListener('pointermove', lead);
  pond.addEventListener('pointerdown', lead);
  new ResizeObserver(() => { measure(); if (!running) draw(outline()); }).observe(pond);
  new IntersectionObserver(([e]) => {
    onScreen = e.isIntersecting;
    started ||= e.intersectionRatio > 0.45;
    wake();
  }, { threshold: [0, 0.46] }).observe(pond);
}
