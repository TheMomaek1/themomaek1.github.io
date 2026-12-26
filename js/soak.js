/**
 * The opening: the landscape soaks into the paper, far hills first.
 * It plays once on a canvas laid over the pictures, then hands back to them.
 * If anything is missing (WebGL2, a picture, time) the pictures simply show.
 */
import { program, texture } from './gl.js';

const SECONDS = 4.2;

const VERTEX = `#version 300 es
in vec2 at; out vec2 uv;
void main() { uv = at * .5 + .5; gl_Position = vec4(at, 0., 1.); }`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 uv; out vec4 color;
uniform sampler2D far, mid, near;
uniform float t, aspect;

float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) { float a = .5, s = 0.; for (int i = 0; i < 5; i++) { s += a * noise(p); p = p * 2.03 + 17.; a *= .5; } return s; }

// One wash. Ink spreads from where the brush landed; it arrives soft and
// slightly pale, gathers at the wet front, then settles.
vec4 wash(sampler2D ink, vec2 from, float start, float length) {
  float p = clamp((t - start) / length, 0., 1.);
  vec2 q = vec2(uv.x * aspect, uv.y);
  float reach = distance(q, vec2(from.x * aspect, from.y)) * .52;
  float front = reach + fbm(q * 5.) * .42 + fbm(q * 34.) * .07 - .16;
  float wet = smoothstep(front - .01, front + .34, p * 1.42);
  vec4 c = texture(ink, uv, (1. - wet) * 5.) * smoothstep(0., .55, wet);
  float rim = smoothstep(.02, .3, wet) * (1. - smoothstep(.3, .85, wet));
  return min(c * (1. + rim * .55), vec4(1.));
}

void main() {
  vec4 c = wash(far, vec2(.42, .42), 0., 2.2);
  vec4 m = wash(mid, vec2(.68, .70), .55, 2.6);
  vec4 n = wash(near, vec2(.94, .28), 1.7, 2.4);
  c = m + c * (1. - m.a);
  color = n + c * (1. - n.a);
}`;

export async function soak(stage) {
  const images = [...stage.querySelectorAll('img')];
  if (document.hidden || scrollY > innerHeight * 0.6) return;
  stage.classList.add('painting');
  const canvas = document.createElement('canvas');
  const done = () => {
    stage.classList.remove('painting');
    canvas.remove();
    canvas.getContext('webgl2')?.getExtension('WEBGL_lose_context')?.loseContext();
  };

  try {
    const gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false });
    if (!gl) throw new Error('no WebGL2');
    const late = new Promise((_, no) => setTimeout(() => no(new Error('pictures too slow')), 5000));
    await Promise.race([Promise.all(images.map((i) => i.decode())), late]);

    const box = stage.getBoundingClientRect();
    const scale = Math.min(devicePixelRatio || 1, 2, 2400 / box.width);
    canvas.width = Math.round(box.width * scale);
    canvas.height = Math.round(box.height * scale);
    canvas.setAttribute('aria-hidden', 'true');
    gl.viewport(0, 0, canvas.width, canvas.height);

    const p = program(gl, VERTEX, FRAGMENT);
    gl.useProgram(p);
    const quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const at = gl.getAttribLocation(p, 'at');
    gl.enableVertexAttribArray(at);
    gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);
    ['far', 'mid', 'near'].forEach((name, i) => {
      gl.activeTexture(gl.TEXTURE0 + i);
      texture(gl, images[i]);
      gl.uniform1i(gl.getUniformLocation(p, name), i);
    });
    gl.uniform1f(gl.getUniformLocation(p, 'aspect'), box.width / box.height);
    const time = gl.getUniformLocation(p, 't');
    stage.append(canvas);

    let start;
    const frame = (now) => {
      start ??= now;
      const t = (now - start) / 1000;
      if (t > SECONDS || gl.isContextLost()) return done();
      gl.uniform1f(time, t);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  } catch {
    done();
  }
}
