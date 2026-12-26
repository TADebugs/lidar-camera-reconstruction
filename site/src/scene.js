// The drive, replayed. Points are stored in the order the robot saw them, so moving
// through time only changes how many are drawn.
import {
  BoxGeometry, BufferAttribute, BufferGeometry, ColorManagement, CylinderGeometry, GLSL3, Group, Line, LineBasicMaterial, LinearSRGBColorSpace,
  Mesh, MeshBasicMaterial, PerspectiveCamera, Points, Scene, ShaderMaterial, Vector2, Vector3, WebGLRenderer, Color,
} from 'three';

ColorManagement.enabled = false; // point colors are already display values
const HAZE = new Color('#b7c6cb');
const GROUND = -0.95; // the ground, measured from the LiDAR

const vertex = /* glsl */ `
  uniform float uHead, uFresh, uSize, uPaint, uGray;
  uniform vec3 uRobot; uniform vec2 uAhead;
  in vec3 tint;
  out vec3 vColor;
  void main() {
    vec3 p = position * 0.01;
    vec4 view = viewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * view;
    // Cut away whatever stands between the viewer and the robot.
    float ahead = dot(p.xy - uRobot.xy, uAhead);
    if (p.z - uRobot.z > 0.7 + 0.8 * max(ahead - 1.5, 0.0)) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    if (distance(p.xy, uRobot.xy) < 1.3 && abs(p.z - uRobot.z) < 0.8) gl_Position = vec4(2.0, 2.0, 2.0, 1.0); // keep the robot clear
    gl_PointSize = clamp(uSize / -view.z, 1.5, 15.0);
    float h = clamp((p.z - uRobot.z + 1.0) / 6.0, 0.0, 1.0);
    vec3 plain = mix(vec3(0.36, 0.46, 0.51), vec3(0.56, 0.65, 0.69), h);
    vec3 c = mix(mix(plain, tint, uPaint), plain * 1.08, uGray);
    float fresh = smoothstep(uHead - uFresh, uHead, float(gl_VertexID)) * (1.0 - uGray);
    c = mix(c, vec3(1.0, 0.784, 0.0), fresh * 0.9);
    vColor = mix(c, vec3(${HAZE.r.toFixed(3)}, ${HAZE.g.toFixed(3)}, ${HAZE.b.toFixed(3)}), smoothstep(16.0, 48.0, -view.z) * 0.85);
  }`;
const fragment = /* glsl */ `
  in vec3 vColor; out vec4 color;
  void main() {
    if (dot(gl_PointCoord - 0.5, gl_PointCoord - 0.5) > 0.25) discard;
    color = vec4(vColor, 1.0);
  }`;

function cloud(xyz, rgb, gray) {
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(xyz, 3));
  g.setAttribute('tint', new BufferAttribute(rgb ?? new Uint8Array(xyz.length), 3, true));
  const m = new ShaderMaterial({
    glslVersion: GLSL3, vertexShader: vertex, fragmentShader: fragment,
    uniforms: {
      uHead: { value: 0 }, uFresh: { value: 2200 }, uSize: { value: 100 }, uPaint: { value: 1 },
      uGray: { value: gray ? 1 : 0 }, uRobot: { value: new Vector3() }, uAhead: { value: new Vector2(1, 0) },
    },
  });
  const p = new Points(g, m);
  p.frustumCulled = false;
  return p;
}

function robot() {
  const r = new Group();
  const ink = new MeshBasicMaterial({ color: '#13232b' }), light = new MeshBasicMaterial({ color: '#f4f7f8' });
  const yellow = new MeshBasicMaterial({ color: '#ffc800' });
  const add = (geo, mat, x, y, z) => { const m = new Mesh(geo, mat); m.position.set(x, y, z); r.add(m); return m; };
  add(new BoxGeometry(0.8, 0.5, 0.28), light, 0, 0, GROUND + 0.36);
  add(new BoxGeometry(0.82, 0.52, 0.05), ink, 0, 0, GROUND + 0.5);
  for (const x of [-0.27, 0.27]) for (const y of [-0.31, 0.31]) add(new CylinderGeometry(0.17, 0.17, 0.12, 20), ink, x, y, GROUND + 0.17);
  add(new BoxGeometry(0.08, 0.08, 0.36), ink, 0, 0, -0.27);
  add(new CylinderGeometry(0.15, 0.15, 0.2, 24), yellow, 0, 0, 0).rotation.x = Math.PI / 2;
  add(new BoxGeometry(0.07, 0.24, 0.07), ink, 0.25, 0, 0.3);
  return r;
}

export async function createScene(canvas, data, onProgress) {
  const { frames } = data;
  const end = frames.at(-1)[0];
  const renderer = new WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.outputColorSpace = LinearSRGBColorSpace;
  const scene = new Scene();
  scene.background = HAZE;
  const camera = new PerspectiveCamera(52, 1, 0.1, 200);
  camera.up.set(0, 0, 1);

  let loaded = 0;
  const get = async (name) => {
    const r = await fetch(`/data/${name}`);
    if (!r.ok) throw new Error(`${name}: ${r.status}`);
    const b = await r.arrayBuffer();
    onProgress(++loaded / 3);
    return b;
  };
  const [cx, cc, gx] = await Promise.all([get('color.xyz'), get('color.rgb'), get('gray.xyz')]);
  const color = cloud(new Int16Array(cx), new Uint8Array(cc), false);
  const gray = cloud(new Int16Array(gx), null, true);
  const bot = robot();
  const trail = new BufferGeometry();
  trail.setAttribute('position', new BufferAttribute(new Float32Array(frames.flatMap((f) => [f[1], f[2], f[3] + GROUND + 0.06])), 3));
  const line = new Line(trail, new LineBasicMaterial({ color: '#13232b' }));
  line.frustumCulled = false;
  scene.add(gray, color, line, bot);

  const yaw = frames.map((f) => f[4]);
  for (let i = 1; i < yaw.length; i++) {
    while (yaw[i] - yaw[i - 1] > Math.PI) yaw[i] -= 2 * Math.PI;
    while (yaw[i] - yaw[i - 1] < -Math.PI) yaw[i] += 2 * Math.PI;
  }
  const state = { t: 0, spin: 0, lift: 0.56, dist: 9.5, paint: 1, wantPaint: 1, yaw: yaw[0], eye: new Vector3(), dirty: true };
  const target = new Vector3(frames[0][1], frames[0][2], frames[0][3]);

  function pose(t) {
    let a = 0, b = frames.length - 1;
    while (b - a > 1) { const m = (a + b) >> 1; if (frames[m][0] <= t) a = m; else b = m; }
    const k = Math.min(1, Math.max(0, (t - frames[a][0]) / (frames[b][0] - frames[a][0] || 1)));
    const mix = (i) => frames[a][i] + (frames[b][i] - frames[a][i]) * k;
    return { i: a, x: mix(1), y: mix(2), z: mix(3), yaw: yaw[a] + (yaw[b] - yaw[a]) * k, color: Math.round(mix(5)), gray: Math.round(mix(6)) };
  }

  function draw(dt, jump) {
    const p = pose(state.t);
    const ease = jump ? 1 : 1 - Math.exp(-dt * 3.2);
    target.x += (p.x - target.x) * ease; target.y += (p.y - target.y) * ease; target.z += (p.z - target.z) * ease;
    state.yaw += (p.yaw - state.yaw) * (jump ? 1 : 1 - Math.exp(-dt * 1.8));
    state.paint += (state.wantPaint - state.paint) * (jump ? 1 : 1 - Math.exp(-dt * 7));
    const a = state.yaw + state.spin;
    const flat = Math.cos(state.lift) * state.dist;
    const narrow = camera.aspect < 1 ? 1.25 : 1;
    camera.position.set(target.x - Math.cos(a) * flat * narrow, target.y - Math.sin(a) * flat * narrow, target.z + Math.sin(state.lift) * state.dist * narrow);
    camera.lookAt(target.x + Math.cos(a) * 1.5, target.y + Math.sin(a) * 1.5, target.z + 0.3);
    bot.position.set(p.x, p.y, p.z);
    bot.rotation.z = p.yaw;
    color.geometry.setDrawRange(0, p.color);
    gray.geometry.setDrawRange(0, p.gray);
    trail.setDrawRange(0, p.i + 1);
    const px = renderer.domElement.height / (2 * Math.tan((camera.fov * Math.PI) / 360));
    for (const [c, size, head] of [[color, 0.115, p.color], [gray, 0.085, p.gray]]) {
      const u = c.material.uniforms;
      u.uHead.value = head; u.uSize.value = size * px; u.uPaint.value = state.paint;
      u.uFresh.value = state.moving ? 2600 : 1;
      u.uRobot.value.set(p.x, p.y, p.z); u.uAhead.value.set(Math.cos(a), Math.sin(a));
    }
    renderer.render(scene, camera);
    return Math.abs(p.x - target.x) + Math.abs(p.y - target.y) + Math.abs(p.yaw - state.yaw) + Math.abs(state.wantPaint - state.paint) > 0.004;
  }

  function resize() {
    const { clientWidth: w, clientHeight: h } = canvas;
    renderer.setPixelRatio(Math.min(devicePixelRatio, w < 820 ? 1.75 : 2));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // Leave room for the words above and the controls below.
    camera.setViewOffset(w, h, w > 820 ? -w * 0.13 : 0, w > 820 ? -h * 0.03 : -h * 0.1, w, h);
    camera.updateProjectionMatrix();
    state.dirty = true;
  }
  new ResizeObserver(resize).observe(canvas);
  resize();

  let from = null;
  canvas.addEventListener('pointerdown', (e) => { from = [e.clientX, e.clientY, state.spin, state.lift]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', (e) => {
    if (!from) return;
    state.spin = from[2] - (e.clientX - from[0]) * 0.006;
    state.lift = Math.min(1.45, Math.max(0.18, from[3] + (e.clientY - from[1]) * 0.005));
    state.dirty = true;
  });
  canvas.addEventListener('keydown', (e) => {
    const [spin, lift] = { ArrowLeft: [0.12, 0], ArrowRight: [-0.12, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08] }[e.key] ?? [];
    if (spin === undefined) return;
    e.preventDefault();
    state.spin += spin;
    state.lift = Math.min(1.45, Math.max(0.18, state.lift + lift));
    state.dirty = true;
  });
  for (const n of ['pointerup', 'pointercancel']) canvas.addEventListener(n, () => { from = null; });

  return { state, end, draw, zoom(k) { state.dist = Math.min(28, Math.max(4, state.dist * k)); state.dirty = true; } };
}
