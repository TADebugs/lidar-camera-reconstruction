import '@fontsource-variable/overpass';
import './style.css';
import { createGame } from './game.js';

const $ = (id) => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const SPEED = 5; // drive replays at five times the robot's pace

async function start() {
  const data = await (await fetch('/data/drive.json')).json();
  createGame(data.game);

  let world;
  try {
    const { createScene } = await import('./scene.js');
    world = await createScene($('scene'), data, (p) => { $('status').textContent = `Loading the map, ${Math.round(p * 100)}%`; });
  } catch (err) {
    console.error(err);
    $('status').textContent = "The 3D map couldn't load. Try a browser with WebGL 2, or watch the video below.";
    return;
  }
  $('status').textContent = '';

  const { state, end } = world;
  const lens = $('lens'), time = $('time'), play = $('play');
  lens.style.backgroundImage = 'url(/data/camera.webp)';
  const thumbs = Math.floor(end / data.thumb_every);
  const rows = Math.ceil((thumbs + 1) / data.thumb_cols);
  lens.style.backgroundSize = `${data.thumb_cols * 100}% ${rows * 100}%`;

  let playing = false, last = performance.now(), visible = true, shown = -1;
  const setPlaying = (on) => {
    if (on && state.t >= end) state.t = 0;
    playing = on;
    state.moving = on;
    play.textContent = on ? 'Pause' : 'Play';
    play.setAttribute('aria-label', on ? 'Pause the drive' : 'Play the drive');
    state.dirty = true;
  };
  const sync = () => {
    time.value = Math.round((state.t / end) * 1000);
    time.setAttribute('aria-valuetext', `${Math.round(state.t)} of ${Math.round(end)} seconds`);
    const n = Math.min(thumbs, Math.round(state.t / data.thumb_every));
    if (n !== shown) {
      shown = n;
      const c = n % data.thumb_cols, r = Math.floor(n / data.thumb_cols);
      lens.style.backgroundPosition = `${(c / (data.thumb_cols - 1)) * 100}% ${(r / Math.max(1, rows - 1)) * 100}%`;
    }
  };

  play.addEventListener('click', () => setPlaying(!playing));
  time.addEventListener('input', () => { setPlaying(false); state.t = (time.value / 1000) * end; sync(); });
  $('paint').addEventListener('click', (e) => {
    state.wantPaint = state.wantPaint ? 0 : 1;
    e.currentTarget.setAttribute('aria-pressed', String(!!state.wantPaint));
    e.currentTarget.textContent = state.wantPaint ? 'Camera color on' : 'Camera color off';
    state.dirty = true;
  });
  $('in').addEventListener('click', () => world.zoom(0.8));
  $('out').addEventListener('click', () => world.zoom(1.25));
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; last = performance.now(); }).observe($('top'));

  function tick(now) {
    requestAnimationFrame(tick);
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (!visible) return;
    if (playing) {
      state.t = Math.min(end, state.t + dt * SPEED);
      if (state.t >= end) setPlaying(false);
      sync();
      state.dirty = true;
    }
    if (state.dirty) state.dirty = world.draw(dt, false);
  }
  // With reduced motion, open on a finished stretch of the map instead of playing it.
  state.t = calm ? 40 : 6;
  sync();
  world.draw(0, true);
  if (!calm) setPlaying(true);
  requestAnimationFrame(tick);
  if (import.meta.env.DEV) window.__world = world;
}

start();
