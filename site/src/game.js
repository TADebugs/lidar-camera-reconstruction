// Match one laser scan to the photo taken at the same moment, then compare with ROS.
const $ = (id) => document.getElementById(id);
const SHOWN = 8; // photos offered per round, out of the 11 exported

export function createGame(rounds) {
  const photo = $('photo'), dots = $('dots').getContext('2d'), pick = $('pick'), lock = $('lock'), verdict = $('verdict');
  let round = 0, first = 0, locked = false, total = { you: 0, loose: 0, good: 0 };
  const cache = {};

  const src = (r, i) => `/data/game${r}_${String(i).padStart(2, '0')}.webp`;
  const chosen = () => first + Number(pick.value);

  function drawDots() {
    dots.clearRect(0, 0, 1280, 960);
    const p = rounds[round].points;
    dots.fillStyle = '#ffc800';
    dots.strokeStyle = 'rgba(19, 35, 43, .75)';
    dots.lineWidth = 2;
    for (let i = 0; i < p.length; i += 2) {
      dots.beginPath();
      dots.arc(p[i] * 2, p[i + 1] * 2, 4.6, 0, 7);
      dots.stroke();
      dots.fill();
    }
  }

  function show() {
    photo.src = src(round, chosen());
    pick.setAttribute('aria-valuetext', `Photo ${Number(pick.value) + 1} of ${SHOWN}`);
  }

  function begin() {
    locked = false;
    // Slide the window so the right photo isn't always in the middle.
    first = Math.floor(Math.random() * (rounds[round].gap_ms.length - SHOWN + 1));
    const best = rounds[round].best - first;
    pick.max = SHOWN - 1;
    pick.value = best < SHOWN / 2 ? SHOWN - 1 : 0;
    pick.disabled = false;
    $('round').textContent = `Round ${round + 1} of ${rounds.length}`;
    lock.textContent = 'Use this photo';
    verdict.replaceChildren();
    cache[round] ??= rounds[round].gap_ms.map((_, i) => Object.assign(new Image(), { src: src(round, i) }));
    drawDots();
    show();
  }

  function add(tag, text, cls) {
    const e = document.createElement(tag);
    e.textContent = text;
    if (cls) e.className = cls;
    verdict.append(e);
    return e;
  }

  function judge() {
    const r = rounds[round], mine = Math.abs(r.gap_ms[chosen()]);
    const loose = Math.abs(r.ros_loose_ms), good = Math.abs(r.ros_good_ms);
    total.you += mine; total.loose += loose; total.good += good;
    locked = true;
    pick.disabled = true;
    const hit = chosen() === r.best;
    if (hit) add('strong', 'That is the right photo.');
    else add('strong', `Off by ${mine} milliseconds.`, 'bad');
    add('p', hit
      ? `It was taken ${mine} milliseconds from the scan. The broken software picked one ${loose} milliseconds away.`
      : `The dots land about ${Math.round(r.off_px[chosen()])} pixels from where they belong. The broken software was ${loose} milliseconds off.`);
    lock.textContent = round + 1 < rounds.length ? 'Next round' : 'See your score';
  }

  function finish() {
    verdict.replaceChildren();
    $('round').textContent = 'Final score';
    const won = total.you < total.loose, tied = total.you === total.loose;
    add('strong', won ? 'You beat the broken software.' : tied ? 'You tied with the broken software.' : 'The broken software beat you this time.');
    const t = add('table', '', 'score');
    t.innerHTML = '<caption hidden>Total timing error over three rounds</caption>';
    for (const [name, v] of [['You', total.you], ['Broken software', total.loose], ['Same software, set up well', total.good]]) {
      const row = t.insertRow(), h = document.createElement('th');
      h.scope = 'row';
      h.textContent = name;
      row.append(h);
      row.insertCell().textContent = `${v} ms off in total`;
    }
    lock.textContent = 'Play again';
    round = rounds.length;
  }

  pick.addEventListener('input', show);
  lock.addEventListener('click', () => {
    if (round >= rounds.length) { round = 0; total = { you: 0, loose: 0, good: 0 }; begin(); }
    else if (!locked) judge();
    else if (round + 1 < rounds.length) { round++; begin(); }
    else finish();
  });
  // The first photo loads when the game is near, so it doesn't slow the 3D map.
  new IntersectionObserver(([e], o) => { if (e.isIntersecting) { o.disconnect(); begin(); } }, { rootMargin: '900px' }).observe($('game'));
}
