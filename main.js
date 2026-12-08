const PLANES = ['axial', 'coronal', 'sagittal'];
const MIN_WEEK = 19;
const MAX_WEEK = 42;
const TEST_MAE_WEEKS = 1.02;

const $ = (id) => document.getElementById(id);

// The three picked slices, in the order they were chosen: { dataUrl, plane }
let scans = [];

const dropZone = $('drop-all');
const input = $('input-all');
const films = $('preview-all-container');
const dropEmpty = $('drop-all-content');
const btnAnalyze = $('analyze-btn');
const btnClear = $('remove-all-btn');
const status = $('status');
const results = $('results-section');

// Week ticks under the ruler, drawn once
(function drawTicks() {
  const ticks = $('ruler-ticks');
  for (let w = MIN_WEEK; w <= MAX_WEEK; w++) {
    const tick = document.createElement('span');
    tick.style.left = `${weekToPct(w)}%`;
    if (w % 5 === 0) {
      tick.className = 'major';
      tick.textContent = w;
    }
    ticks.appendChild(tick);
  }
})();

function weekToPct(week) {
  const clamped = Math.min(MAX_WEEK, Math.max(MIN_WEEK, week));
  return ((clamped - MIN_WEEK) / (MAX_WEEK - MIN_WEEK)) * 100;
}

// Picking files
dropZone.addEventListener('click', (e) => {
  if (scans.length === 0 && !e.target.closest('select')) input.click();
});
dropZone.addEventListener('keydown', (e) => {
  if ((e.key === 'Enter' || e.key === ' ') && scans.length === 0) {
    e.preventDefault();
    input.click();
  }
});
input.addEventListener('change', (e) => handleFiles(e.target.files));
dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('over'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('over');
  handleFiles(e.dataTransfer.files);
});
btnClear.addEventListener('click', clearScans);

for (let i = 0; i < 3; i++) {
  $(`plane-${i}`).addEventListener('change', (e) => setPlane(i, e.target.value));
}

function say(message, isError = false) {
  status.textContent = message;
  status.classList.toggle('error', isError);
}

function clearScans() {
  scans = [];
  for (let i = 0; i < 3; i++) $(`preview-${i}`).src = '';
  films.classList.add('hidden');
  dropEmpty.classList.remove('hidden');
  dropZone.classList.remove('filled');
  btnClear.classList.add('hidden');
  results.classList.add('hidden');
  input.value = '';
  say('');
  btnAnalyze.disabled = true;
}

// Guess the plane from the file name ("..._cor_...", "sagittal.png"), else use pick order
function guessPlanes(names) {
  const hints = { axial: /ax/i, coronal: /cor/i, sagittal: /sag/i };
  const planes = names.map((name) => PLANES.find((p) => hints[p].test(name)) || null);
  const unused = PLANES.filter((p) => !planes.includes(p));
  const seen = new Set();
  return planes.map((p) => {
    if (p && !seen.has(p)) {
      seen.add(p);
      return p;
    }
    return unused.shift();
  });
}

// Give slice i the chosen plane; whichever slice had it takes slice i's old plane
function setPlane(i, plane) {
  const other = scans.findIndex((s, j) => j !== i && s.plane === plane);
  if (other !== -1) scans[other].plane = scans[i].plane;
  scans[i].plane = plane;
  scans.forEach((s, j) => { $(`plane-${j}`).value = s.plane; });
  results.classList.add('hidden');
}

async function handleFiles(fileList) {
  const files = Array.from(fileList);
  if (files.length !== 3) {
    say(`That was ${files.length} file${files.length === 1 ? '' : 's'}. Choose exactly three: one axial, one coronal and one sagittal.`, true);
    return;
  }
  if (!files.every((f) => f.type.startsWith('image/'))) {
    say('One of those files is not an image. Use JPG or PNG slices.', true);
    return;
  }

  const dataUrls = await Promise.all(files.map((file) => new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = (e) => resolve(e.target.result);
    reader.readAsDataURL(file);
  })));

  if (new Set(dataUrls).size !== 3) {
    say('Two of those images are identical. Choose three different slices.', true);
    return;
  }

  const planes = guessPlanes(files.map((f) => f.name));
  scans = dataUrls.map((dataUrl, i) => ({ dataUrl, plane: planes[i] }));
  scans.forEach((scan, i) => {
    $(`preview-${i}`).src = scan.dataUrl;
    $(`plane-${i}`).value = scan.plane;
  });

  dropEmpty.classList.add('hidden');
  films.classList.remove('hidden');
  dropZone.classList.add('filled');
  btnClear.classList.remove('hidden');
  results.classList.add('hidden');
  btnAnalyze.disabled = false;
  say('Check the plane under each slice, then estimate.');
}

function dataUrlToBlob(dataUrl) {
  const [head, body] = dataUrl.split(',');
  const mime = head.split(':')[1].split(';')[0];
  const bytes = atob(body);
  const buf = new Uint8Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) buf[i] = bytes.charCodeAt(i);
  return new Blob([buf], { type: mime });
}

// Estimating
btnAnalyze.addEventListener('click', async () => {
  btnAnalyze.disabled = true;
  btnAnalyze.textContent = 'Estimating…';
  say('Running the model. This takes a few seconds, or up to a minute if the server was asleep.');

  try {
    const form = new FormData();
    scans.forEach((scan) => form.append(scan.plane, dataUrlToBlob(scan.dataUrl), `${scan.plane}.png`));

    // Same server in production; the Vite dev server proxies /api to port 8000.
    const response = await fetch('/api/predict', { method: 'POST', body: form });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `The server answered ${response.status}.`);

    showResult(data);
    say('');
  } catch (error) {
    say(`No estimate: ${error.message}`, true);
  } finally {
    btnAnalyze.disabled = scans.length !== 3;
    btnAnalyze.textContent = 'Estimate age';
  }
});

function showResult(data) {
  const age = data.ga_weeks;
  const low = Math.max(MIN_WEEK, age - TEST_MAE_WEEKS);
  const high = Math.min(MAX_WEEK, age + TEST_MAE_WEEKS);
  const days = Math.round((age % 1) * 7);

  $('res-age').textContent = age.toFixed(1);
  $('res-range').textContent =
    `About ${Math.floor(age)} weeks and ${days} day${days === 1 ? '' : 's'}. ` +
    `On test patients the model was off by ${TEST_MAE_WEEKS} weeks on average, so read it as roughly ${low.toFixed(1)} to ${high.toFixed(1)} weeks.`;

  $('ruler-mark').style.left = `${weekToPct(age)}%`;
  $('ruler-band').style.left = `${weekToPct(low)}%`;
  $('ruler-band').style.width = `${weekToPct(high) - weekToPct(low)}%`;

  PLANES.forEach((plane) => {
    const w = data.weights[plane];
    $(`res-w-${plane}`).textContent = `${w}%`;
    $(`bar-${plane}`).style.width = `${w}%`;
    $(`res-img-${plane}`).src = data.inputs?.[plane] || '';
  });

  results.classList.remove('hidden');
  results.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
}

$('reset-btn').addEventListener('click', () => {
  clearScans();
  dropZone.scrollIntoView({ block: 'center' });
  dropZone.focus();
});
