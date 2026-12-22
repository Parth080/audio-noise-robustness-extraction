const byId = (id) => document.getElementById(id);
const capturePanel = document.querySelector('.capture');
const record = byId('record');
const compare = byId('compare');
const upload = byId('upload');
const playback = byId('playback');
const language = byId('language');
const waveform = byId('waveform');
const cards = new Map();
const exampleButtons = [];
const examplePlayers = [];
let maxSeconds = 30;
let phase = 'initializing';
let clip = null;
let clipUrl = null;
let activeCapture = null;
let animation = 0;
let preview = null;

function setPhase(next) {
  phase = next;
  const editable = phase === 'idle';
  const recording = phase === 'recording';
  capturePanel.dataset.recording = recording;
  record.disabled = !editable && !recording;
  compare.disabled = !editable || !clip;
  upload.disabled = language.disabled = !editable;
  for (const button of exampleButtons) button.disabled = !editable;
  byId('upload-label').setAttribute('aria-disabled', String(!editable));
  byId('record-label').textContent = recording ? 'Stop recording' : 'Record audio';
}

function setError(message = '') {
  const error = byId('error');
  error.textContent = message;
  error.hidden = !message;
}

function setTime(seconds) {
  byId('timer').textContent = `00:${String(Math.floor(seconds)).padStart(2, '0')}`;
}

function node(tag, className, value) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (value !== undefined) element.textContent = value;
  return element;
}

function populateModels(models) {
  const list = byId('transcripts');
  for (const { key, name, description } of models) {
    const card = node('article', 'model-card');
    const header = node('div', 'model-heading');
    const time = node('span', 'model-time');
    const text = node('p', 'model-text');
    header.append(node('h3', null, name), time);
    card.append(header, node('p', 'model-description', description), text);
    cards.set(key, { card, text, time, name });
    list.append(card);
  }
  resetModels();
}

function setModel(key, state, text, time = '') {
  const target = cards.get(key);
  target.card.dataset.state = state;
  target.text.textContent = text;
  target.time.textContent = time;
}

function resetModels() {
  for (const key of cards.keys()) setModel(key, 'idle', 'Transcript will appear here.');
  byId('run-status').textContent = clip ? 'Recording ready to compare' : 'Waiting for a recording';
}

function buildBenchmark(rows) {
  const note = byId('benchmark-note');
  note.hidden = false;
  if (!rows.length) {
    note.textContent = 'Benchmark files are unavailable. Start the dashboard with --fetch to download them.';
    return;
  }
  const columns = rows.map((row) => [row.cer.en, row.cer.hi, row.cer.mr, row.intent, row.slots, row.refused / row.noise]);
  const best = columns[0].map((_, i) => (i < 3 ? Math.min : Math.max)(...columns.map((row) => row[i])));
  for (const [i, row] of rows.entries()) {
    const tr = node('tr');
    const label = node('th', null, cards.get(row.key).name);
    label.scope = 'row';
    tr.append(label);
    for (const [col, value] of columns[i].entries()) {
      const cell = node('td', value === best[col] ? 'best' : '', `${(value * 100).toFixed(1)}%`);
      if (col === 5) cell.title = `${row.refused} of ${row.noise} pure-noise clips refused by the English extractor`;
      tr.append(cell);
    }
    byId('benchmark-body').append(tr);
  }
  byId('benchmark-table').hidden = false;
  note.textContent = 'Noise refused measures the English extractor on 386 clips containing no speech. The smoke checkpoint has no paired benchmark.';
}

function drawWave(samples, live = false) {
  const ctx = waveform.getContext('2d');
  const { width, height } = waveform.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * scale);
  const pixelHeight = Math.round(height * scale);
  if (waveform.width !== pixelWidth || waveform.height !== pixelHeight) {
    waveform.width = pixelWidth;
    waveform.height = pixelHeight;
  }
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const mid = height / 2;
  ctx.strokeStyle = '#536659';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(18, mid);
  ctx.lineTo(width - 18, mid);
  ctx.stroke();
  const bars = Math.max(1, Math.floor((width - 36) / 5));
  if (!samples?.length) return;
  ctx.strokeStyle = live ? '#f2a193' : '#a2c4a8';
  ctx.lineCap = 'round';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < bars; i++) {
    const start = Math.floor(i * samples.length / bars);
    const end = Math.max(start + 1, Math.floor((i + 1) * samples.length / bars));
    let peak = 0;
    for (let j = start; j < end; j++) peak = Math.max(peak, Math.abs(samples[j]));
    const amplitude = Math.max(1, Math.min(1, peak * (live ? 2.2 : 1.6)) * mid * 0.86);
    const x = 18 + ((i + 0.5) / bars) * (width - 36);
    ctx.moveTo(x, mid - amplitude);
    ctx.lineTo(x, mid + amplitude);
  }
  ctx.stroke();
}

function monitorMic(capture) {
  if (activeCapture !== capture) return;
  capture.analyser.getFloatTimeDomainData(capture.signal);
  drawWave(capture.signal, true);
  setTime(capture.frames / capture.context.sampleRate);
  animation = requestAnimationFrame(() => monitorMic(capture));
}

function wav(samples, rate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const label = (offset, value) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  label(0, 'RIFF'); view.setUint32(4, buffer.byteLength - 8, true); label(8, 'WAVE');
  label(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true);
  view.setUint16(34, 16, true); label(36, 'data'); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const value = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + 2 * i, value < 0 ? value * 32768 : value * 32767, true);
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

function setClip(samples, rate, original) {
  if (!samples.length) throw new Error('The clip is empty. Record it again.');
  if (samples.length > maxSeconds * rate) throw new Error(`Choose a clip that is ${maxSeconds} seconds or shorter.`);
  clip = original ?? wav(samples, rate);
  if (clipUrl) URL.revokeObjectURL(clipUrl);
  clipUrl = URL.createObjectURL(clip);
  playback.src = clipUrl;
  playback.hidden = false;
  const bins = Math.min(512, samples.length);
  preview = new Float32Array(bins);
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const bin = Math.floor(i * bins / samples.length);
    preview[bin] = Math.max(preview[bin], Math.abs(samples[i]));
    peak = Math.max(peak, preview[bin]);
  }
  drawWave(preview);
  setTime(samples.length / rate);
  byId('capture-status').textContent = peak < 0.002 ? 'Very low input level' : 'Clip ready';
  byId('reference').hidden = true;
  resetModels();
}

async function finishRecording(capture) {
  if (activeCapture !== capture) return;
  activeCapture = null;
  cancelAnimationFrame(animation);
  capture.stream.getTracks().forEach((track) => track.stop());
  const rate = capture.context.sampleRate;
  void capture.context.close();
  const samples = new Float32Array(capture.frames);
  let offset = 0;
  for (const chunk of capture.chunks) {
    samples.set(chunk, offset);
    offset += chunk.length;
  }
  try {
    setClip(samples, rate);
  } catch (error) {
    byId('capture-status').textContent = clip ? 'Clip ready' : 'Mic off';
    drawWave(preview);
    setError(error.message);
  }
  setPhase('idle');
}

async function startRecording() {
  setError();
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext || !window.AudioWorkletNode) {
    setError('Microphone recording is unavailable here. Open the localhost address in Chrome or Safari, or upload audio.');
    return;
  }
  setPhase('starting');
  byId('capture-status').textContent = 'Waiting for mic access';
  let context;
  let stream;
  try {
    context = new AudioContext();
    await context.resume();
    stream = await navigator.mediaDevices.getUserMedia({ audio: {
      echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1,
    } });
    await context.audioWorklet.addModule('/pcm-worklet.js');
    const source = context.createMediaStreamSource(stream);
    const analyser = context.createAnalyser();
    const processor = new AudioWorkletNode(context, 'pcm-recorder', {
      channelCount: 1, channelCountMode: 'explicit', processorOptions: { seconds: maxSeconds },
    });
    const capture = { context, stream, source, analyser, processor, signal: new Float32Array(analyser.fftSize), chunks: [], frames: 0 };
    processor.port.onmessage = ({ data }) => {
      if (data.samples) {
        capture.chunks.push(data.samples);
        capture.frames += data.samples.length;
      } else if (data.end) {
        void finishRecording(capture);
      }
    };
    for (const track of stream.getTracks()) {
      track.addEventListener('ended', () => processor.port.postMessage('stop'), { once: true });
    }
    activeCapture = capture;
    playback.pause();
    source.connect(analyser);
    source.connect(processor);
    processor.connect(context.destination); // The worklet emits silence to its output.
    byId('capture-status').textContent = 'Recording';
    setPhase('recording');
    monitorMic(capture);
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    if (context && context.state !== 'closed') void context.close();
    activeCapture = null;
    const denied = error.name === 'NotAllowedError' || error.name === 'SecurityError';
    setError(denied ? 'Allow microphone access in your browser, then try again.' : 'Could not start the microphone. Try uploading a clip.');
    byId('capture-status').textContent = clip ? 'Clip ready' : 'Mic off';
    setPhase('idle');
  }
}

record.addEventListener('click', () => {
  if (phase === 'recording') {
    setPhase('stopping');
    byId('capture-status').textContent = 'Finishing clip';
    activeCapture.processor.port.postMessage('stop');
  } else if (phase === 'idle') {
    void startRecording();
  }
});

async function decodeClip(file) {
  if (file.size > 32 * 1024 * 1024) throw new Error('Choose an audio file under 32 MB.');
  const context = new AudioContext();
  try {
    let audio;
    try {
      audio = await context.decodeAudioData(await file.arrayBuffer());
    } catch {
      throw new Error('This audio format could not be opened. Try a WAV file.');
    }
    if (audio.duration > maxSeconds) throw new Error(`Choose a clip that is ${maxSeconds} seconds or shorter.`);
    const mono = new Float32Array(audio.length);
    for (let c = 0; c < audio.numberOfChannels; c++) {
      const samples = audio.getChannelData(c);
      for (let i = 0; i < mono.length; i++) mono[i] += samples[i] / audio.numberOfChannels;
    }
    return [mono, audio.sampleRate];
  } finally {
    void context.close();
  }
}

upload.addEventListener('change', async () => {
  const file = upload.files[0];
  if (!file) return;
  setError();
  setPhase('decoding');
  try {
    setClip(...await decodeClip(file));
  } catch (error) {
    setError(error.message);
  } finally {
    upload.value = '';
    setPhase('idle');
  }
});

async function compareExample(sample, player) {
  if (phase !== 'idle') return;
  setError();
  setPhase('decoding');
  byId('recording').scrollIntoView();
  let loaded = false;
  try {
    const response = await fetch(player.src);
    if (!response.ok) throw new Error('This experiment clip could not be loaded.');
    const original = await response.blob();
    const audio = await decodeClip(original);
    language.value = sample.lang;
    setClip(...audio, original);
    const reference = byId('reference');
    reference.textContent = sample.reference ? `Reference · “${sample.reference}”` : 'Reference · No speech';
    reference.hidden = false;
    loaded = true;
  } catch (error) {
    setError(error.message);
  } finally {
    setPhase('idle');
  }
  if (loaded) compare.click();
}

function populateExamples(samples) {
  if (!samples.length) return;
  const list = byId('example-clips');
  for (const sample of samples) {
    const card = node('article', 'example-card');
    card.id = sample.id;
    const player = node('audio');
    player.controls = true;
    player.preload = 'none';
    player.src = `/api/examples/${encodeURIComponent(sample.id)}`;
    player.setAttribute('aria-label', sample.title);
    player.addEventListener('play', () => {
      playback.pause();
      for (const other of examplePlayers) if (other !== player) other.pause();
    });
    const button = node('button', 'button example-compare', 'Compare clip');
    button.type = 'button';
    button.setAttribute('aria-label', `Compare ${sample.title}`);
    button.addEventListener('click', () => { void compareExample(sample, player); });
    card.append(node('h3', null, sample.title),
      node('p', 'example-reference', sample.reference ? `“${sample.reference}”` : 'No speech'), player, button);
    list.append(card);
    exampleButtons.push(button);
    examplePlayers.push(player);
  }
  for (const id of ['examples', 'clips-link', 'clips-nav']) byId(id).hidden = false;
  const target = byId(location.hash.slice(1));
  if (target === byId('examples') || list.contains(target)) target.scrollIntoView();
}

playback.addEventListener('play', () => {
  for (const player of examplePlayers) player.pause();
});

language.addEventListener('change', resetModels);
compare.addEventListener('click', async () => {
  if (!clip || phase !== 'idle') return;
  setError();
  setPhase('running');
  const status = byId('run-status');
  status.textContent = 'Sending the clip locally…';
  for (const key of cards.keys()) setModel(key, 'idle', 'Waiting to transcribe…');
  let finished = 0;
  let failed = 0;
  let complete = false;
  const onEvent = ({ event, model, text, seconds, device, message }) => {
    if (event === 'loading') status.textContent = 'Loading Whisper and its adapters…';
    if (event === 'ready') status.textContent = `Comparing on ${device === 'mps' ? 'Apple GPU' : device.toUpperCase()}`;
    if (event === 'running') setModel(model, 'running', 'Transcribing…');
    if (event === 'error') throw new Error(message);
    if (event === 'failed' || event === 'result') {
      if (event === 'failed') {
        failed++;
        setModel(model, 'failed', message);
      } else {
        setModel(model, text ? 'complete' : 'empty', text || 'No text returned.', `${seconds.toFixed(2)} s`);
      }
      finished++;
      status.textContent = `${finished} of ${cards.size} finished`;
    }
    if (event === 'done') {
      complete = true;
      status.textContent = failed ? `${finished - failed} transcribed · ${failed} failed` : `${finished} transcriptions complete`;
    }
  };
  try {
    const response = await fetch(`/api/transcribe?lang=${encodeURIComponent(language.value)}`, {
      method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: clip,
    });
    if (!response.ok) throw new Error((await response.json()).error);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = '';
    for (;;) {
      const { value, done } = await reader.read();
      pending += decoder.decode(value, { stream: !done });
      const lines = pending.split('\n');
      pending = lines.pop();
      for (const line of lines) if (line) onEvent(JSON.parse(line));
      if (done) break;
    }
    if (!complete) throw new Error('The comparison ended early. Check the terminal or try again.');
  } catch (error) {
    status.textContent = 'Comparison interrupted';
    for (const [key, { card }] of cards) {
      if (card.dataset.state === 'idle' || card.dataset.state === 'running') setModel(key, 'idle', 'Ready to retry.');
    }
    setError(error.message);
  } finally {
    setPhase('idle');
  }
});

new ResizeObserver(() => {
  if (!activeCapture) drawWave(preview);
}).observe(waveform);

async function initialize() {
  try {
    const response = await fetch('/api/info');
    if (!response.ok) throw new Error('Dashboard information could not be loaded.');
    const data = await response.json();
    maxSeconds = data.max_seconds;
    byId('limit').textContent = `/ 00:${String(maxSeconds).padStart(2, '0')}`;
    populateModels(data.models);
    buildBenchmark(data.benchmarks);
    populateExamples(data.examples);
    setPhase('idle');
  } catch (error) {
    setError(error.message);
  }
}

void initialize();
