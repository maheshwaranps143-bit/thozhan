/**
 * Thozhan avatar viewer.
 *
 * Loads a GLB head, connects to the Python pipeline's websocket, and applies
 * incoming viseme weights to the mesh's morph targets in the render loop.
 *
 * The clock matters. Viseme frames carry timestamps relative to the start of a
 * reply, and they only look right if they are played against the *audio*
 * clock rather than the render clock — requestAnimationFrame drifts, and
 * AudioContext.currentTime does not. When the server is not sending audio
 * (WS_SEND_AUDIO=false) we fall back to a performance.now() clock, which is
 * good enough for eyeballing but will drift against host-side playback.
 *
 * Everything here is real and runnable. What it needs on the other end — a
 * server actually sending frames — is not implemented yet; see
 * thozhan/visemes.py.
 */

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const CONFIG = {
  // TODO: read these from a query string so one page can point at a remote host.
  wsUrl: `ws://${location.hostname || '127.0.0.1'}:8765`,
  // TODO: drop a real head here. Ready Player Me exports include the
  // `viseme_*` morph targets this expects; anything else needs
  // MORPH_TARGET_NAMES in thozhan/visemes.py changed to match.
  glbUrl: './assets/avatar.glb',
  reconnectDelayMs: 2000,
  // Audio is scheduled this far ahead of the current time, to absorb jitter in
  // websocket delivery. Raise it if playback crackles; it costs latency 1:1.
  schedulePadMs: 120,
  // How fast weights chase their target. 1.0 is an instant snap and looks
  // twitchy; lower is smoother but smears fast consonants.
  smoothing: 0.35,
};

const ui = {
  dot: document.getElementById('status-dot'),
  status: document.getElementById('status-text'),
  caption: document.getElementById('caption'),
  stats: document.getElementById('stats'),
  enableAudio: document.getElementById('start-audio'),
};

// ---------------------------------------------------------------------------
// Scene
// ---------------------------------------------------------------------------

const canvas = document.getElementById('stage');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x101214);

const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
camera.position.set(0, 1.6, 0.85);

const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 1.6, 0);
controls.enablePan = false;
controls.update();

scene.add(new THREE.HemisphereLight(0xffffff, 0x333344, 1.6));
const key = new THREE.DirectionalLight(0xffffff, 1.4);
key.position.set(1, 2, 2);
scene.add(key);

function resize() {
  const { clientWidth: w, clientHeight: h } = canvas;
  if (canvas.width !== w || canvas.height !== h) {
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
}

// ---------------------------------------------------------------------------
// Avatar
// ---------------------------------------------------------------------------

/** Meshes that carry viseme morph targets, plus their name→index maps. */
const morphTargets = [];
/** Fallback primitive, used when no GLB is present. */
let placeholder = null;

/** Current and target weight per morph target name. */
const weights = new Map();

function registerMorphTargets(root) {
  root.traverse((node) => {
    if (!node.isMesh || !node.morphTargetDictionary) return;
    const hasVisemes = Object.keys(node.morphTargetDictionary).some((n) =>
      n.startsWith('viseme_'),
    );
    if (hasVisemes) morphTargets.push(node);
  });

  if (morphTargets.length === 0) {
    console.warn(
      'GLB loaded but no mesh exposes viseme_* morph targets. Either the ' +
        'avatar is not rigged for visemes, or the naming differs — see ' +
        'MORPH_TARGET_NAMES in thozhan/visemes.py.',
    );
  }
}

function addPlaceholder() {
  // Not an avatar. A box whose scale tracks the non-silence weight, so the
  // websocket → morph-weight path can be verified before a real GLB exists.
  const group = new THREE.Group();
  const head = new THREE.Mesh(
    new THREE.SphereGeometry(0.11, 32, 24),
    new THREE.MeshStandardMaterial({ color: 0x4a5568, roughness: 0.7 }),
  );
  const jaw = new THREE.Mesh(
    new THREE.BoxGeometry(0.07, 0.02, 0.02),
    new THREE.MeshStandardMaterial({ color: 0x1a202c }),
  );
  jaw.position.set(0, -0.045, 0.1);
  group.add(head, jaw);
  group.position.set(0, 1.6, 0);
  scene.add(group);
  placeholder = jaw;
  setStatus(false, 'placeholder mesh — drop a GLB at web/assets/avatar.glb');
}

new GLTFLoader().load(
  CONFIG.glbUrl,
  (gltf) => {
    scene.add(gltf.scene);
    registerMorphTargets(gltf.scene);
  },
  undefined,
  () => addPlaceholder(),
);

// ---------------------------------------------------------------------------
// Playback clock
// ---------------------------------------------------------------------------

let audioCtx = null;
/** Audio-context time at which the current reply's audio starts. */
let replyStartTime = 0;
/** Next free slot in the audio schedule. */
let nextPlayTime = 0;
/** Whether the current reply is driven by the audio clock or the wall clock. */
let audioDriven = false;
/** performance.now() at reply_start, used when audio is not being streamed. */
let replyStartWall = 0;

/** Pending viseme frames for the current reply, ordered by `t`. */
let frames = [];
let frameCursor = 0;

function ensureAudioContext() {
  if (audioCtx) return audioCtx;
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  return audioCtx;
}

/** Seconds elapsed in the current reply, on whichever clock is authoritative. */
function replyElapsed() {
  if (audioDriven && audioCtx) return audioCtx.currentTime - replyStartTime;
  return (performance.now() - replyStartWall) / 1000;
}

/** Decode base64 int16 PCM into a Web Audio buffer. */
function pcmToAudioBuffer(base64, sampleRate) {
  const ctx = ensureAudioContext();
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  const pcm = new Int16Array(bytes.buffer);

  const buffer = ctx.createBuffer(1, pcm.length, sampleRate);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) channel[i] = pcm[i] / 32768;
  return buffer;
}

function scheduleAudio(base64, sampleRate) {
  const ctx = ensureAudioContext();
  if (ctx.state === 'suspended') {
    // Browsers block audio until a gesture. Show the button and keep the
    // visemes running on the wall clock in the meantime.
    ui.enableAudio.hidden = false;
    return;
  }

  const buffer = pcmToAudioBuffer(base64, sampleRate);
  const startAt = Math.max(ctx.currentTime + CONFIG.schedulePadMs / 1000, nextPlayTime);

  if (!audioDriven) {
    // First chunk of the reply: this is what the viseme timeline is anchored to.
    replyStartTime = startAt;
    audioDriven = true;
  }

  const node = ctx.createBufferSource();
  node.buffer = buffer;
  node.connect(ctx.destination);
  node.start(startAt);
  nextPlayTime = startAt + buffer.duration;
}

ui.enableAudio.addEventListener('click', async () => {
  await ensureAudioContext().resume();
  ui.enableAudio.hidden = true;
});

// ---------------------------------------------------------------------------
// Websocket
// ---------------------------------------------------------------------------

function setStatus(connected, text) {
  ui.dot.classList.toggle('connected', connected);
  ui.status.textContent = text;
}

function resetReply(text) {
  frames = [];
  frameCursor = 0;
  audioDriven = false;
  replyStartWall = performance.now();
  nextPlayTime = 0;
  ui.caption.textContent = text || '';
}

function handleMessage(msg) {
  switch (msg.type) {
    case 'reply_start':
      resetReply(msg.text);
      break;

    case 'frames':
      // Frames arrive per audio chunk and are already on a reply-relative
      // timeline, so appending is enough — no re-sorting needed.
      for (const f of msg.frames) frames.push(f);
      ui.stats.textContent = `${frames.length} frames buffered`;
      break;

    case 'audio':
      scheduleAudio(msg.pcm, msg.sample_rate);
      break;

    case 'reply_end':
      break;

    default:
      console.warn('unknown message type', msg.type);
  }
}

function connect() {
  const socket = new WebSocket(CONFIG.wsUrl);

  socket.addEventListener('open', () => setStatus(true, `connected ${CONFIG.wsUrl}`));
  socket.addEventListener('message', (event) => {
    try {
      handleMessage(JSON.parse(event.data));
    } catch (err) {
      console.error('bad message', err);
    }
  });
  socket.addEventListener('close', () => {
    setStatus(false, 'disconnected — retrying');
    setTimeout(connect, CONFIG.reconnectDelayMs);
  });
  socket.addEventListener('error', () => socket.close());
}

connect();

// ---------------------------------------------------------------------------
// Render loop
// ---------------------------------------------------------------------------

/** Target weight per morph target name, chased by `applyWeights`. */
let targets = new Map();

/** Advance to the frame covering `t`, and set it as the weight target. */
function advanceFrames(t) {
  let applied = null;
  while (frameCursor < frames.length && frames[frameCursor].t <= t) {
    applied = frames[frameCursor];
    frameCursor++;
  }
  if (!applied) return;

  // Frames omit zero weights to stay small, so anything the frame does not
  // mention has to be explicitly driven back to zero.
  const next = new Map();
  for (const [name, w] of Object.entries(applied.w)) next.set(name, w);
  for (const name of weights.keys()) if (!next.has(name)) next.set(name, 0);
  targets = next;
}

function applyWeights() {
  const k = CONFIG.smoothing;

  for (const [name, target] of targets) {
    const current = weights.get(name) ?? 0;
    const value = current + (target - current) * k;
    weights.set(name, value);
  }

  for (const mesh of morphTargets) {
    for (const [name, value] of weights) {
      const idx = mesh.morphTargetDictionary[name];
      if (idx !== undefined) mesh.morphTargetInfluences[idx] = value;
    }
  }

  if (placeholder) {
    const openness = 1 - (weights.get('viseme_sil') ?? 1);
    placeholder.scale.y = 1 + openness * 4;
  }
}

function tick() {
  requestAnimationFrame(tick);
  resize();
  if (frames.length) advanceFrames(replyElapsed());
  applyWeights();
  controls.update();
  renderer.render(scene, camera);
}

tick();
