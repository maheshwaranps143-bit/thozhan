/**
 * Thozhan avatar viewer.
 *
 * Loads a GLB head, connects to the Python pipeline's websocket, and drives the
 * face from two independent sources:
 *
 *   1. Speech — viseme or ARKit blendshape weights streamed from the pipeline,
 *      played against the audio clock.
 *   2. Life — blinking, saccades, breathing, head motion and micro-expressions,
 *      generated here, procedurally, all the time.
 *
 * The second one matters more than it sounds. A face that only moves its mouth
 * reads as a corpse being puppeted, and no amount of lip-sync accuracy fixes
 * that. Blinks and saccades are cheap and do more for perceived quality than
 * anything upstream of them.
 *
 * The two layers combine by per-shape maximum rather than sum, so a smile and
 * an open jaw coexist instead of cancelling or clipping.
 *
 * Clocking: viseme frames carry timestamps relative to the start of a reply, and
 * they only look right played against the *audio* clock. requestAnimationFrame
 * drifts; AudioContext.currentTime does not. When the server sends no audio we
 * fall back to performance.now(), which is fine for eyeballing and will drift
 * against host-side playback.
 *
 * Everything here is real and runnable. The server that feeds it is not — see
 * thozhan/visemes.py.
 */

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const CONFIG = {
  // TODO: read these from a query string so one page can point at a remote host.
  wsUrl: `ws://${location.hostname || '127.0.0.1'}:8765`,
  // TODO: drop a real head here. Ready Player Me exports include both the
  // `viseme_*` and ARKit `mouthOpen`-style morph targets this expects.
  glbUrl: './assets/avatar.glb',
  reconnectDelayMs: 2000,
  // Audio is scheduled this far ahead to absorb websocket jitter. Raise it if
  // playback crackles; it costs latency 1:1.
  schedulePadMs: 120,
  // Speech weights chase their target at this rate. Asymmetric: mouths open
  // faster than they close, and a symmetric filter either mushes stops or makes
  // the jaw chatter.
  attack: 0.55,
  release: 0.28,
};

const IDLE = {
  // Humans blink 15-20 times a minute at rest, more when talking.
  blinkIntervalMs: [2200, 6500],
  blinkDurationMs: 110,
  doubleBlinkChance: 0.15,
  // Saccades: the eyes never hold perfectly still.
  saccadeIntervalMs: [420, 2400],
  saccadeAmplitude: 0.32,
  saccadeDurationMs: 60,
  // Breathing, as a slow vertical drift.
  breathPeriodMs: 4200,
  breathAmplitude: 0.004,
  // Head sway: three incommensurate sines per axis, so it never visibly loops.
  headSwayAmplitude: 0.035,
  // Brow micro-movement while speaking.
  browActivity: 0.12,
};

const EMOTIONS = {
  // Overlaid on top of speech. Kept subtle — a permanent grin is worse than a
  // neutral face.
  neutral: {},
  happy: { mouthSmileLeft: 0.35, mouthSmileRight: 0.35, cheekSquintLeft: 0.2, cheekSquintRight: 0.2 },
  thinking: { browInnerUp: 0.3, eyeSquintLeft: 0.15, eyeSquintRight: 0.15, mouthPucker: 0.1 },
  concerned: { browInnerUp: 0.45, browDownLeft: 0.2, browDownRight: 0.2, mouthFrownLeft: 0.2, mouthFrownRight: 0.2 },
  surprised: { browOuterUpLeft: 0.5, browOuterUpRight: 0.5, browInnerUp: 0.4, eyeWideLeft: 0.35, eyeWideRight: 0.35 },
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

/** Meshes carrying morph targets we can drive. */
const morphMeshes = [];
/** The node we apply head motion and breathing to. */
let headRoot = null;
/** Fallback primitive, used when no GLB is present. */
let placeholder = null;

/** Speech-driven weights, by morph target name. */
const speechWeights = new Map();
/** Target the speech layer is chasing. */
let speechTargets = new Map();
/** Procedural life layer, rebuilt every frame. */
const idleWeights = new Map();

function registerMorphTargets(root) {
  root.traverse((node) => {
    if (!node.isMesh || !node.morphTargetDictionary) return;
    morphMeshes.push(node);
    if (!headRoot) headRoot = node.parent || node;
  });

  const names = new Set();
  for (const mesh of morphMeshes) {
    for (const name of Object.keys(mesh.morphTargetDictionary)) names.add(name);
  }

  const hasVisemes = [...names].some((n) => n.startsWith('viseme_'));
  const hasArkit = names.has('jawOpen') || names.has('eyeBlinkLeft');

  if (!hasVisemes && !hasArkit) {
    console.warn(
      `GLB has ${names.size} morph targets but none look like visemes or ARKit ` +
        'blendshapes. Either the avatar is not rigged for speech, or the naming ' +
        'differs — see MORPH_TARGET_NAMES in thozhan/visemes.py and ' +
        'ARKIT_BLENDSHAPES in thozhan/blendshapes.py.',
    );
  }
  console.info(`morph targets: ${names.size} (visemes=${hasVisemes}, arkit=${hasArkit})`);
}

function addPlaceholder() {
  // Not an avatar. A sphere with a box for a jaw, so the whole path from
  // websocket to morph weight can be verified before a real GLB exists.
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

  const eyeGeometry = new THREE.SphereGeometry(0.014, 16, 12);
  const eyeMaterial = new THREE.MeshStandardMaterial({ color: 0xf0f0f0 });
  const eyeLeft = new THREE.Mesh(eyeGeometry, eyeMaterial);
  const eyeRight = new THREE.Mesh(eyeGeometry, eyeMaterial);
  eyeLeft.position.set(-0.035, 0.02, 0.098);
  eyeRight.position.set(0.035, 0.02, 0.098);

  group.add(head, jaw, eyeLeft, eyeRight);
  group.position.set(0, 1.6, 0);
  scene.add(group);

  headRoot = group;
  placeholder = { jaw, eyeLeft, eyeRight, baseY: group.position.y };
  console.info('no GLB found; using placeholder mesh');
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
let replyStartTime = 0;
let nextPlayTime = 0;
let audioDriven = false;
let replyStartWall = 0;
let speaking = false;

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
    // Browsers block audio until a gesture. Show the button and keep visemes
    // running on the wall clock meanwhile.
    ui.enableAudio.hidden = false;
    return;
  }

  const buffer = pcmToAudioBuffer(base64, sampleRate);
  const startAt = Math.max(ctx.currentTime + CONFIG.schedulePadMs / 1000, nextPlayTime);

  if (!audioDriven) {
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
// Procedural life
// ---------------------------------------------------------------------------

const life = {
  nextBlinkAt: 0,
  blinkStartedAt: -1,
  pendingDoubleBlink: false,
  nextSaccadeAt: 0,
  saccadeFrom: { x: 0, y: 0 },
  saccadeTo: { x: 0, y: 0 },
  saccadeStartedAt: -1,
  gaze: { x: 0, y: 0 },
  emotion: 'neutral',
  emotionWeight: 0,
};

function randomBetween([low, high]) {
  return low + Math.random() * (high - low);
}

/** Schedule the next blink. Faster while speaking — people blink more when talking. */
function scheduleBlink(now) {
  const [low, high] = IDLE.blinkIntervalMs;
  const scale = speaking ? 0.7 : 1.0;
  life.nextBlinkAt = now + randomBetween([low * scale, high * scale]);
}

function scheduleSaccade(now) {
  life.nextSaccadeAt = now + randomBetween(IDLE.saccadeIntervalMs);
}

/** Blink amount in [0,1] — 0 open, 1 shut. Asymmetric: shuts fast, opens slower. */
function blinkAmount(now) {
  if (life.blinkStartedAt < 0) return 0;
  const elapsed = now - life.blinkStartedAt;
  const duration = IDLE.blinkDurationMs;

  if (elapsed >= duration) {
    life.blinkStartedAt = -1;
    if (life.pendingDoubleBlink) {
      life.pendingDoubleBlink = false;
      life.blinkStartedAt = now + 40;
    }
    return 0;
  }
  if (elapsed < 0) return 0;

  const phase = elapsed / duration;
  // Close over the first 35%, open over the remaining 65%.
  return phase < 0.35 ? phase / 0.35 : 1 - (phase - 0.35) / 0.65;
}

function updateGaze(now) {
  if (now >= life.nextSaccadeAt && life.saccadeStartedAt < 0) {
    life.saccadeFrom = { ...life.gaze };
    life.saccadeTo = {
      x: (Math.random() * 2 - 1) * IDLE.saccadeAmplitude,
      y: (Math.random() * 2 - 1) * IDLE.saccadeAmplitude * 0.5,
    };
    life.saccadeStartedAt = now;
    scheduleSaccade(now);
  }

  if (life.saccadeStartedAt >= 0) {
    const phase = (now - life.saccadeStartedAt) / IDLE.saccadeDurationMs;
    if (phase >= 1) {
      life.gaze = { ...life.saccadeTo };
      life.saccadeStartedAt = -1;
    } else {
      // Saccades are ballistic — near-linear, not eased.
      life.gaze = {
        x: life.saccadeFrom.x + (life.saccadeTo.x - life.saccadeFrom.x) * phase,
        y: life.saccadeFrom.y + (life.saccadeTo.y - life.saccadeFrom.y) * phase,
      };
    }
  }
}

/** Rebuild the idle layer for this frame. */
function updateIdle(now) {
  idleWeights.clear();

  if (now >= life.nextBlinkAt && life.blinkStartedAt < 0) {
    life.blinkStartedAt = now;
    life.pendingDoubleBlink = Math.random() < IDLE.doubleBlinkChance;
    scheduleBlink(now);
  }

  const blink = blinkAmount(now);
  if (blink > 0) {
    idleWeights.set('eyeBlinkLeft', blink);
    idleWeights.set('eyeBlinkRight', blink);
  }

  updateGaze(now);
  const { x, y } = life.gaze;
  if (x > 0) {
    idleWeights.set('eyeLookOutLeft', x);
    idleWeights.set('eyeLookInRight', x);
  } else if (x < 0) {
    idleWeights.set('eyeLookInLeft', -x);
    idleWeights.set('eyeLookOutRight', -x);
  }
  if (y > 0) {
    idleWeights.set('eyeLookUpLeft', y);
    idleWeights.set('eyeLookUpRight', y);
  } else if (y < 0) {
    idleWeights.set('eyeLookDownLeft', -y);
    idleWeights.set('eyeLookDownRight', -y);
  }

  // Brow micro-movement while speaking. Real speech carries brow motion on
  // stressed syllables; without it the upper face is dead.
  if (speaking) {
    const brow = (Math.sin(now / 640) * 0.5 + 0.5) * IDLE.browActivity;
    idleWeights.set('browInnerUp', brow);
  }

  // Emotion overlay, eased in and out.
  const emotion = EMOTIONS[life.emotion] || EMOTIONS.neutral;
  const targetWeight = life.emotion === 'neutral' ? 0 : 1;
  life.emotionWeight += (targetWeight - life.emotionWeight) * 0.04;
  if (life.emotionWeight > 0.01) {
    for (const [name, value] of Object.entries(emotion)) {
      idleWeights.set(name, Math.max(idleWeights.get(name) ?? 0, value * life.emotionWeight));
    }
  }
}

/** Head sway and breathing, applied to the transform rather than morph targets. */
function updateBody(now) {
  if (!headRoot) return;

  const t = now / 1000;
  // Three incommensurate frequencies per axis, so the motion never visibly loops.
  const yaw = (Math.sin(t * 0.31) + Math.sin(t * 0.53) * 0.6 + Math.sin(t * 0.87) * 0.3) / 1.9;
  const pitch = (Math.sin(t * 0.27 + 1.7) + Math.sin(t * 0.61 + 0.4) * 0.5) / 1.5;
  const roll = Math.sin(t * 0.19 + 2.9);

  headRoot.rotation.y = yaw * IDLE.headSwayAmplitude;
  headRoot.rotation.x = pitch * IDLE.headSwayAmplitude * 0.6;
  headRoot.rotation.z = roll * IDLE.headSwayAmplitude * 0.35;

  const baseY = placeholder ? placeholder.baseY : (headRoot.userData.baseY ??= headRoot.position.y);
  headRoot.position.y = baseY + Math.sin((now / IDLE.breathPeriodMs) * Math.PI * 2) * IDLE.breathAmplitude;
}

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
  speaking = true;
  ui.caption.textContent = text || '';
}

function endReply() {
  speaking = false;
  speechTargets = new Map();
}

function handleMessage(msg) {
  switch (msg.type) {
    case 'reply_start':
      resetReply(msg.text);
      life.emotion = 'thinking';
      break;

    case 'frames':
      // Frames arrive per audio chunk on a reply-relative timeline, so
      // appending is enough — no re-sorting needed.
      for (const f of msg.frames) frames.push(f);
      ui.stats.textContent = `${frames.length} frames buffered`;
      break;

    case 'audio':
      scheduleAudio(msg.pcm, msg.sample_rate);
      break;

    case 'emotion':
      life.emotion = msg.emotion in EMOTIONS ? msg.emotion : 'neutral';
      break;

    case 'reply_cancelled':
      endReply();
      ui.caption.textContent = '';
      // Stop scheduled audio by rebuilding the context — individual sources
      // cannot be un-scheduled once started.
      if (audioCtx) {
        audioCtx.close();
        audioCtx = null;
        nextPlayTime = 0;
      }
      break;

    case 'reply_end':
      endReply();
      life.emotion = 'neutral';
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
    endReply();
    setTimeout(connect, CONFIG.reconnectDelayMs);
  });
  socket.addEventListener('error', () => socket.close());
}

connect();

// ---------------------------------------------------------------------------
// Render loop
// ---------------------------------------------------------------------------

/** Advance to the frame covering `t` and set it as the speech target. */
function advanceFrames(t) {
  let applied = null;
  while (frameCursor < frames.length && frames[frameCursor].t <= t) {
    applied = frames[frameCursor];
    frameCursor++;
  }
  if (!applied) return;

  // Frames omit zero weights to stay small, so anything not mentioned has to be
  // explicitly driven back to zero.
  const next = new Map();
  for (const [name, w] of Object.entries(applied.w)) next.set(name, w);
  for (const name of speechWeights.keys()) if (!next.has(name)) next.set(name, 0);
  speechTargets = next;
}

function applyWeights() {
  // Speech layer: asymmetric chase towards the target.
  for (const [name, target] of speechTargets) {
    const current = speechWeights.get(name) ?? 0;
    const rate = target > current ? CONFIG.attack : CONFIG.release;
    speechWeights.set(name, current + (target - current) * rate);
  }

  // Combine by per-shape maximum. Summing would let a smile plus an open jaw
  // clip past 1.0 and tear the mesh.
  const combined = new Map(idleWeights);
  for (const [name, value] of speechWeights) {
    combined.set(name, Math.max(combined.get(name) ?? 0, value));
  }

  for (const mesh of morphMeshes) {
    for (const [name, value] of combined) {
      const idx = mesh.morphTargetDictionary[name];
      if (idx !== undefined) mesh.morphTargetInfluences[idx] = Math.min(1, value);
    }
  }

  if (placeholder) {
    const openness = Math.max(
      combined.get('jawOpen') ?? 0,
      1 - (speechWeights.get('viseme_sil') ?? 1),
    );
    placeholder.jaw.scale.y = 1 + Math.max(0, openness) * 4;

    const blink = 1 - (combined.get('eyeBlinkLeft') ?? 0);
    placeholder.eyeLeft.scale.y = Math.max(0.05, blink);
    placeholder.eyeRight.scale.y = Math.max(0.05, blink);
    placeholder.eyeLeft.position.x = -0.035 + life.gaze.x * 0.008;
    placeholder.eyeRight.position.x = 0.035 + life.gaze.x * 0.008;
  }
}

function tick() {
  requestAnimationFrame(tick);
  const now = performance.now();

  resize();
  if (frames.length) advanceFrames(replyElapsed());
  updateIdle(now);
  updateBody(now);
  applyWeights();
  controls.update();
  renderer.render(scene, camera);
}

scheduleBlink(performance.now());
scheduleSaccade(performance.now());
tick();
