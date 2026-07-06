// =============================================================
// Edge Proctor — Real-Time Client-Side Proctoring POC
// All inference runs in-browser via MediaPipe Tasks Vision (WASM/GPU).
// No frame is ever sent to a server.
// =============================================================

import {
  FaceLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

// ---------- Config ----------
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const WASM_BASE =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

const YAW_AWAY_DEG = 20; // head-turn angle beyond which we count as "away"
const PITCH_AWAY_DEG = 16; // head-tilt (up/down) angle beyond which we count as "away"
const EYE_GAZE_AWAY_SCORE = 0.45; // blendshape-derived eye deviation score threshold
const MULTI_FACE_CONFIRM_FRAMES = 5; // consecutive frames before flagging multi-face (debounce)
const NO_FACE_ALERT_SECONDS = 4; // continuous no-face before flagging

// ---------- DOM ----------
const video = document.getElementById("webcam");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const modelStatus = document.getElementById("modelStatus");
const modelStatusText = document.getElementById("modelStatusText");
const brandDot = document.getElementById("brandDot");
const faceCountEl = document.getElementById("faceCount");
const gazeStateEl = document.getElementById("gazeState");
const alertBanner = document.getElementById("alertBanner");
const alertBannerText = document.getElementById("alertBannerText");
const integrityScoreEl = document.getElementById("integrityScore");
const eventLogEl = document.getElementById("eventLog");
const timelineCanvas = document.getElementById("timeline");
const tctx = timelineCanvas.getContext("2d");
const gazeThresholdInput = document.getElementById("gazeThreshold");
const gazeThresholdVal = document.getElementById("gazeThresholdVal");

// ---------- State ----------
let faceLandmarker = null;
let running = false;
let rafId = null;
let stream = null;

let gazeAwaySince = null; // timestamp when "away" streak started
let gazeAlertFired = false; // prevents re-firing every frame while still away
let noFaceSince = null;
let noFaceAlertFired = false;
let multiFaceStreak = 0;
let multiFaceAlertActive = false;

let integrityScore = 100;
let timelineSamples = []; // rolling buffer of {status} for the strip chart
const TIMELINE_MAX_SAMPLES = 120; // ~ last 36s at 300ms/sample
let lastTimelineSampleAt = 0;

let gazeAwaySecondsThreshold = parseInt(gazeThresholdInput.value, 10);

// =============================================================
// Setup
// =============================================================

async function initModel() {
  setModelStatus("loading", "Loading model…");
  const filesetResolver = await FilesetResolver.forVisionTasks(WASM_BASE);
  faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
    baseOptions: {
      modelAssetPath: MODEL_URL,
      delegate: "GPU",
    },
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
    runningMode: "VIDEO",
    numFaces: 5,
  });
  setModelStatus("ready", "Model ready");
}

function setModelStatus(state, text) {
  modelStatus.classList.remove("ready", "error");
  if (state === "ready") modelStatus.classList.add("ready");
  if (state === "error") modelStatus.classList.add("error");
  modelStatusText.textContent = text;
}

async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 960, height: 600, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise((resolve) => (video.onloadedmetadata = resolve));
  video.play();
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
}

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  video.srcObject = null;
}

// =============================================================
// Main detection loop
// =============================================================

function detectLoop() {
  if (!running) return;

  const now = performance.now();
  const result = faceLandmarker.detectForVideo(video, now);

  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const numFaces = result.faceLandmarks ? result.faceLandmarks.length : 0;
  faceCountEl.textContent = String(numFaces);
  faceCountEl.className = "hud-value" + (numFaces > 1 ? " bad" : "");

  handleMultiFace(numFaces);
  handleNoFace(numFaces);

  if (numFaces >= 1) {
    drawFaceBoxes(result.faceLandmarks);
    // Gaze/head-pose is evaluated on the primary (first) detected face.
    const gazeOffset = computeGazeOffset(result, 0);
    handleGaze(gazeOffset);
  } else {
    gazeStateEl.textContent = "–";
    gazeStateEl.className = "hud-value";
  }

  sampleTimeline(now);

  rafId = requestAnimationFrame(detectLoop);
}

// =============================================================
// Multi-face detection
// =============================================================

function handleMultiFace(numFaces) {
  if (numFaces > 1) {
    multiFaceStreak++;
    if (multiFaceStreak >= MULTI_FACE_CONFIRM_FRAMES && !multiFaceAlertActive) {
      multiFaceAlertActive = true;
      fireAlert("bad", `⚠ Multiple faces detected (${numFaces})`);
      logEvent("bad", `Multiple faces detected in frame (count: ${numFaces})`);
      deductIntegrity(10);
    }
  } else {
    multiFaceStreak = 0;
    if (multiFaceAlertActive) {
      multiFaceAlertActive = false;
      clearAlertSoon();
    }
  }
}

// =============================================================
// No-face / candidate-absent detection (bonus signal)
// =============================================================

function handleNoFace(numFaces) {
  if (numFaces === 0) {
    if (noFaceSince === null) noFaceSince = performance.now();
    const elapsed = (performance.now() - noFaceSince) / 1000;
    if (elapsed >= NO_FACE_ALERT_SECONDS && !noFaceAlertFired) {
      noFaceAlertFired = true;
      fireAlert("bad", "⚠ No face detected");
      logEvent("bad", `Candidate left frame for ${elapsed.toFixed(1)}s`);
      deductIntegrity(8);
    }
  } else {
    noFaceSince = null;
    noFaceAlertFired = false;
  }
}

// =============================================================
// Gaze / head-pose tracking
// =============================================================

// Returns a normalized "away-ness" score plus raw angles, using:
//  (a) head-pose yaw/pitch from the facial transformation matrix, and
//  (b) eye-gaze blendshapes (eyeLookIn/Out/Up/Down), which capture the
//      eyes moving independently of head rotation.
// Combining both is more robust than head pose alone (a user can turn
// their eyes off-screen without turning their head).
function computeGazeOffset(result, faceIndex) {
  let yawDeg = 0;
  let pitchDeg = 0;

  const matrices = result.facialTransformationMatrixes;
  if (matrices && matrices[faceIndex]) {
    const m = matrices[faceIndex].data; // 4x4 column-major
    // Third column = face's local forward (Z) axis expressed in camera space.
    const fx = m[8];
    const fy = m[9];
    const fz = m[10];
    yawDeg = (Math.atan2(fx, Math.abs(fz)) * 180) / Math.PI;
    pitchDeg = (Math.atan2(fy, Math.abs(fz)) * 180) / Math.PI;
  }

  let eyeGazeScore = 0;
  const blendshapesList = result.faceBlendshapes;
  if (blendshapesList && blendshapesList[faceIndex]) {
    const categories = blendshapesList[faceIndex].categories;
    const get = (name) =>
      categories.find((c) => c.categoryName === name)?.score || 0;

    const outward =
      Math.max(get("eyeLookOutLeft"), get("eyeLookOutRight")) +
      Math.max(get("eyeLookInLeft"), get("eyeLookInRight"));
    const vertical =
      Math.max(get("eyeLookUpLeft"), get("eyeLookUpRight")) +
      Math.max(get("eyeLookDownLeft"), get("eyeLookDownRight"));

    eyeGazeScore = Math.max(outward, vertical) / 2;
  }

  const isAway =
    Math.abs(yawDeg) > YAW_AWAY_DEG ||
    Math.abs(pitchDeg) > PITCH_AWAY_DEG ||
    eyeGazeScore > EYE_GAZE_AWAY_SCORE;

  return { yawDeg, pitchDeg, eyeGazeScore, isAway };
}

function handleGaze(gazeOffset) {
  const now = performance.now();

  if (gazeOffset.isAway) {
    if (gazeAwaySince === null) gazeAwaySince = now;
    const elapsed = (now - gazeAwaySince) / 1000;

    gazeStateEl.textContent = `Away ${elapsed.toFixed(1)}s`;
    gazeStateEl.className =
      "hud-value " + (elapsed >= gazeAwaySecondsThreshold ? "bad" : "warn");

    if (elapsed >= gazeAwaySecondsThreshold && !gazeAlertFired) {
      gazeAlertFired = true;
      fireAlert("warn", `⚠ Looking away for ${elapsed.toFixed(0)}s+`);
      logEvent(
        "warn",
        `Gaze away from screen for ${elapsed.toFixed(1)}s (yaw ${gazeOffset.yawDeg.toFixed(
          0
        )}°, pitch ${gazeOffset.pitchDeg.toFixed(0)}°)`
      );
      deductIntegrity(5);
    }
  } else {
    if (gazeAlertFired) clearAlertSoon();
    gazeAwaySince = null;
    gazeAlertFired = false;
    gazeStateEl.textContent = "Focused";
    gazeStateEl.className = "hud-value";
  }
}

// =============================================================
// Overlay drawing (face bounding boxes)
// =============================================================

function drawFaceBoxes(faceLandmarksList) {
  faceLandmarksList.forEach((landmarks) => {
    let minX = 1, minY = 1, maxX = 0, maxY = 0;
    for (const p of landmarks) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
    const x = minX * overlay.width;
    const y = minY * overlay.height;
    const w = (maxX - minX) * overlay.width;
    const h = (maxY - minY) * overlay.height;

    ctx.strokeStyle =
      faceLandmarksList.length > 1
        ? "rgba(245,84,77,0.9)"
        : "rgba(51,214,166,0.9)";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
  });
}

// =============================================================
// Alerts / logs / scoring / timeline
// =============================================================

let alertClearTimer = null;

function fireAlert(level, text) {
  alertBannerText.textContent = text;
  alertBanner.style.background = level === "bad" ? "var(--bad)" : "var(--warn)";
  alertBanner.classList.add("show");
  if (alertClearTimer) clearTimeout(alertClearTimer);
  alertClearTimer = setTimeout(() => alertBanner.classList.remove("show"), 3000);
}

function clearAlertSoon() {
  if (alertClearTimer) clearTimeout(alertClearTimer);
  alertClearTimer = setTimeout(() => alertBanner.classList.remove("show"), 400);
}

function logEvent(level, text) {
  const empty = eventLogEl.querySelector(".event-empty");
  if (empty) empty.remove();

  const item = document.createElement("div");
  item.className = "event-item " + level;
  const time = new Date().toLocaleTimeString();
  item.innerHTML = `<span class="event-time">${time}</span>${escapeHtml(text)}`;
  eventLogEl.prepend(item);

  // cap log length
  const items = eventLogEl.querySelectorAll(".event-item");
  if (items.length > 100) items[items.length - 1].remove();
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

function deductIntegrity(points) {
  integrityScore = Math.max(0, integrityScore - points);
  integrityScoreEl.textContent = String(integrityScore);
  integrityScoreEl.className =
    "integrity-number " +
    (integrityScore < 50 ? "bad" : integrityScore < 80 ? "warn" : "");
}

function sampleTimeline(now) {
  if (now - lastTimelineSampleAt < 300) return;
  lastTimelineSampleAt = now;

  let status = "ok";
  if (multiFaceAlertActive) status = "bad";
  else if (gazeAlertFired || (gazeAwaySince !== null)) status = "warn";

  timelineSamples.push(status);
  if (timelineSamples.length > TIMELINE_MAX_SAMPLES) timelineSamples.shift();
  drawTimeline();
}

function drawTimeline() {
  const w = timelineCanvas.width = timelineCanvas.clientWidth;
  const h = timelineCanvas.height;
  tctx.clearRect(0, 0, w, h);

  const barW = w / TIMELINE_MAX_SAMPLES;
  const colors = { ok: "#33D6A6", warn: "#F5B95A", bad: "#F5544D" };

  timelineSamples.forEach((status, i) => {
    const x = w - (timelineSamples.length - i) * barW;
    tctx.fillStyle = colors[status];
    tctx.globalAlpha = 0.85;
    tctx.fillRect(x, 8, Math.max(barW - 1, 1), h - 16);
  });
  tctx.globalAlpha = 1;
}

// =============================================================
// Controls
// =============================================================

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  try {
    if (!faceLandmarker) await initModel();
    await startCamera();

    running = true;
    brandDot.classList.add("live");
    stopBtn.disabled = false;
    integrityScore = 100;
    integrityScoreEl.textContent = "100";
    integrityScoreEl.className = "integrity-number";
    eventLogEl.innerHTML = '<p class="event-empty">Session started. Monitoring…</p>';
    logEvent("ok", "Session started");
    detectLoop();
  } catch (err) {
    console.error(err);
    setModelStatus("error", "Camera/model error — see console");
    startBtn.disabled = false;
  }
});

stopBtn.addEventListener("click", () => {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  stopCamera();
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  brandDot.classList.remove("live");
  stopBtn.disabled = true;
  startBtn.disabled = false;
  logEvent("ok", "Session stopped");
  faceCountEl.textContent = "–";
  gazeStateEl.textContent = "–";
});

gazeThresholdInput.addEventListener("input", () => {
  gazeAwaySecondsThreshold = parseInt(gazeThresholdInput.value, 10);
  gazeThresholdVal.textContent = `${gazeAwaySecondsThreshold}s`;
});

// Kick off model download in the background as soon as the page loads
// so the first "Start Session" click has minimal delay.
initModel().catch((err) => {
  console.error(err);
  setModelStatus("error", "Failed to load model — check connection");
});
