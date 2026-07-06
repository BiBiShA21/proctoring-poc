# Edge Proctor — Real-Time Client-Side Proctoring POC

A lightweight, fully **browser-side** proctoring proof-of-concept. All computer-vision
inference (face detection, landmark tracking, gaze estimation) runs locally in the
user's browser via **MediaPipe Tasks Vision (WASM/GPU)** — no video frame is ever
uploaded to a server, which keeps latency low and avoids any server-side compute or
privacy/compliance overhead.

**[Live demo GIF / screenshot here]**

## Why MediaPipe over raw OpenCV.js

MediaPipe's `FaceLandmarker` task gives us, in a single model pass, everything both
requirements need:

- Per-frame list of all detected faces → trivially solves **multi-face detection**.
- 478 3D face landmarks + a facial transformation matrix (head pose) per face.
- 52 ARKit-style blendshape scores per face, including `eyeLookInLeft`,
  `eyeLookOutLeft`, `eyeLookUpLeft`, `eyeLookDownLeft` (and the `Right` equivalents) →
  used for **gaze estimation**.

This avoids hand-rolling a Haar-cascade + separate eye-tracking pipeline in OpenCV,
and runs comfortably at 20-30+ fps on a laptop CPU (faster with GPU delegate), which
matters for a "real-time" requirement.

## How the two features work

### 1. Multiple face detection
`faceLandmarker.detectForVideo()` returns `faceLandmarks: [...]`, one entry per
detected face. If `length > 1` for **5 consecutive frames** (a small debounce window
to avoid flicker on a partial second face at the frame edge), we raise a
"Multiple faces detected" alert, draw a red box around each face, log the event, and
deduct points from the on-screen integrity score.

### 2. Gaze tracking ("looking away" for 5+ continuous seconds)
Gaze is estimated by combining two signals from the model output, since either one
alone is fragile:

- **Head pose (yaw/pitch)** — derived from the face's `facialTransformationMatrix`.
  The third column of the rotation matrix is the face's forward-facing axis in camera
  space; its horizontal/vertical deviation gives yaw/pitch in degrees.
- **Eye-gaze blendshapes** — `eyeLookIn/Out/Up/Down` scores capture the eyes moving
  independently of head rotation (e.g. glancing at a second screen without turning
  the head).

If either signal crosses its threshold (default: 20° yaw, 16° pitch, or an eye-gaze
score of 0.45), the current frame is flagged "away." A continuous timer accumulates
while the person stays away; once it crosses the configurable threshold (default
**5 seconds**, adjustable live via the slider in the UI), an alert fires, the event
is logged, and integrity score is deducted. The timer resets the instant the person
looks back at the screen.

A bonus signal (`no face detected` for 4+ seconds) is included as it's a very common
real proctoring requirement — flags a candidate who has left the frame entirely.

## Architecture

```
proctoring-poc/
├── index.html      # UI shell — video stage, HUD overlays, sidebar (score/timeline/log)
├── style.css       # Design tokens (console/monitoring aesthetic)
├── script.js       # All logic: model loading, detection loop, alerting, scoring
└── README.md
```

No build step, no bundler, no backend. `script.js` is a native ES module that
imports MediaPipe Tasks Vision directly from a CDN. This was a deliberate choice
for a POC — it keeps the reviewer's setup to "clone + open in browser," and the
same detection logic ports directly into a React component (see below) once this
is integrated into a real product.

## Running it

Because the page uses camera access and ES modules, open it via a local static
server rather than `file://`:

```bash
git clone <this-repo-url>
cd proctoring-poc

# any static server works, e.g.:
npx serve .
# or
python3 -m http.server 8080
```

Then open `http://localhost:8080` (or whatever port your server prints), allow
camera access, and click **Start Session**. The model (~a few MB, cached by the
browser after first load) downloads from Google's CDN on page load.

## Porting to React

The detection logic in `script.js` is intentionally framework-agnostic (plain DOM +
`requestAnimationFrame` loop) so it drops into a `useEffect` + `<video>`/`<canvas>`
ref pair with minimal changes:

```jsx
useEffect(() => {
  let raf;
  async function run() {
    const result = faceLandmarker.detectForVideo(videoRef.current, performance.now());
    // ...same handleMultiFace / handleGaze logic...
    raf = requestAnimationFrame(run);
  }
  run();
  return () => cancelAnimationFrame(raf);
}, []);
```

For a production integration I'd move the alert/scoring logic into a small state
reducer (or a hook like `useProctoringSession()`) so the UI and detection logic are
cleanly separated, and expose violation events via a callback prop so the host app
(e.g. an exam platform) can persist them server-side for audit purposes without ever
sending video itself.

## Known limitations (POC scope)

- Head-pose angles are approximated from the transformation matrix rather than a
  fully calibrated camera model — accurate enough to detect "looking away" but not
  precise gaze-point-on-screen tracking.
- No liveness/spoof detection (e.g. photo held up to camera) — out of scope for this
  task but a natural next step (blink-rate / texture analysis).
- No audio monitoring (voice detection for a second person in the room).
- Integrity score weights (-5 gaze, -8 no-face, -10 multi-face) are illustrative
  defaults for the demo, not a calibrated scoring model.
- Tested in Chrome/Edge (Chromium). Camera + WASM/GPU delegate support in Safari can
  vary by version.

## Tech stack

- `@mediapipe/tasks-vision` (FaceLandmarker, GPU delegate) — all inference
- Vanilla JS (ES modules), HTML, CSS — UI shell, no framework/build step required
- Zero backend, zero external API calls beyond the one-time CDN model download
