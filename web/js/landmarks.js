// Landmark sözleşmesinin tarayıcı (JS) karşılığı.
//
// Python referansı: src/preprocessing/schema.py ve normalize.py.
// Bu dosya DOM ve MediaPipe'a bağımlı değildir; Node ile test edilir
// (tests/js/landmarks.test.mjs) ve tests/fixtures/landmark_sample.json
// üzerinde Python ile aynı sayıları üretmek zorundadır.

// Sabitlenmiş 13 üst gövde poz noktası (MediaPipe PoseLandmarker indeksleri).
export const POSE_INDICES = Object.freeze([0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24]);
export const MEDIAPIPE_POSE_COUNT = 33;
export const NUM_POSE = POSE_INDICES.length; // 13
export const NUM_HAND = 21;
export const NUM_LANDMARKS = NUM_POSE + 2 * NUM_HAND; // 55
export const LEFT_SHOULDER = 5;
export const RIGHT_SHOULDER = 6;
export const MIN_SHOULDER_WIDTH = 1e-6;

const toXyz = (points) => points.map((p) => [p.x, p.y, p.z]);

// PoseLandmarkerResult içindeki ilk pozdan 13 noktalık alt kümeyi seçer.
export function poseResultToPoints(poseResult) {
  const poses = (poseResult && poseResult.landmarks) || [];
  if (poses.length === 0 || poses[0].length !== MEDIAPIPE_POSE_COUNT) return null;
  const full = poses[0];
  return POSE_INDICES.map((i) => [full[i].x, full[i].y, full[i].z]);
}

// HandLandmarkerResult'ı anatomik (sol, sağ) ellere ayırır.
// MediaPipe girdiyi aynalanmış (selfie) kabul eder; biz HAM kareyi verdiğimiz
// için etiketler her zaman yer değiştirir (Python: hand_result_to_points).
// Aynı tarafa birden fazla el düşerse en yüksek skorlu olan tutulur.
export function handResultToPoints(handResult) {
  const hands = (handResult && handResult.landmarks) || [];
  const handedness = (handResult && (handResult.handedness || handResult.handednesses)) || [];
  const best = {};
  for (let i = 0; i < Math.min(hands.length, handedness.length); i++) {
    const categories = handedness[i];
    const landmarks = hands[i];
    if (!categories || categories.length === 0 || landmarks.length !== NUM_HAND) continue;
    const top = categories.reduce((a, b) => (b.score > a.score ? b : a));
    let label = String(top.categoryName).toLowerCase();
    if (label !== "left" && label !== "right") continue;
    label = label === "left" ? "right" : "left";
    if (!(label in best) || top.score > best[label].score) {
      best[label] = { score: top.score, points: toXyz(landmarks) };
    }
  }
  return {
    left: best.left ? best.left.points : null,
    right: best.right ? best.right.points : null,
  };
}

// MediaPipe sonuçlarından WebSocket yükünü üretir.
// ts: tamsayı ms, aspectRatio: video yüksekliği / genişliği (H / W).
export function buildPayload(ts, poseResult, handResult, aspectRatio) {
  const { left, right } = handResultToPoints(handResult);
  return {
    ts: Math.max(0, Math.round(ts)),
    pose: poseResultToPoints(poseResult),
    left_hand: left,
    right_hand: right,
    aspect_ratio: aspectRatio,
  };
}

// Yükü 55 noktalık diziye ve maskeye çevirir (Python: payload_to_arrays).
// 33 noktalık tam poz da kabul edilir. Doğrulama sunucudadır; burada
// yalnızca düzen kurulur.
export function payloadToArrays(payload) {
  const landmarks = Array.from({ length: NUM_LANDMARKS }, () => [0, 0, 0]);
  const mask = new Array(NUM_LANDMARKS).fill(false);
  let pose = payload.pose;
  if (pose && pose.length === MEDIAPIPE_POSE_COUNT) pose = POSE_INDICES.map((i) => pose[i]);
  const groups = [
    [pose, 0],
    [payload.left_hand, NUM_POSE],
    [payload.right_hand, NUM_POSE + NUM_HAND],
  ];
  for (const [points, offset] of groups) {
    if (!points || points.length === 0) continue;
    points.forEach((p, i) => {
      landmarks[offset + i] = [p[0], p[1], p[2]];
      mask[offset + i] = true;
    });
  }
  const aspectRatio = payload.aspect_ratio === undefined ? 1.0 : payload.aspect_ratio;
  return { ts: payload.ts, landmarks, mask, aspectRatio };
}

// Tek kareyi normalize eder. normalize.py'deki adımların birebir aynısıdır;
// yalnızca temel IEEE 754 işlemleri (+, -, *, /, sqrt) kullanılır, böylece
// sonuç Python ile bit düzeyinde aynı olur. Math.hypot kullanılmaz.
export function normalizeLandmarks(landmarks, mask, aspectRatio = 1.0) {
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    if (mask[i] && !landmarks[i].every(Number.isFinite)) {
      throw new Error("masked landmarks must be finite");
    }
  }
  if (!(Number.isFinite(aspectRatio) && aspectRatio > 0)) {
    throw new Error("aspect_ratio must be positive and finite");
  }

  const zeros = () => Array.from({ length: NUM_LANDMARKS }, () => [0, 0, 0]);
  const invalid = () => ({ landmarks: zeros(), mask: new Array(NUM_LANDMARKS).fill(false) });
  if (!mask[LEFT_SHOULDER] || !mask[RIGHT_SHOULDER]) return invalid();

  const [lx, lyRaw] = landmarks[LEFT_SHOULDER];
  const [rx, ryRaw] = landmarks[RIGHT_SHOULDER];
  const ly = lyRaw * aspectRatio;
  const ry = ryRaw * aspectRatio;
  const cx = (lx + rx) * 0.5;
  const cy = (ly + ry) * 0.5;
  const dx = rx - lx;
  const dy = ry - ly;
  const s = Math.sqrt(dx * dx + dy * dy);
  if (s < MIN_SHOULDER_WIDTH) return invalid();

  const out = zeros();
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    if (!mask[i]) continue;
    const [x, y, z] = landmarks[i];
    out[i] = [(x - cx) / s, (y * aspectRatio - cy) / s, z / s];
  }
  return { landmarks: out, mask: mask.slice() };
}

export function normalizePayload(payload) {
  const frame = payloadToArrays(payload);
  return normalizeLandmarks(frame.landmarks, frame.mask, frame.aspectRatio);
}
