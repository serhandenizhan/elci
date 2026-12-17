// Tarayıcı landmark kodunun Python ile tutarlılık testleri.
// Çalıştırma: node --test tests/js/*.test.mjs
// Ortak fixture: tests/fixtures/landmark_sample.json (Python üretir).

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
  POSE_INDICES,
  NUM_LANDMARKS,
  MIN_SHOULDER_WIDTH,
  buildPayload,
  handResultToPoints,
  normalizeLandmarks,
  normalizePayload,
  poseResultToPoints,
} from "../../web/js/landmarks.js";

const fixture = JSON.parse(
  readFileSync(new URL("../fixtures/landmark_sample.json", import.meta.url), "utf8"),
);

test("constants match the shared fixture", () => {
  assert.deepEqual([...POSE_INDICES], fixture.pose_indices);
  assert.equal(MIN_SHOULDER_WIDTH, fixture.min_shoulder_width);
});

for (const frame of fixture.frames) {
  test(`fixture '${frame.name}' normalizes exactly like Python`, () => {
    const out = normalizePayload(frame.input);
    assert.deepEqual(out.mask, frame.expected.mask);
    assert.equal(out.landmarks.length, NUM_LANDMARKS);
    for (let i = 0; i < NUM_LANDMARKS; i++) {
      for (let c = 0; c < 3; c++) {
        // Beklenen değerler Python'un kesin sonucudur; bit düzeyinde eşitlik
        // hedeflenir. -0 ile 0 farkı önemsizdir, bu yüzden == ile karşılaştırılır.
        const got = out.landmarks[i][c];
        const want = frame.expected.landmarks[i][c];
        assert.ok(got == want, `${frame.name}[${i}][${c}]: got ${got}, want ${want}`);
      }
    }
  });
}

test("normalization does not mutate its input", () => {
  const input = structuredClone(fixture.frames[0].input);
  const before = JSON.stringify(input);
  normalizePayload(input);
  assert.equal(JSON.stringify(input), before);
});

test("non-finite masked values throw", () => {
  const landmarks = Array.from({ length: NUM_LANDMARKS }, () => [0.5, 0.5, 0]);
  const mask = new Array(NUM_LANDMARKS).fill(true);
  landmarks[20] = [NaN, 0.5, 0];
  assert.throws(() => normalizeLandmarks(landmarks, mask, 1.0), /finite/);
});

// --- MediaPipe sonuç dönüştürme ---------------------------------------

const pt = (x, y, z = 0) => ({ x, y, z });
const fakePose = () => ({
  landmarks: [Array.from({ length: 33 }, (_, i) => pt(i / 100, i / 50, i / 1000))],
});
const fakeHand = (x) => Array.from({ length: 21 }, (_, i) => pt(x, i / 21));

test("pose result is reduced to the 13-point subset in contract order", () => {
  const points = poseResultToPoints(fakePose());
  assert.equal(points.length, 13);
  POSE_INDICES.forEach((idx, k) => assert.deepEqual(points[k], [idx / 100, idx / 50, idx / 1000]));
  assert.equal(poseResultToPoints({ landmarks: [] }), null);
});

test("hand labels map directly to anatomical side", () => {
  const result = {
    landmarks: [fakeHand(0.7), fakeHand(0.3)],
    handedness: [
      [{ categoryName: "Right", score: 0.9 }],
      [{ categoryName: "Left", score: 0.8 }],
    ],
  };
  const { left, right } = handResultToPoints(result);
  assert.equal(right[0][0], 0.7); // MediaPipe "Right" -> anatomik sağ
  assert.equal(left[0][0], 0.3); // MediaPipe "Left" -> anatomik sol
});

test("duplicate side keeps the higher score; deprecated handednesses is accepted", () => {
  const result = {
    landmarks: [fakeHand(0.1), fakeHand(0.2)],
    handednesses: [
      [{ categoryName: "Left", score: 0.6 }],
      [{ categoryName: "Left", score: 0.95 }],
    ],
  };
  const { left, right } = handResultToPoints(result);
  assert.equal(right, null);
  assert.equal(left[0][0], 0.2);
});

test("buildPayload produces the WebSocket contract", () => {
  const payload = buildPayload(1733750000000.4, fakePose(), { landmarks: [], handedness: [] }, 0.5625);
  assert.deepEqual(Object.keys(payload).sort(), ["aspect_ratio", "left_hand", "pose", "right_hand", "ts"]);
  assert.equal(payload.ts, 1733750000000);
  assert.equal(payload.pose.length, 13);
  assert.equal(payload.left_hand, null);
  assert.equal(payload.right_hand, null);
  assert.equal(payload.aspect_ratio, 0.5625);
});
