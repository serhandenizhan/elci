// Ölçüm modu kaydedicisi testleri.
// Çalıştırma: node --test tests/js/*.test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";

import {
  MVP_LATENCY_MS,
  MetricsRecorder,
  percentile,
  reportFilename,
  summarize,
} from "../../web/js/metrics.js";

const prediction = (tsEnd, extra = {}) => ({
  type: "prediction",
  status: "recognized",
  label: "ağrı",
  confidence: 0.82,
  scenario: "hospital",
  model_ms: 1.5,
  server_ms: 2.25,
  clip: { frames: 30, duration_ms: 1000, ts_start: tsEnd - 1000, ts_end: tsEnd, end_reason: "hands_down" },
  ...extra,
});

test("percentile interpolates linearly", () => {
  assert.equal(percentile([], 50), null);
  assert.equal(percentile([5], 95), 5);
  assert.equal(percentile([1, 2, 3, 4], 50), 2.5);
  assert.equal(percentile([0, 10], 95), 9.5);
});

test("summarize ignores non-finite values and handles empty input", () => {
  assert.deepEqual(summarize([]), { n: 0, mean: null, p50: null, p95: null, min: null, max: null });
  const s = summarize([30, null, 10, NaN, 20, Infinity]);
  assert.equal(s.n, 3);
  assert.equal(s.mean, 20);
  assert.equal(s.p50, 20);
  assert.equal(s.min, 10);
  assert.equal(s.max, 30);
});

test("recorder ignores input while inactive", () => {
  const r = new MetricsRecorder();
  r.recordFrame(10, { ts: 1, inferenceMs: 5 });
  r.recordRtt(3);
  r.recordDiscard();
  r.recordPrediction(10, prediction(1), 100);
  assert.equal(r.frames.length + r.rtt.length + r.discards + r.predictions.length, 0);
});

test("fps and frame stats come from frame timestamps", () => {
  const r = new MetricsRecorder();
  r.start({ delegate: "GPU" }, 1000, "2026-12-10T10:00:00.000Z");
  // 31 kare, 1 saniyede: 30 aralık -> 30 fps.
  for (let i = 0; i <= 30; i++) {
    r.recordFrame(1000 + (i * 1000) / 30, { ts: 5000 + i, inferenceMs: 12, captureLagMs: 40, sent: true });
  }
  r.stop(2000, "2026-12-10T10:00:01.000Z");
  const s = r.summary();
  assert.equal(s.frames, 31);
  assert.equal(s.fps, 30);
  assert.equal(s.duration_s, 1);
  assert.equal(s.inference_ms.p50, 12);
  assert.equal(s.capture_lag_ms.p95, 40);
  assert.equal(s.frame_interval_ms.p50, 33.3);
});

test("prediction latency adds the capture lag of the sign's last frame", () => {
  const r = new MetricsRecorder();
  r.start({}, 0, null);
  r.recordFrame(10, { ts: 7000, inferenceMs: 15, captureLagMs: 45 });
  r.recordFrame(43, { ts: 7033, inferenceMs: 15 }); // captureTime yok
  r.recordPrediction(400, prediction(7000), 330);
  r.recordPrediction(800, prediction(7033, { status: "repeat" }), 340);
  r.recordPrediction(900, prediction(9999), 1200); // bilinmeyen kare
  const [a, b, c] = r.predictions;
  assert.equal(a.total_ms, 375);
  assert.equal(a.capture_lag_ms, 45);
  assert.equal(b.total_ms, null);
  assert.equal(c.total_ms, null);
  const s = r.summary();
  assert.equal(s.signs, 3);
  assert.equal(s.recognized, 2);
  assert.equal(s.repeat, 1);
  assert.equal(s.total_ms.n, 1);
  assert.equal(s.result_ms.max, 1200);
  // Hedef: total varsa total, yoksa result kullanılır -> 375, 340 geçer, 1200 kalır.
  assert.equal(s.target_ms, MVP_LATENCY_MS);
  assert.equal(s.within_target, 0.667);
});

test("frame buffer is capped and counts dropped frames", () => {
  const r = new MetricsRecorder({ maxFrames: 3 });
  r.start({}, 0, null);
  for (let i = 0; i < 5; i++) r.recordFrame(i * 33, { ts: i, inferenceMs: 10 });
  assert.equal(r.frames.length, 3);
  assert.equal(r.summary().dropped_frames, 2);
  // Kesilen karelerin gecikmesi yine de eşleştirme için tutulur.
  assert.ok(r.lagByTs.has(4));
});

test("report keeps no landmark coordinates", () => {
  const r = new MetricsRecorder();
  r.start({ delegate: "CPU" }, 0, "2026-12-10T10:00:00.000Z");
  r.recordFrame(5, { ts: 1, inferenceMs: 9, captureLagMs: 30, sent: true });
  r.recordRtt(4.25);
  r.recordDiscard();
  r.stop(1000, "2026-12-10T10:00:01.000Z");
  const rep = r.report();
  assert.equal(rep.schema_version, 2);
  assert.equal(rep.meta.delegate, "CPU");
  assert.equal(rep.summary.discarded, 1);
  assert.deepEqual(Object.keys(rep.frames[0]).sort(), ["capture_lag_ms", "inference_ms", "sent", "t"]);
  const text = JSON.stringify(rep);
  for (const key of ["pose", "left_hand", "right_hand", "landmarks"]) {
    assert.ok(!text.includes(`"${key}"`), key);
  }
});

test("restarting clears the previous run", () => {
  const r = new MetricsRecorder();
  r.start({}, 0, null);
  r.recordFrame(1, { ts: 1, inferenceMs: 1 });
  r.stop(2, null);
  r.start({}, 100, null);
  assert.equal(r.frames.length, 0);
  assert.equal(r.lagByTs.size, 0);
});

test("report filename uses local date and time", () => {
  assert.equal(reportFilename(new Date(2026, 11, 10, 9, 5, 7)), "elci-latency-20261210-090507.json");
});

test("summary separates natural sign ends from forced cuts", () => {
  const r = new MetricsRecorder();
  r.start({}, 0, null);
  r.recordFrame(1, { ts: 100, inferenceMs: 10, captureLagMs: 50 });
  r.recordFrame(2, { ts: 200, inferenceMs: 10, captureLagMs: 50 });
  r.recordPrediction(10, prediction(100), 420);
  const cut = prediction(200);
  cut.clip = { ...cut.clip, end_reason: "max_duration" };
  r.recordPrediction(20, cut, 90);
  r.recordPrediction(30, { status: "repeat", clip: { ts_end: 1 } }, 100); // eski sunucu
  const s = r.summary();
  assert.deepEqual(s.end_reasons, { hands_down: 1, max_duration: 1, unknown: 1 });
  assert.equal(s.natural.signs, 1);
  assert.equal(s.natural.total_ms.p50, 470);
  assert.equal(s.natural.result_ms.p50, 420);
  assert.equal(s.natural.within_target, 1);
  assert.equal(r.predictions[1].end_reason, "max_duration");
  // Tüm işaretlerin p50'si zorla kesilenler yüzünden daha düşük çıkar.
  assert.ok(s.result_ms.p50 < s.natural.result_ms.p50);
});

test("forced cuts do not raise the reported target share", () => {
  const r = new MetricsRecorder();
  r.start({}, 0, null);
  r.recordPrediction(10, prediction(100), 1500);
  const cut = prediction(200);
  cut.clip = { ...cut.clip, end_reason: "max_duration" };
  r.recordPrediction(20, cut, 90);
  const s = r.summary();
  assert.equal(s.natural.within_target, 0);
  assert.equal(s.within_target, 0.5);
});

test("report never contains the sign name", () => {
  // Rapor herkese açık repoya girer; gerçek sınıf listesi girmemeli.
  const r = new MetricsRecorder();
  r.start({}, 0, null);
  const top = [{ label: "ağrı", confidence: 0.82 }];
  r.recordPrediction(400, prediction(7000, { top_k: top }), 330);
  r.stop(500, null);
  assert.equal(r.report().predictions.length, 1);
  assert.ok(!JSON.stringify(r.report()).includes("ağrı"));
});
