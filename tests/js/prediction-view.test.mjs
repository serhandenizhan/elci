// Tahmin gösterimi metin testleri (DOM'suz kısım).
// Çalıştırma: node --test tests/js/*.test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";

import {
  HISTORY_LIMIT,
  addToHistory,
  describeIdle,
  describePrediction,
  displayLabel,
  modelNotice,
  percent,
  scenarioName,
} from "../../web/js/prediction-view.js";

const recognized = {
  type: "prediction",
  status: "recognized",
  label: "ilaç",
  confidence: 0.834,
  top_k: [
    { label: "ilaç", confidence: 0.834 },
    { label: "reçete", confidence: 0.1 },
    { label: "su", confidence: 0.03 },
  ],
  scenario: "pharmacy",
};

const repeat = {
  ...recognized,
  status: "repeat",
  label: null,
  confidence: 0.31,
  top_k: [{ label: "ilaç", confidence: 0.31 }],
};

test("Turkish capitalization of labels", () => {
  assert.equal(displayLabel("ilaç"), "İlaç");
  assert.equal(displayLabel("ağrı"), "Ağrı");
  assert.equal(displayLabel(""), "");
  assert.equal(displayLabel(null), "");
});

test("percent and scenario names", () => {
  assert.equal(percent(0.834), "%83");
  assert.equal(percent(1), "%100");
  assert.equal(scenarioName("hospital"), "Hastane");
  assert.equal(scenarioName("unknown"), "unknown");
});

test("recognized prediction shows the sign and confidence", () => {
  const view = describePrediction(recognized);
  assert.equal(view.state, "recognized");
  assert.equal(view.title, "İlaç");
  assert.equal(view.subtitle, "Güven %83 · Eczane");
  assert.equal(view.confidence, 0.834);
  assert.deepEqual(view.candidates, ["İlaç %83", "Reçete %10", "Su %3"]);
});

test("low confidence asks to repeat and never shows the sign as the answer", () => {
  const view = describePrediction(repeat);
  assert.equal(view.state, "repeat");
  assert.equal(view.title, "Tekrar eder misiniz?");
  assert.match(view.subtitle, /En yakın tahmin: İlaç \(%31\)/);
});

test("repeat without candidates", () => {
  const view = describePrediction({ ...repeat, top_k: [] });
  assert.equal(view.subtitle, "Emin olunamadı.");
  assert.deepEqual(view.candidates, []);
});

test("idle text depends on camera state", () => {
  assert.notEqual(describeIdle(true).subtitle, describeIdle(false).subtitle);
  assert.equal(describeIdle(true).state, "idle");
});

test("history keeps only recognized signs, newest first, limited", () => {
  const t = new Date("2026-12-09T10:00:00Z");
  let history = [];
  history = addToHistory(history, recognized, t);
  history = addToHistory(history, repeat, t);
  assert.equal(history.length, 1);
  history = addToHistory(history, { ...recognized, label: "su" }, t);
  assert.deepEqual(history.map((h) => h.label), ["Su", "İlaç"]);
  for (let i = 0; i < 20; i++) history = addToHistory(history, recognized, t);
  assert.equal(history.length, HISTORY_LIMIT);
});

test("addToHistory does not mutate its input", () => {
  const before = [];
  const after = addToHistory(before, recognized);
  assert.equal(before.length, 0);
  assert.equal(after.length, 1);
});

test("model notice warns unless the server confirms a trained model", () => {
  assert.match(modelNotice(true), /geçici bir model/);
  assert.match(modelNotice(undefined), /geçici bir model/);
  assert.doesNotMatch(modelNotice(false), /geçici/);
  assert.match(modelNotice(false), /hatalı olabilir/);
});
