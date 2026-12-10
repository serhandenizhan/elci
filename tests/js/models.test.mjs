// Sabitlenmiş model adresleri ve SHA-256 doğrulaması testleri.
// Çalıştırma: node --test tests/js/*.test.mjs (ağ erişimi gerekmez).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";

import {
  MODELS,
  ModelIntegrityError,
  fetchVerifiedModel,
  sha256Hex,
  verifyModel,
} from "../../web/js/models.js";

test("model URLs are pinned to a version, never /latest/", () => {
  for (const spec of Object.values(MODELS)) {
    assert.doesNotMatch(spec.url, /\/latest\//);
    assert.match(spec.url, /\/float16\/\d+\/[a-z_]+\.task$/);
    assert.match(spec.sha256, /^[0-9a-f]{64}$/);
    assert.ok(spec.bytes > 0);
  }
});

test("pose model is the lite variant shared with offline extraction", () => {
  assert.match(MODELS.pose.url, /pose_landmarker_lite/);
  assert.match(MODELS.hand.url, /hand_landmarker\/hand_landmarker/);
});

test("sha256Hex matches Node's hash", async () => {
  const data = new TextEncoder().encode("elci");
  const expected = createHash("sha256").update(data).digest("hex");
  assert.equal(await sha256Hex(data), expected);
});

test("verifyModel accepts the expected bytes and rejects others", async () => {
  const data = new TextEncoder().encode("model-bytes");
  const spec = { name: "test", sha256: createHash("sha256").update(data).digest("hex") };
  const out = await verifyModel(spec, data.buffer);
  assert.ok(out instanceof Uint8Array);
  assert.deepEqual([...out], [...data]);
  await assert.rejects(
    verifyModel(spec, new TextEncoder().encode("tampered").buffer),
    ModelIntegrityError,
  );
});

test("fetchVerifiedModel reports HTTP errors and checks the hash", async () => {
  const data = new TextEncoder().encode("abc");
  const spec = { name: "test", url: "x", sha256: createHash("sha256").update(data).digest("hex") };
  const ok = async () => ({ ok: true, status: 200, arrayBuffer: async () => data.buffer.slice(0) });
  const notFound = async () => ({ ok: false, status: 404 });
  assert.equal((await fetchVerifiedModel(spec, ok)).length, 3);
  await assert.rejects(fetchVerifiedModel(spec, notFound), /HTTP 404/);
  await assert.rejects(
    fetchVerifiedModel({ ...spec, sha256: "0".repeat(64) }, ok),
    ModelIntegrityError,
  );
});
