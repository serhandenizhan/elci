// Sabitlenmiş MediaPipe model dosyaları ve bütünlük doğrulaması.
//
// "/latest/" yolu yerine sürüm numarası kullanılır: Google modeli
// güncellerse tarayıcı sessizce yeni modele geçmez ve çevrimdışı çıkarımla
// (src/extraction, aynı .task dosyaları) arasında fark oluşmaz.
// SHA-256 değerleri çevrimdışı çıkarımın model_fingerprint() çıktısıyla
// karşılaştırılabilir. Modeli değiştirmek iki tarafta birlikte yapılır.

const BASE = "https://storage.googleapis.com/mediapipe-models";

export const MODELS = Object.freeze({
  hand: Object.freeze({
    name: "hand_landmarker float16 v1",
    url: `${BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
    sha256: "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    bytes: 7819105,
  }),
  pose: Object.freeze({
    name: "pose_landmarker_lite float16 v1",
    url: `${BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`,
    sha256: "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    bytes: 5777746,
  }),
});

export class ModelIntegrityError extends Error {}

export async function sha256Hex(buffer) {
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

// Model dosyasının beklenen dosya olduğunu doğrular; değilse hata fırlatır.
export async function verifyModel(spec, buffer) {
  const actual = await sha256Hex(buffer);
  if (actual !== spec.sha256) {
    throw new ModelIntegrityError(
      `${spec.name}: beklenmeyen model dosyası (sha256 ${actual.slice(0, 12)}…, beklenen ${spec.sha256.slice(0, 12)}…)`,
    );
  }
  return new Uint8Array(buffer);
}

// Modeli indirir, doğrular ve MediaPipe'ın modelAssetBuffer alanına
// verilecek baytları döner.
export async function fetchVerifiedModel(spec, fetchFn = fetch) {
  const resp = await fetchFn(spec.url);
  if (!resp.ok) throw new Error(`${spec.name}: indirilemedi (HTTP ${resp.status})`);
  return verifyModel(spec, await resp.arrayBuffer());
}
