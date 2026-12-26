// Gecikme ve kare hızı ölçüm kaydı (ölçüm modu).
//
// DOM'a dokunmaz; zaman değerleri dışarıdan verilir (testlenebilirlik).
// Gizlilik: yalnızca süreler ve sonucun durumu tutulur; görüntü veya landmark
// koordinatı KAYDEDİLMEZ. İşaret adı da yazılmaz: rapor herkese açık repoya
// girer, gerçek sınıf listesi ise girmez.
//
// Ölçülen süreler (hepsi ms):
//   capture_lag  kameranın kareyi yakalaması -> payload hazır (MediaPipe dahil).
//                requestVideoFrameCallback captureTime vermezse null.
//   inference    o karede HandLandmarker + PoseLandmarker süresi.
//   rtt          kare gönderimi -> sunucu onayı (gidiş-dönüş).
//   result       işaretin son aktif karesi (clip.ts_end) -> sonuç ekranda.
//                Segmenter'ın işaret sonu bekleme süresi (end_gap_ms) dahildir.
//   total        capture_lag (son aktif kare) + result: kameradan ekrana.
//
// Klibin bitiş nedeni (clip.end_reason) önemlidir: yalnızca "hands_down"
// klipleri işaret sonu bekleme süresini (end_gap_ms) içerir. 4 s sınırında
// kesilen ("max_duration") kliplerde bu bekleme olmadığı için gecikme düşük
// görünür. Rapor edilecek sayı natural (hands_down) özetidir.

// 2: tahminlerden label çıkarıldı; meta'ya placeholder_model ve end_gap_ms eklendi.
export const SCHEMA_VERSION = 2;
// MVP başarı ölçütü: uçtan uca gecikme <= 1.0 s (ELCI_PROJECT_CONTEXT.md).
export const MVP_LATENCY_MS = 1000;
// 30 fps'te yaklaşık 20 dakika; bellek sınırsız büyümesin.
export const MAX_FRAMES = 36000;
const MAX_LAG_LOOKUP = 1000;

const round1 = (x) => Math.round(x * 10) / 10;
const finite = (x) => typeof x === "number" && Number.isFinite(x);

// Sıralı dizide doğrusal ara değerli yüzdelik (p: 0-100).
export function percentile(sorted, p) {
  if (!sorted.length) return null;
  const pos = (sorted.length - 1) * (p / 100);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

// Sonlu değerlerin özeti; boş dizide alanlar null.
export function summarize(values) {
  const v = values.filter(finite).sort((a, b) => a - b);
  if (!v.length) return { n: 0, mean: null, p50: null, p95: null, min: null, max: null };
  const mean = v.reduce((s, x) => s + x, 0) / v.length;
  return {
    n: v.length,
    mean: round1(mean),
    p50: round1(percentile(v, 50)),
    p95: round1(percentile(v, 95)),
    min: round1(v[0]),
    max: round1(v[v.length - 1]),
  };
}

export function reportFilename(date) {
  const p = (n) => String(n).padStart(2, "0");
  const d = `${date.getFullYear()}${p(date.getMonth() + 1)}${p(date.getDate())}`;
  const t = `${p(date.getHours())}${p(date.getMinutes())}${p(date.getSeconds())}`;
  return `elci-latency-${d}-${t}.json`;
}

export class MetricsRecorder {
  constructor({ maxFrames = MAX_FRAMES } = {}) {
    this.maxFrames = maxFrames;
    this.active = false;
    this.reset();
  }

  reset() {
    this.meta = {};
    this.t0 = 0;
    this.tEnd = null;
    this.startedAt = null;
    this.endedAt = null;
    this.frames = [];
    this.rtt = [];
    this.predictions = [];
    this.discards = 0;
    this.droppedFrames = 0;
    // payload ts -> o karenin yakalama gecikmesi; işaret sonu karesini bulmak için.
    this.lagByTs = new Map();
  }

  // t: performance.now(); wallIso: başlangıç zamanı (ISO metin).
  start(meta, t, wallIso) {
    this.reset();
    this.meta = { ...meta };
    this.t0 = t;
    this.startedAt = wallIso;
    this.active = true;
  }

  stop(t, wallIso) {
    this.tEnd = t;
    this.endedAt = wallIso;
    this.active = false;
  }

  setMeta(extra) {
    Object.assign(this.meta, extra);
  }

  // ts: payload'daki duvar saati (Date.now()); prediction.clip.ts_end ile eşleşir.
  recordFrame(t, { ts, inferenceMs, captureLagMs = null, sent = false }) {
    if (!this.active) return;
    const lag = finite(captureLagMs) ? round1(captureLagMs) : null;
    if (finite(ts)) {
      this.lagByTs.set(ts, { lag, inference: finite(inferenceMs) ? inferenceMs : null });
      if (this.lagByTs.size > MAX_LAG_LOOKUP) {
        this.lagByTs.delete(this.lagByTs.keys().next().value);
      }
    }
    if (this.frames.length >= this.maxFrames) {
      this.droppedFrames++;
      return;
    }
    this.frames.push({
      t: round1(t - this.t0),
      inference_ms: finite(inferenceMs) ? round1(inferenceMs) : null,
      capture_lag_ms: lag,
      sent: Boolean(sent),
    });
  }

  recordRtt(ms) {
    if (!this.active || !finite(ms) || this.rtt.length >= this.maxFrames) return;
    this.rtt.push(round1(ms));
  }

  recordDiscard() {
    if (this.active) this.discards++;
  }

  // msg: sunucunun prediction mesajı; resultMs: clip.ts_end -> sonuç ekranda.
  recordPrediction(t, msg, resultMs) {
    if (!this.active) return;
    const clip = msg.clip || {};
    const pre = this.lagByTs.get(clip.ts_end);
    const lag = pre ? pre.lag : null;
    const result = finite(resultMs) ? round1(resultMs) : null;
    this.predictions.push({
      t: round1(t - this.t0),
      status: msg.status ?? null,
      confidence: finite(msg.confidence) ? msg.confidence : null,
      scenario: msg.scenario ?? null,
      result_ms: result,
      capture_lag_ms: lag,
      total_ms: lag !== null && result !== null ? round1(lag + result) : null,
      server_ms: finite(msg.server_ms) ? msg.server_ms : null,
      model_ms: finite(msg.model_ms) ? msg.model_ms : null,
      clip_frames: clip.frames ?? null,
      clip_duration_ms: clip.duration_ms ?? null,
      end_reason: clip.end_reason ?? null,
    });
  }

  summary() {
    const f = this.frames;
    const intervals = [];
    for (let i = 1; i < f.length; i++) intervals.push(f[i].t - f[i - 1].t);
    const span = f.length > 1 ? f[f.length - 1].t - f[0].t : 0;
    const end = this.tEnd ?? (f.length ? this.t0 + f[f.length - 1].t : this.t0);
    const p = this.predictions;
    // Hedef kontrolü kameradan ekrana süreyle yapılır; bilinmiyorsa result ile.
    const targetShare = (items) => {
      const latency = items.map((x) => x.total_ms ?? x.result_ms).filter(finite);
      if (!latency.length) return null;
      const within = latency.filter((x) => x <= MVP_LATENCY_MS).length;
      return round1((within / latency.length) * 100) / 100;
    };
    const endReasons = {};
    for (const x of p) {
      const key = x.end_reason ?? "unknown";
      endReasons[key] = (endReasons[key] || 0) + 1;
    }
    const natural = p.filter((x) => x.end_reason === "hands_down");
    return {
      duration_s: round1((end - this.t0) / 1000),
      frames: f.length,
      dropped_frames: this.droppedFrames,
      fps: span > 0 ? round1(((f.length - 1) * 1000) / span) : null,
      frame_interval_ms: summarize(intervals),
      inference_ms: summarize(f.map((x) => x.inference_ms)),
      capture_lag_ms: summarize(f.map((x) => x.capture_lag_ms)),
      rtt_ms: summarize(this.rtt),
      signs: p.length,
      recognized: p.filter((x) => x.status === "recognized").length,
      repeat: p.filter((x) => x.status === "repeat").length,
      discarded: this.discards,
      end_reasons: endReasons,
      // İşaret sonu beklemesi dahil gerçek gecikme: raporda bu kullanılır.
      natural: {
        signs: natural.length,
        result_ms: summarize(natural.map((x) => x.result_ms)),
        total_ms: summarize(natural.map((x) => x.total_ms)),
        // Raporlanan hedef oranı: zorla kesilen klipler oranı yapay yükseltir.
        within_target: targetShare(natural),
      },
      result_ms: summarize(p.map((x) => x.result_ms)),
      total_ms: summarize(p.map((x) => x.total_ms)),
      server_ms: summarize(p.map((x) => x.server_ms)),
      model_ms: summarize(p.map((x) => x.model_ms)),
      target_ms: MVP_LATENCY_MS,
      within_target: targetShare(p),
    };
  }

  report() {
    return {
      schema_version: SCHEMA_VERSION,
      started_at: this.startedAt,
      ended_at: this.endedAt,
      meta: this.meta,
      summary: this.summary(),
      predictions: this.predictions,
      frames: this.frames,
      rtt_ms: this.rtt,
    };
  }
}
