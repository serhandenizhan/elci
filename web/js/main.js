// Kamera -> MediaPipe (tarayıcıda) -> landmark JSON -> WebSocket -> FastAPI.
// Video cihazdan çıkmaz; sunucuya yalnızca koordinat paketi gider.

import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";

import { buildPayload } from "./landmarks.js";
import { MODELS, fetchVerifiedModel } from "./models.js";
import {
  addToHistory,
  describeDiscard,
  describeIdle,
  describePrediction,
  describeRecording,
  renderHistory,
  renderResult,
  renderScenarioOptions,
  renderVocabulary,
  setRecording,
} from "./prediction-view.js";

// Sürüm Python tarafındaki mediapipe==1.3.0 ile aynı tutulur (requirements.txt).
const WASM_BASE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
// Model dosyaları (.task) repoya girmez; sabit sürümleri ve SHA-256 değerleri
// web/js/models.js içindedir. Çevrimdışı çıkarım aynı dosyaları kullanır.

// Python ExtractorConfig varsayılanlarıyla aynı eşikler.
const MIN_CONFIDENCE = 0.5;
// Onayı beklenen kare sayısı bunu aşarsa yeni kare gönderilmez (geri basınç).
const MAX_IN_FLIGHT = 4;

const $ = (id) => document.getElementById(id);
const ui = {
  video: $("video"),
  overlay: $("overlay"),
  placeholder: $("placeholder"),
  toggle: $("toggle"),
  status: $("status"),
  socket: $("socket"),
  fps: $("fps"),
  inference: $("inference"),
  rtt: $("rtt"),
  counts: $("counts"),
  error: $("error"),
  latency: $("latency"),
  stage: $("stage"),
  recBadge: $("rec-badge"),
  scenario: $("scenario"),
  result: {
    result: $("result"),
    label: $("result-label"),
    sub: $("result-sub"),
    bar: $("conf-bar"),
    candidates: $("candidates"),
  },
  history: $("history"),
  historyEmpty: $("history-empty"),
  clearHistory: $("clear-history"),
  vocab: $("vocab"),
  vocabCount: $("vocab-count"),
  chips: { pose: $("g-pose"), left_hand: $("g-left"), right_hand: $("g-right"), valid: $("g-valid") },
};
const ctx = ui.overlay.getContext("2d");

const state = {
  running: false,
  stream: null,
  hand: null,
  pose: null,
  ws: null,
  reconnectTimer: null,
  lastVideoTime: -1,
  lastDetectTs: 0,
  inFlight: 0,
  sent: 0,
  acks: 0,
  errors: 0,
  fpsFrames: 0,
  fpsStart: 0,
  rttAvg: null,
  scenario: "general",
  scenarios: [],
  history: [],
  recording: false,
};

function showError(message) {
  ui.error.textContent = message;
  ui.error.hidden = !message;
}

function setChip(name, on) {
  ui.chips[name].classList.toggle("on", Boolean(on));
}

function updateCounts() {
  ui.counts.textContent = `${state.sent} / ${state.acks} / ${state.errors}`;
}

function updateRecording(on) {
  if (on === state.recording) return;
  state.recording = on;
  setRecording(ui.stage, ui.recBadge, on);
  if (on) renderResult(ui.result, describeRecording());
}

// Senaryo seçildiğinde sözlük güncellenir ve açık bağlantıya bildirilir.
function applyScenario(name) {
  state.scenario = name;
  const sc = state.scenarios.find((s) => s.name === name);
  if (sc) renderVocabulary(ui.vocab, ui.vocabCount, sc.labels);
  sendScenario();
}

function sendScenario() {
  const ws = state.ws;
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "set_scenario", scenario: state.scenario }));
  }
}

async function loadScenarios() {
  try {
    const resp = await fetch("/scenarios");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.scenarios = data.scenarios;
    renderScenarioOptions(ui.scenario, data.scenarios, state.scenario);
    applyScenario(state.scenario);
  } catch (err) {
    showError(`Senaryolar yüklenemedi: ${err.message}`);
  }
}

function handlePrediction(msg) {
  updateRecording(false);
  renderResult(ui.result, describePrediction(msg));
  state.history = addToHistory(state.history, msg);
  renderHistory(ui.history, ui.historyEmpty, state.history);
  // İşaretin son aktif karesinden sonucun ekrana gelmesine kadar geçen süre.
  ui.latency.textContent = `${Date.now() - msg.clip.ts_end} ms`;
}

// Önce GPU denenir; desteklenmezse CPU'ya düşülür.
async function createLandmarkers() {
  // Modeller bir kez indirilir ve SHA-256 ile doğrulanır; beklenen dosya
  // değilse başlatma durur (sessizce farklı modelle çalışılmaz).
  const [fileset, handModel, poseModel] = await Promise.all([
    FilesetResolver.forVisionTasks(WASM_BASE),
    fetchVerifiedModel(MODELS.hand),
    fetchVerifiedModel(MODELS.pose),
  ]);
  const make = (delegate) =>
    Promise.all([
      HandLandmarker.createFromOptions(fileset, {
        // GPU başarısız olup CPU ile yeniden denenirse diye her seferinde kopya verilir.
        baseOptions: { modelAssetBuffer: handModel.slice(), delegate },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: MIN_CONFIDENCE,
        minHandPresenceConfidence: MIN_CONFIDENCE,
        minTrackingConfidence: MIN_CONFIDENCE,
      }),
      PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetBuffer: poseModel.slice(), delegate },
        runningMode: "VIDEO",
        numPoses: 1,
        minPoseDetectionConfidence: MIN_CONFIDENCE,
        minPosePresenceConfidence: MIN_CONFIDENCE,
        minTrackingConfidence: MIN_CONFIDENCE,
      }),
    ]);
  try {
    return await make("GPU");
  } catch (err) {
    console.warn("GPU delegate failed, falling back to CPU", err);
    return make("CPU");
  }
}

function connectSocket() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${scheme}://${location.host}/ws/landmarks`);
  ui.socket.textContent = "Bağlanıyor";
  ws.onopen = () => {
    if (state.ws !== ws) return;
    showError("");
    ui.socket.textContent = "Bağlı";
    state.inFlight = 0;
    // Yeni bağlantı "general" ile başlar; seçili senaryo bildirilir.
    sendScenario();
  };
  ws.onclose = () => {
    if (state.ws !== ws) return;
    ui.socket.textContent = "Bağlı değil";
    if (state.running) {
      if (state.reconnectTimer) clearTimeout(state.reconnectTimer);
      state.reconnectTimer = setTimeout(() => {
        state.reconnectTimer = null;
        if (state.running) state.ws = connectSocket();
      }, 1000);
    }
  };
  ws.onerror = () => {
    // Kapatılmış eski soketin hatası yeni oturumda gösterilmez.
    if (state.ws !== ws) return;
    showError("Sunucuya bağlanılamadı. Backend çalışıyor mu?");
  };
  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "prediction") return handlePrediction(msg);
    if (msg.type === "segment") {
      if (msg.state === "start") updateRecording(true);
      if (msg.state === "discard") {
        updateRecording(false);
        renderResult(ui.result, describeDiscard());
      }
      return;
    }
    if (msg.type === "scenario") return;
    // Yalnızca kare yanıtları (ack/error) geri basınç sayacını azaltır.
    state.inFlight = Math.max(0, state.inFlight - 1);
    if (msg.type === "ack") {
      state.acks++;
      const rtt = Date.now() - msg.ts;
      state.rttAvg = state.rttAvg === null ? rtt : state.rttAvg * 0.9 + rtt * 0.1;
      ui.rtt.textContent = `${state.rttAvg.toFixed(1)} ms`;
      setChip("pose", msg.groups.pose);
      setChip("left_hand", msg.groups.left_hand);
      setChip("right_hand", msg.groups.right_hand);
      setChip("valid", msg.valid);
      updateRecording(msg.segment === "recording");
    } else {
      state.errors++;
      showError(`Sunucu hatası: ${msg.detail}`);
    }
    updateCounts();
  };
  return ws;
}

function drawPoints(points, color) {
  if (!points) return;
  const { width, height } = ui.overlay;
  ctx.fillStyle = color;
  for (const [x, y] of points) {
    ctx.beginPath();
    ctx.arc(x * width, y * height, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function processFrame() {
  if (!state.running) return;
  const video = ui.video;

  if (
    video.readyState >= 2 &&
    video.videoWidth > 0 &&
    video.videoHeight > 0 &&
    video.currentTime !== state.lastVideoTime
  ) {
    state.lastVideoTime = video.currentTime;
    // detectForVideo kesin artan zaman damgası ister.
    const now = performance.now();
    const detectTs = Math.max(Math.round(now), state.lastDetectTs + 1);
    state.lastDetectTs = detectTs;

    const started = performance.now();
    const handResult = state.hand.detectForVideo(video, detectTs);
    const poseResult = state.pose.detectForVideo(video, detectTs);
    ui.inference.textContent = `${(performance.now() - started).toFixed(1)} ms`;

    // aspect_ratio = H / W (sözleşme). ts: duvar saati ms; gidiş-dönüş için yankılanır.
    const aspectRatio = video.videoHeight / video.videoWidth;
    const payload = buildPayload(Date.now(), poseResult, handResult, aspectRatio);

    ctx.clearRect(0, 0, ui.overlay.width, ui.overlay.height);
    drawPoints(payload.pose, "#4fc3f7");
    drawPoints(payload.left_hand, "#81c784");
    drawPoints(payload.right_hand, "#ffb74d");

    const ws = state.ws;
    if (ws && ws.readyState === WebSocket.OPEN && state.inFlight < MAX_IN_FLIGHT) {
      ws.send(JSON.stringify(payload));
      state.inFlight++;
      state.sent++;
      updateCounts();
    }

    state.fpsFrames++;
    const elapsed = now - state.fpsStart;
    if (elapsed >= 1000) {
      ui.fps.textContent = `${((state.fpsFrames * 1000) / elapsed).toFixed(1)} fps`;
      state.fpsFrames = 0;
      state.fpsStart = now;
    }
  }

  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(processFrame);
  else requestAnimationFrame(processFrame);
}

async function start() {
  ui.toggle.disabled = true;
  showError("");
  try {
    if (!state.hand) {
      ui.status.textContent = "Modeller yükleniyor";
      [state.hand, state.pose] = await createLandmarkers();
    }
    ui.status.textContent = "Kamera açılıyor";
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    ui.video.srcObject = state.stream;
    await ui.video.play();
    ui.overlay.width = ui.video.videoWidth;
    ui.overlay.height = ui.video.videoHeight;
    ui.placeholder.hidden = true;

    state.ws = connectSocket();
    state.running = true;
    state.fpsStart = performance.now();
    ui.status.textContent = "Çalışıyor";
    ui.toggle.textContent = "Durdur";
    renderResult(ui.result, describeIdle(true));
    processFrame();
  } catch (err) {
    console.error(err);
    showError(err.name === "NotAllowedError" ? "Kamera izni verilmedi." : `Başlatılamadı: ${err.message}`);
    ui.status.textContent = "Hata";
    stop();
  } finally {
    ui.toggle.disabled = false;
  }
}

function stop() {
  state.running = false;
  // Bekleyen yeniden bağlanma zamanlayıcısını iptal et (çift soket yarışını önler).
  if (state.reconnectTimer) {
    clearTimeout(state.reconnectTimer);
    state.reconnectTimer = null;
  }
  const ws = state.ws;
  state.ws = null;
  if (ws) ws.close();
  // onclose artık eski soketi yok saydığı için durum burada güncellenir.
  ui.socket.textContent = "Bağlı değil";
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = null;
  ui.video.srcObject = null;
  ctx.clearRect(0, 0, ui.overlay.width, ui.overlay.height);
  ui.placeholder.hidden = false;
  ui.toggle.textContent = "Kamerayı başlat";
  if (ui.status.textContent !== "Hata") ui.status.textContent = "Durduruldu";
  Object.keys(ui.chips).forEach((k) => setChip(k, false));
  updateRecording(false);
  renderResult(ui.result, describeIdle(false));
}

ui.toggle.addEventListener("click", () => (state.running ? stop() : start()));
ui.scenario.addEventListener("change", () => applyScenario(ui.scenario.value));
ui.clearHistory.addEventListener("click", () => {
  state.history = [];
  renderHistory(ui.history, ui.historyEmpty, state.history);
});

loadScenarios();
