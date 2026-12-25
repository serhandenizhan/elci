// Tahmin sonuçlarının ekranda gösterimi.
// describe* fonksiyonları DOM'a bağımlı değildir (Node ile test edilir);
// render* fonksiyonları yalnızca hazır metni ilgili öğelere yazar.

export const SCENARIO_NAMES = Object.freeze({
  general: "Genel",
  hospital: "Hastane",
  pharmacy: "Eczane",
});

export const HISTORY_LIMIT = 8;

export function scenarioName(name) {
  return SCENARIO_NAMES[name] || name;
}

// Sayfa başındaki uyarı. Sunucu açıkça "gerçek model" demedikçe tahminlerin
// anlamsız olduğu söylenir (index.html'deki varsayılan metin de budur).
export function modelNotice(placeholderModel) {
  return placeholderModel === false
    ? "Geliştirme sürümü: tahminler hatalı olabilir."
    : "Geliştirme sürümü: tahminler şimdilik geçici bir modelden gelir ve anlamlı değildir.";
}

export function percent(p) {
  return `%${Math.round(p * 100)}`;
}

// Etiketin ilk harfini Türkçe kurallarına göre büyütür (i -> İ).
export function displayLabel(label) {
  if (!label) return "";
  return label.charAt(0).toLocaleUpperCase("tr-TR") + label.slice(1);
}

// Sunucunun "prediction" mesajını ekranda gösterilecek metne çevirir.
export function describePrediction(msg) {
  const candidates = (msg.top_k || []).map(
    (c) => `${displayLabel(c.label)} ${percent(c.confidence)}`,
  );
  if (msg.status === "recognized") {
    return {
      state: "recognized",
      title: displayLabel(msg.label),
      subtitle: `Güven ${percent(msg.confidence)} · ${scenarioName(msg.scenario)}`,
      confidence: msg.confidence,
      candidates,
    };
  }
  // Güven eşiğin altında: yanlış çeviri gösterilmez, tekrar istenir.
  const best = msg.top_k && msg.top_k[0];
  return {
    state: "repeat",
    title: "Tekrar eder misiniz?",
    subtitle: best
      ? `Emin olunamadı. En yakın tahmin: ${displayLabel(best.label)} (${percent(best.confidence)})`
      : "Emin olunamadı.",
    confidence: msg.confidence,
    candidates,
  };
}

export function describeIdle(running) {
  return {
    state: "idle",
    title: "İşaret bekleniyor",
    subtitle: running ? "Ellerinizi kaldırıp bir işaret yapın." : "Kamerayı başlatın ve bir işaret yapın.",
    confidence: 0,
    candidates: [],
  };
}

export function describeRecording() {
  return {
    state: "idle",
    title: "İşaret kaydediliyor",
    subtitle: "İşaret bitince ellerinizi indirin.",
    confidence: 0,
    candidates: [],
  };
}

export function describeDiscard() {
  return {
    state: "idle",
    title: "İşaret bekleniyor",
    subtitle: "Hareket çok kısaydı, işaret sayılmadı.",
    confidence: 0,
    candidates: [],
  };
}

// Tanınan işareti geçmişin başına ekler; sınırı aşanları atar. Yeni dizi döner.
export function addToHistory(history, msg, now = new Date(), limit = HISTORY_LIMIT) {
  if (msg.status !== "recognized") return history;
  return [{ label: displayLabel(msg.label), time: now }, ...history].slice(0, limit);
}

// --- DOM ---

export function renderResult(els, view) {
  els.result.className = `result ${view.state}`;
  els.label.textContent = view.title;
  els.sub.textContent = view.subtitle;
  const pct = Math.round(Math.min(1, Math.max(0, Number(view.confidence) || 0)) * 100);
  els.bar.style.width = `${pct}%`;
  els.candidates.replaceChildren(
    ...view.candidates.map((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      return li;
    }),
  );
}

export function renderHistory(listEl, emptyEl, history) {
  listEl.replaceChildren(
    ...history.map((item) => {
      const li = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = item.label;
      const time = document.createElement("time");
      time.dateTime = item.time.toISOString();
      time.textContent = item.time.toLocaleTimeString("tr-TR");
      li.append(name, time);
      return li;
    }),
  );
  emptyEl.hidden = history.length > 0;
}

export function renderVocabulary(listEl, countEl, labels) {
  listEl.replaceChildren(
    ...labels.map((label) => {
      const li = document.createElement("li");
      li.textContent = displayLabel(label);
      return li;
    }),
  );
  countEl.textContent = String(labels.length);
}

export function renderScenarioOptions(select, scenarios, current) {
  select.replaceChildren(
    ...scenarios.map((sc) => {
      const opt = document.createElement("option");
      opt.value = sc.name;
      opt.textContent = `${scenarioName(sc.name)} (${sc.num_labels} işaret)`;
      opt.selected = sc.name === current;
      return opt;
    }),
  );
}

export function setRecording(stageEl, badgeEl, on) {
  stageEl.classList.toggle("recording", on);
  badgeEl.hidden = !on;
}
