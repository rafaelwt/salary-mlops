"use strict";

const DEFAULT_BURST_SIZE = 50;
const BURST_CONCURRENCY = 5;
const BAR_WIDTH = 20;
const CONTRIBUTION_BAR_WIDTH = 20;
const POD_BAR_WIDTH = 12;
const DEMO_PACING_MS = 150;
const THEME_STORAGE_KEY = "salary-mlops-theme";
const ACCENT_STORAGE_KEY = "salary-mlops-accent";

const PROFILE_PRESETS = {
  junior: {
    years_coding: 2,
    work_experience: 1,
    country: "India",
    education: "bachelor",
    remote_work: "in_person",
    org_size: "under_20",
    age: "18_24",
    ai_usage: "uses_ai",
  },
  mid: {
    years_coding: 10,
    work_experience: 7,
    country: "Germany",
    education: "master",
    remote_work: "hybrid",
    org_size: "100_to_499",
    age: "25_34",
    ai_usage: "uses_ai",
  },
  senior_us: {
    years_coding: 18,
    work_experience: 15,
    country: "United States of America",
    education: "master",
    remote_work: "remote",
    org_size: "10000_or_more",
    age: "35_44",
    ai_usage: "does_not_use_ai",
  },
};

const DEFAULT_PROFILE = {
  country: "Germany",
  education: "master",
  remote_work: "remote",
  org_size: "20_to_99",
  age: "35_44",
  ai_usage: "uses_ai",
};

const FEATURE_LABELS = {
  years_coding: "años programando",
  work_experience: "experiencia laboral",
  country: "país",
  education: "educación",
  remote_work: "modalidad",
  org_size: "tamaño de empresa",
  age: "edad",
  ai_usage: "uso de IA",
};

const OPTION_LABELS = {
  education: {
    primary: "primaria",
    secondary: "secundaria",
    some_college: "universidad incompleta",
    associate: "técnico superior",
    bachelor: "licenciatura",
    master: "maestría",
    professional_or_doctorate: "doctorado o profesional",
    other: "otra",
  },
  remote_work: {
    remote: "remoto",
    hybrid: "híbrido",
    in_person: "presencial",
    unknown: "sin dato",
  },
  org_size: {
    freelancer: "independiente",
    under_20: "menos de 20",
    "20_to_99": "20 a 99",
    "100_to_499": "100 a 499",
    "500_to_999": "500 a 999",
    "1000_to_4999": "1.000 a 4.999",
    "5000_to_9999": "5.000 a 9.999",
    "10000_or_more": "10.000 o más",
    unknown: "sin dato",
  },
  age: {
    under_18: "menos de 18",
    "18_24": "18 a 24 años",
    "25_34": "25 a 34 años",
    "35_44": "35 a 44 años",
    "45_54": "45 a 54 años",
    "55_64": "55 a 64 años",
    "65_or_older": "65 o más",
    unknown: "sin dato",
  },
  ai_usage: {
    uses_ai: "usa IA",
    plans_to_use_ai: "planea usar",
    does_not_use_ai: "no usa",
  },
};

const OPTION_ORDER = {
  education: Object.keys(OPTION_LABELS.education),
  remote_work: Object.keys(OPTION_LABELS.remote_work),
  org_size: Object.keys(OPTION_LABELS.org_size),
  age: Object.keys(OPTION_LABELS.age),
  ai_usage: Object.keys(OPTION_LABELS.ai_usage),
};

const usdFormatter = new Intl.NumberFormat("es", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
const podTraffic = new Map();
const podRows = new Map();
const requestHistory = [];
let failedRequests = 0;
let lastHitPod = null;
let selectedPodFilter = null;

const byId = (id) => document.getElementById(id);
const podsLabel = (count) => (count === 1 ? "1 pod" : `${count} pods`);
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function labelOf(feature, value) {
  return OPTION_LABELS[feature]?.[value] ?? value;
}

function sortedOptions(feature, options) {
  const order = OPTION_ORDER[feature];
  if (!order) return [...options].sort((a, b) => a.localeCompare(b));
  const rank = (value) => (order.includes(value) ? order.indexOf(value) : order.length);
  return [...options].sort((a, b) => rank(a) - rank(b));
}

function asciiBar(fraction, width, filled = "█", empty = "░") {
  const cells = Math.round(Math.min(Math.max(fraction, 0), 1) * width);
  return filled.repeat(cells) + empty.repeat(width - cells);
}

function shortRunId(runId) {
  return runId ? runId.slice(0, 8) : "—";
}

async function requestJson(path, options = {}) {
  const response = await fetch(path, { cache: "no-store", ...options });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} en ${path}`);
  }
  return response.json();
}

function setStatus(state, text) {
  const status = byId("api-status");
  status.classList.remove("online", "offline");
  if (state) status.classList.add(state);
  byId("api-status-text").textContent = text;
}

function fillSelect(select, feature, options) {
  select.replaceChildren(
    ...sortedOptions(feature, options).map((value) => new Option(labelOf(feature, value), value)),
  );
  const preferred = DEFAULT_PROFILE[feature];
  select.value = options.includes(preferred) ? preferred : select.options[0]?.value ?? "";
}

function fillChoices(container, feature, options) {
  const preferred = options.includes(DEFAULT_PROFILE[feature]) ? DEFAULT_PROFILE[feature] : options[0];
  container.replaceChildren(
    ...sortedOptions(feature, options).map((value) => {
      const label = document.createElement("label");
      label.className = "choice";
      const input = document.createElement("input");
      input.type = "radio";
      input.name = feature;
      input.value = value;
      input.required = true;
      input.checked = value === preferred;
      label.append(input, ` ${labelOf(feature, value)}`);
      return label;
    }),
  );
}

function renderModel(model) {
  byId("model-alias").textContent = `@${model.alias}`;
  byId("model-version").textContent = model.version;
  const runNode = byId("model-run");
  runNode.textContent = shortRunId(model.run_id);
  byId("model-run-chip").title = `Run ID completo: ${model.run_id}`;
  byId("model-accuracy").textContent = Number(model.metrics?.accuracy ?? NaN).toFixed(3);
  byId("threshold").textContent = usdFormatter.format(model.salary_threshold_usd);
  byId("registry-uri").textContent = model.registry_uri;

  const form = byId("profile-form");
  for (const [feature, options] of Object.entries(model.feature_options)) {
    if (feature === "ai_usage") {
      fillChoices(byId("ai_usage-choices"), feature, options);
    } else if (form.elements[feature]) {
      fillSelect(form.elements[feature], feature, options);
    }
  }
}

function readProfile() {
  const data = new FormData(byId("profile-form"));
  const profile = Object.fromEntries(data.entries());
  profile.years_coding = Number(profile.years_coding);
  profile.work_experience = Number(profile.work_experience);
  return profile;
}

function postPrediction(profile) {
  return requestJson("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(profile),
  });
}

function renderPrediction(prediction) {
  const probability = prediction.high_salary_probability;
  const isHigh = prediction.high_salary;
  const threshold = usdFormatter.format(prediction.salary_threshold_usd);

  byId("prediction-empty").hidden = true;
  const result = byId("prediction-result");
  result.hidden = false;
  result.classList.remove("fresh");
  void result.offsetWidth;
  result.classList.add("fresh");

  const probabilityNode = byId("probability");
  probabilityNode.textContent = `${(probability * 100).toFixed(1)}%`;
  probabilityNode.classList.toggle("low", !isHigh);

  byId("verdict").textContent = isHigh
    ? `▲ SALARIO ALTO · supera ${threshold}`
    : `▼ SALARIO BAJO · no supera ${threshold}`;

  const bar = byId("probability-bar");
  bar.textContent = `[${asciiBar(probability, BAR_WIDTH)}] ${probability.toFixed(3)}`;
  bar.classList.toggle("low", !isHigh);

  byId("served-by").textContent = prediction.served_by_pod;
  renderContributions(prediction.contributions);
}

function renderContributions(contributions) {
  byId("why-empty").hidden = true;
  const largest = Math.max(...contributions.map((item) => Math.abs(item.contribution)), 1e-9);
  byId("contributions").replaceChildren(
    ...contributions.map(({ feature, contribution }) => {
      const raises = contribution >= 0;
      const item = document.createElement("li");
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = FEATURE_LABELS[feature] ?? feature;
      const value = document.createElement("span");
      value.className = `value ${raises ? "up" : "down"}`;
      const cells = Math.max(1, Math.round((Math.abs(contribution) / largest) * CONTRIBUTION_BAR_WIDTH));
      const sign = raises ? "+" : "−";
      value.textContent = `${raises ? "▲" : "▼"} ${sign}${Math.abs(contribution).toFixed(2)} ${(raises ? "█" : "▒").repeat(cells)}`;
      item.append(name, value);
      return item;
    }),
  );
}

function hexIcon() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  for (const d of ["M12 2l8.66 5v10L12 22l-8.66-5V7z", "M8 10l4 2.3 4-2.3M12 12.3V17"]) {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}

function createPodRow(podName) {
  const row = document.createElement("li");
  row.className = "pod";
  row.dataset.pod = podName;

  const wire = document.createElement("div");
  wire.className = "wire";
  wire.setAttribute("aria-hidden", "true");

  const card = document.createElement("button");
  card.type = "button";
  card.className = "pod-card";
  card.addEventListener("click", () => {
    selectedPodFilter = selectedPodFilter === podName ? null : podName;
    renderTraffic();
    renderRequestLog();
  });

  const name = document.createElement("span");
  name.className = "pod-name";
  name.title = podName;
  const splitAt = podName.lastIndexOf("-") + 1;
  const prefix = document.createElement("span");
  prefix.className = "pod-prefix";
  prefix.textContent = podName.slice(0, splitAt);
  const suffix = document.createElement("span");
  suffix.className = "pod-suffix";
  suffix.textContent = podName.slice(splitAt);
  name.append(prefix, suffix);

  const bar = document.createElement("span");
  bar.className = "pod-bar";
  bar.setAttribute("aria-hidden", "true");

  const countNode = document.createElement("span");
  countNode.className = "pod-count";
  const countText = document.createTextNode("");
  const shareNode = document.createElement("span");
  shareNode.className = "pod-share";
  countNode.append(countText, shareNode);

  card.append(hexIcon(), name, bar, countNode);
  row.append(wire, card);
  return { row, wire, card, bar, countNode, countText, shareNode };
}

function spawnPacket(wire) {
  if (
    document.body.classList.contains("paused") ||
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  ) {
    return;
  }
  const packet = document.createElement("span");
  packet.className = "packet";
  const remove = () => packet.remove();
  packet.addEventListener("animationend", remove, { once: true });
  setTimeout(remove, 800);
  wire.append(packet);
}

function insertPodRowSorted(pods, podName, row) {
  const nextSibling = [...pods.children].find(
    (child) => child.dataset?.pod && child.dataset.pod.localeCompare(podName) > 0,
  );
  pods.insertBefore(row, nextSibling ?? null);
}

function renderTraffic() {
  const total = [...podTraffic.values()].reduce((sum, count) => sum + count, 0);
  const errorText = failedRequests === 1 ? "1 error" : `${failedRequests} errores`;
  byId("traffic-summary").textContent = total + failedRequests === 0
    ? "sin tráfico todavía"
    : `${total} respuestas · ${errorText} · ${podsLabel(podTraffic.size)}`;

  const pods = byId("pods");
  if (podTraffic.size === 0) {
    podRows.clear();
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "Presiona ENVIAR para ver cómo el Service reparte las peticiones.";
    pods.replaceChildren(empty);
    return;
  }

  pods.querySelector(".empty")?.remove();
  const busiest = Math.max(...podTraffic.values());

  for (const [podName, count] of podTraffic.entries()) {
    let entry = podRows.get(podName);
    if (!entry) {
      entry = createPodRow(podName);
      podRows.set(podName, entry);
      insertPodRowSorted(pods, podName, entry.row);
    }

    const isSelected = selectedPodFilter === podName;
    entry.card.classList.toggle("selected", isSelected);
    entry.card.setAttribute("aria-pressed", String(isSelected));
    entry.card.title = isSelected ? "Clic para mostrar todos los pods" : `Clic para filtrar el registro por ${podName}`;

    if (podName === lastHitPod) {
      spawnPacket(entry.wire);
      entry.card.classList.remove("hit");
      void entry.card.offsetWidth;
      entry.card.classList.add("hit");
    }

    entry.bar.textContent = "█".repeat(Math.max(1, Math.round((count / busiest) * POD_BAR_WIDTH)));
    const share = total > 0 ? Math.round((count / total) * 100) : 0;
    entry.countText.nodeValue = `${count} `;
    entry.shareNode.textContent = `(${share}%)`;
    entry.countNode.setAttribute("aria-label", `${count} respuestas, ${share} por ciento`);
  }
  lastHitPod = null;
}

function podSuffix(podName) {
  return podName.slice(podName.lastIndexOf("-") + 1);
}

function buildLogLine(entry) {
  const line = document.createElement("li");
  const seq = document.createElement("span");
  seq.className = "seq";
  seq.textContent = `#${String(entry.sequence).padStart(2, "0")}`;
  const target = document.createElement("span");
  target.className = "target";
  target.textContent = entry.failed ? "→ sin respuesta" : `→ pod …${podSuffix(entry.podName)}`;
  target.title = entry.podName ?? "";
  const code = document.createElement("span");
  code.className = entry.failed ? "code failed" : "code";
  code.textContent = entry.statusText;
  const ms = document.createElement("span");
  ms.className = "ms";
  ms.textContent = `${Math.round(entry.elapsedMs)} ms`;
  line.append(seq, target, code, ms);
  return line;
}

function updateLogHeader(visibleCount) {
  const title = byId("log-title");
  const clearFilter = byId("clear-filter");
  if (requestHistory.length === 0) {
    title.textContent = "registro · todas las respuestas (la más nueva arriba · scroll)";
    clearFilter.hidden = true;
    return;
  }
  if (selectedPodFilter) {
    title.textContent = `registro · ${visibleCount} de ${requestHistory.length} respuestas · filtro pod …${podSuffix(selectedPodFilter)}`;
    clearFilter.hidden = false;
  } else {
    title.textContent = `registro · ${requestHistory.length} respuestas (la más nueva arriba · scroll para ver todas)`;
    clearFilter.hidden = true;
  }
}

function renderRequestLog() {
  const log = byId("request-log");
  const visible = selectedPodFilter
    ? requestHistory.filter((entry) => entry.podName === selectedPodFilter)
    : requestHistory;
  updateLogHeader(visible.length);
  if (visible.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = selectedPodFilter ? "$ sin respuestas para ese pod." : "$ esperando peticiones…";
    log.replaceChildren(empty);
    return;
  }
  log.replaceChildren(...visible.map(buildLogLine));
}

function logResponse(sequence, podName, statusText, elapsedMs, failed) {
  const entry = { sequence, podName, statusText, elapsedMs, failed };
  requestHistory.unshift(entry);
  if (selectedPodFilter && podName !== selectedPodFilter) {
    updateLogHeader(requestHistory.filter((item) => item.podName === selectedPodFilter).length);
    return;
  }
  const log = byId("request-log");
  log.querySelector(".empty")?.remove();
  log.prepend(buildLogLine(entry));
  updateLogHeader(log.children.length);
}

function currentBurstSize() {
  return Number(byId("burst-size")?.value) || DEFAULT_BURST_SIZE;
}

function setBurstProgress(done, total = currentBurstSize()) {
  byId("fire-label").textContent = done < total ? `⟳ ENVIANDO ${done}/${total}…` : `⟳ ENVIAR ${total} PETICIONES`;
  byId("burst-progress").style.width = `${(done / total) * 100}%`;
}

function clearTraffic() {
  if (byId("fire-button").disabled) return;
  podTraffic.clear();
  requestHistory.length = 0;
  failedRequests = 0;
  lastHitPod = null;
  selectedPodFilter = null;
  const status = byId("burst-status");
  status.classList.remove("done", "error");
  status.textContent = "Envía peticiones al Service y cuenta qué pod respondió cada una.";
  byId("burst-progress").style.width = "0";
  renderTraffic();
  renderRequestLog();
}

async function fireBurst() {
  const button = byId("fire-button");
  if (button.disabled) return;
  const burstSize = currentBurstSize();
  button.disabled = true;
  byId("burst-size").disabled = true;
  byId("clear-traffic").disabled = true;
  podTraffic.clear();
  requestHistory.length = 0;
  failedRequests = 0;
  lastHitPod = null;
  selectedPodFilter = null;
  renderTraffic();
  renderRequestLog();
  const status = byId("burst-status");
  status.classList.remove("done", "error");
  status.textContent = `Enviando ${burstSize} peticiones…`;
  setBurstProgress(0, burstSize);

  const profile = readProfile();
  const started = performance.now();
  let issued = 0;
  let completed = 0;
  const worker = async () => {
    while (issued < burstSize) {
      issued += 1;
      const sequence = issued;
      const requestStarted = performance.now();
      try {
        const prediction = await postPrediction(profile);
        const podName = prediction.served_by_pod;
        podTraffic.set(podName, (podTraffic.get(podName) ?? 0) + 1);
        lastHitPod = podName;
        logResponse(sequence, podName, "200", performance.now() - requestStarted, false);
      } catch (error) {
        failedRequests += 1;
        logResponse(sequence, null, error.message.startsWith("HTTP") ? error.message.split(" ")[1] : "ERR", performance.now() - requestStarted, true);
      }
      completed += 1;
      setBurstProgress(completed, burstSize);
      renderTraffic();
      await pause(DEMO_PACING_MS);
    }
  };
  await Promise.all(Array.from({ length: BURST_CONCURRENCY }, worker));

  const seconds = ((performance.now() - started) / 1000).toFixed(1);
  const ok = burstSize - failedRequests;
  status.textContent = failedRequests === 0
    ? `✓ ${ok}/${burstSize} completadas en ${seconds} s (a ritmo de demo) · repartidas entre ${podsLabel(podTraffic.size)}`
    : `⚠ ${ok}/${burstSize} completadas, ${failedRequests} fallaron · ${seconds} s`;
  status.classList.add(failedRequests === 0 ? "done" : "error");
  setBurstProgress(burstSize, burstSize);
  button.disabled = false;
  byId("burst-size").disabled = false;
  byId("clear-traffic").disabled = false;
}

async function submitPrediction(event) {
  event.preventDefault();
  const button = byId("predict-button");
  button.disabled = true;
  try {
    renderPrediction(await postPrediction(readProfile()));
    setStatus("online", "API en línea");
  } catch (error) {
    byId("prediction-empty").hidden = false;
    byId("prediction-empty").textContent = `No se pudo predecir: ${error.message}`;
    byId("prediction-empty").classList.add("error");
    setStatus("offline", "API sin respuesta");
  } finally {
    button.disabled = false;
  }
}

function bindRangeOutputs() {
  for (const id of ["years_coding", "work_experience"]) {
    const input = byId(id);
    const output = byId(`${id}-value`);
    input.addEventListener("input", () => {
      output.textContent = input.value;
    });
  }
}

function applyTheme(theme) {
  const resolved = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = resolved;
  const toggle = byId("theme-toggle");
  const isLight = resolved === "light";
  toggle.setAttribute("aria-pressed", String(isLight));
  toggle.textContent = isLight ? "☾ oscuro" : "☀ claro";
  try {
    localStorage.setItem(THEME_STORAGE_KEY, resolved);
  } catch {}
}

function applyAccent(accent) {
  const allowed = ["phosphor", "amber", "cyan", "violet"];
  const resolved = allowed.includes(accent) ? accent : "phosphor";
  document.documentElement.dataset.accent = resolved;
  for (const button of document.querySelectorAll(".swatch[data-accent]")) {
    button.setAttribute("aria-pressed", String(button.dataset.accent === resolved));
  }
  try {
    localStorage.setItem(ACCENT_STORAGE_KEY, resolved);
  } catch {}
}

function bindThemeControls() {
  let savedTheme = "dark";
  let savedAccent = "phosphor";
  try {
    savedTheme = localStorage.getItem(THEME_STORAGE_KEY) || "dark";
    savedAccent = localStorage.getItem(ACCENT_STORAGE_KEY) || "phosphor";
  } catch {}
  applyTheme(savedTheme);
  applyAccent(savedAccent);

  byId("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    applyTheme(next);
  });

  for (const button of document.querySelectorAll(".swatch[data-accent]")) {
    button.addEventListener("click", () => applyAccent(button.dataset.accent));
  }
}

function applyPreset(presetName) {
  const preset = PROFILE_PRESETS[presetName];
  if (!preset) return;
  const form = byId("profile-form");
  for (const [key, value] of Object.entries(preset)) {
    const field = form.elements[key];
    if (!field) continue;
    if (field instanceof RadioNodeList) {
      field.value = String(value);
    } else if (field.tagName === "SELECT") {
      if ([...field.options].some((opt) => opt.value === String(value))) {
        field.value = String(value);
      }
    } else {
      field.value = String(value);
      const output = byId(`${key}-value`);
      if (output) output.textContent = String(value);
    }
  }
  form.requestSubmit();
}

function bindPresets() {
  for (const button of document.querySelectorAll("[data-preset]")) {
    button.addEventListener("click", () => applyPreset(button.dataset.preset));
  }
}

function bindMotionToggle() {
  const toggle = byId("motion-toggle");
  toggle.addEventListener("click", () => {
    const paused = document.body.classList.toggle("paused");
    toggle.setAttribute("aria-pressed", String(paused));
    toggle.textContent = paused ? "▶ animación" : "❚❚ animación";
  });
}

function bindShortcuts() {
  document.addEventListener("keydown", (event) => {
    if (event.key === "F9") {
      event.preventDefault();
      fireBurst();
    }
  });
}

async function start() {
  bindThemeControls();
  bindRangeOutputs();
  bindPresets();
  bindMotionToggle();
  bindShortcuts();
  byId("profile-form").addEventListener("submit", submitPrediction);
  byId("fire-button").addEventListener("click", fireBurst);
  byId("clear-traffic").addEventListener("click", clearTraffic);
  byId("clear-filter").addEventListener("click", () => {
    selectedPodFilter = null;
    renderTraffic();
    renderRequestLog();
  });
  byId("burst-size").addEventListener("change", () => {
    byId("fire-label").textContent = `⟳ ENVIAR ${currentBurstSize()} PETICIONES`;
  });
  renderTraffic();
  renderRequestLog();

  try {
    renderModel(await requestJson("/api/model"));
    setStatus("online", "API en línea");
  } catch (error) {
    setStatus("offline", "API sin respuesta");
    byId("prediction-empty").textContent = `No se pudo leer el modelo: ${error.message}`;
    byId("prediction-empty").classList.add("error");
  }
}

start();
