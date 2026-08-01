// tono — cliente. Captura o microfone, envia PCM pelo WebSocket e
// renderiza nota / tom / campo harmônico / cifra por compasso.

const els = {
  toggle: document.getElementById("toggle"),
  bpm: document.getElementById("bpm"),
  status: document.getElementById("status"),
  note: document.getElementById("note"),
  key: document.getElementById("key"),
  field: document.getElementById("field"),
  bars: document.getElementById("bars"),
  predict: document.getElementById("predict"),
  deepseek: document.getElementById("deepseek"),
};

let ws = null;
let audioCtx = null;
let workletNode = null;
let mediaStream = null;
let running = false;
const bars = new Map(); // bar index -> {cifra, provisional, justificativa}

function setStatus(text, ok = false) {
  els.status.textContent = text;
  els.status.className = "status" + (ok ? " ok" : "");
}

function wsUrl() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.host}/ws`;
}

async function start() {
  try {
    // IMPORTANTE: desligar processamentos que estragam o pitch.
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
  } catch (err) {
    setStatus("Microfone negado: " + err.message);
    return;
  }

  // AudioContext a 16 kHz — evita reamostragem no cliente.
  audioCtx = new (window.AudioContext || window.webkitAudioContext)({
    sampleRate: 16000,
  });
  // ?v=… evita que o Cloudflare sirva uma versão antiga do worklet.
  const v = window.__ASSET_V ? `?v=${window.__ASSET_V}` : "";
  await audioCtx.audioWorklet.addModule("worklet.js" + v);

  ws = new WebSocket(wsUrl());
  ws.binaryType = "arraybuffer";

  ws.onopen = () => {
    setStatus("Ouvindo…", true);
    sendConfig(); // envia todas as configurações atuais de uma vez
  };
  ws.onclose = () => setStatus("Desconectado");
  ws.onerror = () => setStatus("Erro no WebSocket");
  ws.onmessage = (ev) => handleMessage(JSON.parse(ev.data));

  const source = audioCtx.createMediaStreamSource(mediaStream);
  workletNode = new AudioWorkletNode(audioCtx, "capture-processor");
  workletNode.port.onmessage = (ev) => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(ev.data); // Float32Array -> binário
    }
  };
  source.connect(workletNode);
  // não conecta ao destino: não queremos ouvir de volta

  running = true;
  lastPredictBar = null;   // nova sessão: recomeça a contagem de compassos
  bars.clear();
  els.toggle.textContent = "Parar";
  els.toggle.classList.add("stop");
}

function stop() {
  running = false;
  els.toggle.textContent = "Cantar";
  els.toggle.classList.remove("stop");
  setStatus("Parado");
  if (workletNode) workletNode.disconnect();
  if (mediaStream) mediaStream.getTracks().forEach((t) => t.stop());
  if (audioCtx) audioCtx.close();
  if (ws) ws.close();
  ws = audioCtx = workletNode = mediaStream = null;
}

function handleMessage(msg) {
  switch (msg.type) {
    case "status":
      els.deepseek.textContent = msg.deepseek
        ? "DeepSeek: refino ativo"
        : "DeepSeek: off (só heurística)";
      els.deepseek.className = "badge" + (msg.deepseek ? " on" : "");
      setDeepseekAvailable(msg.deepseek);
      break;
    case "note":
      els.note.textContent = msg.name;
      els.note.style.opacity = Math.max(0.4, msg.confidence);
      break;
    case "key":
      els.key.innerHTML = `<span class="tonic">${msg.tonic} ${msg.mode}</span>` +
        `<span class="conf">confiança ${(msg.confidence * 100).toFixed(0)}%</span>`;
      break;
    case "field":
      renderField(msg);
      break;
    case "chord":
      updateBar(msg);
      break;
    case "predict":
      renderPredict(msg);
      break;
  }
}

// Guarda a última previsão local para o DeepSeek poder sobrescrever com destaque.
let lastPredictBar = null;

function renderPredict(msg) {
  const top = msg.top || [];
  if (!top.length) return;
  // O refino do DeepSeek leva alguns segundos e pode chegar depois de a música
  // já ter virado o compasso. Descarta previsão de compasso anterior ao que
  // está na tela — senão um palpite velho sobrescreveria o atual.
  if (lastPredictBar !== null && msg.bar < lastPredictBar) return;
  const ds = msg.source === "deepseek";
  lastPredictBar = msg.bar;

  const best = top[0];
  const bestPct = best.prob != null ? Math.round(best.prob * 100) : null;

  const alts = top.slice(1).map((p) => {
    const pct = p.prob != null ? Math.round(p.prob * 100) : 0;
    return (
      `<div class="pred-alt">` +
      `<span class="a-cif">${p.cifra}</span>` +
      `<span class="a-grau">${p.roman || ""}</span>` +
      `<span class="bar-bg"><span class="bar-fill" style="width:${pct}%"></span></span>` +
      `<span class="a-pct">${pct ? pct + "%" : ""}</span>` +
      `</div>`
    );
  }).join("");

  // Função harmônica: explica POR QUE esse acorde é esperado.
  const func = best.funcao
    ? `<span class="func"><b>${best.funcao}</b>${best.sensacao ? " — " + best.sensacao : ""}</span>`
    : "";

  els.predict.innerHTML =
    `<div class="pred-main${ds ? " ds" : ""}">` +
      (best.roman ? `<span class="grau">${best.roman}</span>` : "") +
      `<span class="lbl">${ds ? "DeepSeek prevê" : "próximo"}</span>` +
      `<span class="cif">${best.cifra}</span>` +
      (bestPct != null ? `<span class="pct">${bestPct}% provável</span>` : "") +
      func +
    `</div>` +
    (alts ? `<div class="pred-alts">${alts}</div>` : "") +
    (msg.justificativa ? `<div class="pred-why">${msg.justificativa}</div>` : "");
}

function renderField(msg) {
  els.field.innerHTML = "";
  msg.chords.forEach((c) => {
    const div = document.createElement("div");
    div.className = "chip";
    div.innerHTML = `<b>${c.symbol}</b><small>${c.roman}</small>`;
    els.field.appendChild(div);
  });
}

function updateBar(msg) {
  bars.set(msg.bar, {
    cifra: msg.cifra,
    roman: msg.roman,
    provisional: msg.provisional,
    justificativa: msg.justificativa,
  });
  renderBars();
}

function renderBars() {
  els.bars.innerHTML = "";
  const keys = [...bars.keys()].sort((a, b) => a - b);
  for (const k of keys) {
    const b = bars.get(k);
    const div = document.createElement("div");
    div.className = "bar" + (b.provisional ? " provisional" : " confirmed");
    div.innerHTML =
      (b.roman ? `<span class="grau">${b.roman}</span>` : "") +
      `<span class="idx">${k + 1}</span>` +
      `<span class="cif">${b.cifra}</span>` +
      (b.justificativa ? `<span class="why">${b.justificativa}</span>` : "");
    els.bars.appendChild(div);
  }
  els.bars.scrollLeft = els.bars.scrollWidth;
}

els.toggle.addEventListener("click", () => (running ? stop() : start()));

// ---------------------------------------------------------------------------
// Configurações ao vivo
// ---------------------------------------------------------------------------
const cfg = {
  lambda: document.getElementById("lambda"),
  beta: document.getElementById("beta"),
  topK: document.getElementById("topK"),
  beatsPerBar: document.getElementById("beatsPerBar"),
  bpm2: document.getElementById("bpm2"),
  keyMinWeight: document.getElementById("keyMinWeight"),
  keyDecay: document.getElementById("keyDecay"),
  deepseekOn: document.getElementById("deepseekOn"),
  deepseekModel: document.getElementById("deepseekModel"),
};
const vals = {
  lambda: document.getElementById("lambdaVal"),
  beta: document.getElementById("betaVal"),
  topK: document.getElementById("topKVal"),
  beats: document.getElementById("beatsVal"),
  bpm2: document.getElementById("bpm2Val"),
  keyMinWeight: document.getElementById("keyMinWeightVal"),
  keyDecay: document.getElementById("keyDecayVal"),
};

function readConfig() {
  return {
    type: "config",
    bpm: Number(els.bpm.value) || 90,
    beatsPerBar: Number(cfg.beatsPerBar.value),
    lambda: Number(cfg.lambda.value),
    beta: Number(cfg.beta.value),
    topK: Number(cfg.topK.value),
    keyMinWeight: Number(cfg.keyMinWeight.value),
    keyDecay: Number(cfg.keyDecay.value),
    deepseekOn: cfg.deepseekOn.checked,
    deepseekModel: cfg.deepseekModel.value,
  };
}

function sendConfig() {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(readConfig()));
  }
}

function refreshLabels() {
  vals.lambda.textContent = Number(cfg.lambda.value).toFixed(1);
  vals.beta.textContent = Number(cfg.beta.value).toFixed(1);
  vals.topK.textContent = cfg.topK.value;
  vals.beats.textContent = cfg.beatsPerBar.value;
  vals.bpm2.textContent = cfg.bpm2.value;
  vals.keyMinWeight.textContent = Number(cfg.keyMinWeight.value).toFixed(1) + "s";
  vals.keyDecay.textContent = Number(cfg.keyDecay.value).toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
}

// DeepSeek só faz sentido se o servidor tiver chave: liga/desliga os controles.
function setDeepseekAvailable(available) {
  cfg.deepseekOn.disabled = !available;
  cfg.deepseekModel.disabled = !available;
  document.getElementById("dsToggleCfg").classList.toggle("disabled", !available);
  document.getElementById("dsModelCfg").classList.toggle("disabled", !available);
  const lbl = document.getElementById("dsToggleLabel");
  if (!available) {
    cfg.deepseekOn.checked = false;
    lbl.textContent = "indisponível (servidor sem chave da API)";
  } else {
    lbl.textContent = "usar IA para refinar a previsão (chega com atraso)";
    // Fica DESLIGADO por padrão: a latência do LLM não acompanha o tempo real.
  }
}

// Espelha o BPM do topo com o slider do painel (mão dupla).
els.bpm.addEventListener("input", () => {
  cfg.bpm2.value = els.bpm.value;
  refreshLabels();
  sendConfig();
});
cfg.bpm2.addEventListener("input", () => {
  els.bpm.value = cfg.bpm2.value;
  refreshLabels();
  sendConfig();
});

// Todos os demais controles: atualiza rótulo e envia ao mexer.
for (const key of ["lambda", "beta", "topK", "beatsPerBar", "keyMinWeight", "keyDecay", "deepseekOn", "deepseekModel"]) {
  cfg[key].addEventListener("input", () => { refreshLabels(); sendConfig(); });
}

refreshLabels();
