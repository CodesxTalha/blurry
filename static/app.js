// Blurry front end: talks to the local FastAPI backend in app.py.
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const PRESETS = {
  balanced: { block_size: 10, blur_strength: 6, margin: 10, feather: 6, pad_frames: 0 },
  strong:   { block_size: 15, blur_strength: 8, margin: 25, feather: 8, pad_frames: 1 },
  max:      { block_size: 22, blur_strength: 10, margin: 45, feather: 10, pad_frames: 2 },
};
const SLIDERS = ["block_size", "blur_strength", "margin", "feather", "pad_frames", "crf", "edge_margin_px"];

const state = { settings: {}, defaults: {}, video: null, frames: [], sel: 1,
                previewBusy: false, previewAgain: false, previewTimer: null, processing: false };

/* ---------------- helpers ---------------- */
async function api(url, body) {
  const opts = body instanceof FormData ? { method: "POST", body }
    : body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(url, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const detail = typeof data.detail === "string" ? data.detail
      : data.detail?.message || data.message;
    throw new Error(detail || `Request failed (${r.status})`);
  }
  return data;
}
const show = (el, on = true) => el.classList.toggle("hidden", !on);
const fmtTime = (s) => { s = Math.max(0, Math.round(s)); const m = Math.floor(s / 60); return m ? `${m}m ${s % 60}s` : `${s}s`; };
function showError(msg) { $("#error-text").textContent = msg; show($("#error")); }
function setStep(n) {
  $$(".steps li").forEach((li) => {
    const k = +li.dataset.step;
    li.classList.toggle("active", k === n);
    li.classList.toggle("done", k < n);
  });
}
function view(name) {
  show($("#dropzone"), name === "drop");
  show($("#uploading"), name === "uploading");
  show($("#editor"), name === "editor");
  show($("#processing"), name === "processing");
  show($("#result"), name === "result");
  setStep({ drop: 1, uploading: 1, editor: 2, processing: 3, result: 3 }[name]);
  show($("#error"), false);
}

/* ---------------- settings controls ---------------- */
const LABELS = {
  block_size: (v) => `${v}%`,
  blur_strength: (v) => `${v}`,
  margin: (v) => (+v ? `+${v}%` : "Exact face"),
  feather: (v) => (+v ? `${v}%` : "Off"),
  pad_frames: (v) => (+v ? `±${v} frames` : "Off"),
  crf: (v) => (v <= 16 ? "Best" : v <= 20 ? "High" : v <= 24 ? "Medium" : "Small"),
  edge_margin_px: (v) => `${v} px`,
};

function paintSlider(id) {
  const el = $("#" + id), v = +el.value;
  el.style.setProperty("--fill", `${((v - el.min) / (el.max - el.min)) * 100}%`);
  $(`#${id}-out`).textContent = LABELS[id](v);
  if (id === "block_size") show($("#pixel-warn"), v < 8);
}

function applySettingsToUI() {
  const s = state.settings;
  SLIDERS.forEach((id) => { $("#" + id).value = s[id]; paintSlider(id); });
  $$(".effect").forEach((b) => b.setAttribute("aria-checked", b.dataset.effect === s.effect));
  $$(".control[data-for]").forEach((c) => show(c, c.dataset.for === s.effect));
  const mask = s.mask === "oval" ? "face" : (s.mask || "face");
  $$("#mask-seg button").forEach((b) => b.setAttribute("aria-checked", b.dataset.mask === mask));
  $("#hands").checked = !!s.hands;
  const hs = s.hand_shape || "full";
  show($("#hand-seg"), !!s.hands);
  $$("#hand-seg button").forEach((b) => b.setAttribute("aria-checked", b.dataset.hand === hs));
  $("#hand-note").textContent = !s.hands ? "Also anonymize hands."
    : hs === "full" ? "Solid area per hand. Steady on fast motion."
    : "Follows each finger. Can flicker on fast motion.";
  $$(".control[data-mask-for]").forEach((c) => show(c, c.dataset.maskFor === mask));
  $("#mask-note").textContent = mask === "head"
    ? "Hair and face, cut at the chin. Slower."
    : "The exact face edge, forehead to chin.";
  const known = $$("#swatches button").some((b) => b.dataset.color.toLowerCase() === s.color.toLowerCase());
  $$("#swatches button").forEach((b) => b.setAttribute("aria-checked", b.dataset.color.toLowerCase() === s.color.toLowerCase()));
  $(".custom-color").classList.toggle("active", !known);
  $("#color").value = s.color;
  $("#sticker-img").src = "/api/sticker-image?path=" + encodeURIComponent(s.sticker || "");
  markPreset();
}

function markPreset() {
  const s = state.settings;
  const match = Object.entries(PRESETS).find(([, p]) => Object.entries(p).every(([k, v]) => +s[k] === v));
  $$("#presets button").forEach((b) => b.setAttribute("aria-checked", !!match && b.dataset.preset === match[0]));
  $("#preset-note").textContent = match
    ? { balanced: "Recommended for most videos.", strong: "Stronger effect, wider coverage.", max: "Heaviest effect, widest coverage." }[match[0]]
    : "Custom";
}

function change(patch, { instant = false } = {}) {
  Object.assign(state.settings, patch);
  applySettingsToUI();
  schedulePreview(instant ? 0 : 180);
}

SLIDERS.forEach((id) => {
  const el = $("#" + id);
  el.addEventListener("input", () => {
    state.settings[id] = +el.value;
    paintSlider(id);
    markPreset();
    if (id !== "crf") schedulePreview(180);  // quality doesn't change the preview
  });
});
$$(".effect").forEach((b) => b.addEventListener("click", () => change({ effect: b.dataset.effect }, { instant: true })));
$$("#mask-seg button").forEach((b) => b.addEventListener("click", () => change({ mask: b.dataset.mask }, { instant: true })));
$("#hands").addEventListener("change", (e) => change({ hands: e.target.checked }, { instant: true }));
$$("#hand-seg button").forEach((b) => b.addEventListener("click", () => change({ hand_shape: b.dataset.hand }, { instant: true })));
$$("#presets button").forEach((b) => b.addEventListener("click", () => change(PRESETS[b.dataset.preset], { instant: true })));
$$("#swatches button").forEach((b) => b.addEventListener("click", () => change({ color: b.dataset.color }, { instant: true })));
$("#color").addEventListener("input", (e) => change({ color: e.target.value }));
$("#reset").addEventListener("click", () => change({ ...state.defaults, sticker: null }, { instant: true }));

$("#sticker-input").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  try { const r = await api("/api/sticker", fd); change({ sticker: r.path }, { instant: true }); }
  catch (err) { showError(err.message); }
  e.target.value = "";
});
$("#sticker-reset").addEventListener("click", () => change({ sticker: null }, { instant: true }));

/* ---------------- upload ---------------- */
const dz = $("#dropzone");
["dragenter", "dragover"].forEach((ev) => window.addEventListener(ev, (e) => {
  e.preventDefault();
  if (!state.processing && !$("#dropzone").classList.contains("hidden")) dz.classList.add("drag");
}));
["dragleave", "drop"].forEach((ev) => window.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
window.addEventListener("drop", (e) => {
  const f = e.dataTransfer?.files?.[0];
  if (f && !state.processing) uploadFile(f);
});
$("#file-input").addEventListener("change", (e) => { if (e.target.files[0]) uploadFile(e.target.files[0]); e.target.value = ""; });
$("#change-video").addEventListener("click", () => $("#file-input").click());
$("#new-video").addEventListener("click", () => $("#file-input").click());

function uploadFile(file) {
  view("uploading");
  $("#upload-text").textContent = `Uploading ${file.name}...`;
  $("#upload-bar").style.width = "0%";
  const fd = new FormData(); fd.append("file", file);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/upload");
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) $("#upload-bar").style.width = `${(e.loaded / e.total) * 100}%`; };
  xhr.upload.onload = () => { $("#upload-text").textContent = "Reading video..."; };
  xhr.onload = async () => {
    let data = {};
    try { data = JSON.parse(xhr.responseText); } catch {}
    if (xhr.status !== 200) { view(state.video ? "editor" : "drop"); showError(data.detail || "Upload failed."); return; }
    state.video = data;
    $("#file-name").textContent = data.name;
    $("#file-info").textContent = `${data.width}×${data.height} · ${fmtTime(data.duration)} · ${data.frames.toLocaleString()} frames · ${Math.round(data.fps)} fps`;
    $("#upload-text").textContent = "Preparing preview...";
    state.frames = []; state.sel = 1;
    await runPreview();
    view("editor");
    $("#process").disabled = false;
    $("#process-hint").textContent = "Creates a new file. The original is not modified.";
  };
  xhr.onerror = () => { view("drop"); showError("Upload failed - is the Blurry app still running?"); };
  xhr.send(fd);
}

/* ---------------- preview ---------------- */
function schedulePreview(delay) {
  if (!state.video) return;
  clearTimeout(state.previewTimer);
  state.previewTimer = setTimeout(runPreview, delay);
}

async function runPreview() {
  if (!state.video) return;
  if (state.previewBusy) { state.previewAgain = true; return; }  // coalesce rapid changes
  state.previewBusy = true;
  show($("#preview-loading"));
  try {
    const r = await api("/api/preview", { video_id: state.video.video_id, settings: state.settings });
    state.frames = r.frames;
    if (state.sel >= r.frames.length) state.sel = r.frames.length - 1;
    renderThumbs();
    showFrame(state.sel);
    const missing = r.frames.filter((f) => !f.face).length;
    $("#preview-note").textContent = missing
      ? `No face in ${missing} of ${r.frames.length} samples. The export checks every frame.`
      : "Drag across the preview to compare.";
  } catch (err) {
    showError(err.message);
  } finally {
    state.previewBusy = false;
    show($("#preview-loading"), false);
    if (state.previewAgain) { state.previewAgain = false; runPreview(); }
  }
}

function renderThumbs() {
  const names = ["Start", "Middle", "End"];
  $("#thumbs").innerHTML = "";
  state.frames.forEach((f, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "thumb" + (i === state.sel ? " active" : "");
    b.setAttribute("role", "tab"); b.setAttribute("aria-selected", i === state.sel);
    b.innerHTML = `<img alt=""><span>${names[i] || "Frame"} · ${fmtTime(f.time)}</span>${f.face ? "" : '<i class="nf" title="No face found"></i>'}`;
    b.querySelector("img").src = f.after;
    b.addEventListener("click", () => { state.sel = i; renderThumbs(); showFrame(i); });
    $("#thumbs").appendChild(b);
  });
}

function showFrame(i) {
  const f = state.frames[i];
  if (!f) return;
  $("#img-before").src = f.before;
  $("#img-after").src = f.after;
  show($("#noface"), !f.face);
  if (state.video) {
    $("#compare").style.aspectRatio = `${state.video.width} / ${state.video.height}`;
    $("#compare").style.setProperty("--ar", state.video.width / state.video.height);
  }
}

$("#compare-range").addEventListener("input", (e) => $("#compare").style.setProperty("--pos", `${e.target.value}%`));

/* ---------------- process ---------------- */
const PHASES = [["Detecting", "detect"], ["Finding hands", "detect"], ["Reusing", "detect"], ["Tracking", "clean"], ["Rendering", "render"], ["Adding audio", "mux"], ["Done", "done"]];

function setPanelEnabled(on) {
  $$("#panel input, #panel button").forEach((el) => { el.disabled = !on; });
  $("#panel").classList.toggle("busy", !on);
  $("#change-video").disabled = !on;
}

$("#process").addEventListener("click", async () => {
  if (!state.video || state.processing) return;
  state.processing = true;
  setPanelEnabled(false);
  view("processing");
  $("#proc-name").textContent = state.video.name;
  $$("#phases li").forEach((li) => li.className = "");
  updateProgress(0, "Starting");
  try {
    const { job_id } = await api("/api/process", { video_id: state.video.video_id, settings: state.settings });
    const t0 = Date.now();
    while (true) {
      await new Promise((r) => setTimeout(r, 500));
      const j = await api("/api/job/" + job_id);
      updateProgress(j.progress, j.message, (Date.now() - t0) / 1000);
      if (j.done) {
        if (j.error) throw new Error(j.error);
        showResult(j, (Date.now() - t0) / 1000);
        break;
      }
    }
  } catch (err) {
    view("editor");
    showError(err.message);
  } finally {
    state.processing = false;
    setPanelEnabled(true);
  }
});

function updateProgress(p, msg, elapsed = 0) {
  $("#proc-bar").style.width = `${p * 100}%`;
  $("#proc-pct").textContent = `${Math.floor(p * 100)}%`;
  $("#proc-eta").textContent = p > 0.03 && p < 1 ? `about ${fmtTime((elapsed / p) * (1 - p))} left` : "";
  const phase = (PHASES.find(([k]) => (msg || "").startsWith(k)) || [])[1];
  if (!phase) return;
  const order = ["detect", "clean", "render", "mux", "done"];
  const idx = order.indexOf(phase);
  $$("#phases li").forEach((li) => {
    const k = order.indexOf(li.dataset.phase);
    li.className = k < idx ? "done" : k === idx ? "active" : "";
  });
}

function showResult(j, seconds) {
  const s = j.stats, url = "/outputs/" + encodeURIComponent(j.output);
  view("result");
  $("#result-video").src = url + "?t=" + Date.now();
  $("#download").href = url + "?download=1";
  $("#download").setAttribute("download", j.output);
  const coverage = s.uncertain
    ? `${s.uncertain.toLocaleString()} hard-to-see frames received extra coverage.`
    : "Every face was tracked in every frame.";
  const timing = s.timings
    ? ` Face ${fmtTime(s.timings.face_detection)}, hands ${fmtTime(s.timings.hand_detection)}, tracking ${fmtTime(s.timings.tracking)}, render ${fmtTime(s.timings.rendering)}, encode ${fmtTime(s.timings.encode)}, audio ${fmtTime(s.timings.audio_mux)}.`
    : "";
  $("#result-status").textContent = coverage + timing;
  const chips = [
    ["Frames", s.frames.toLocaleString()],
    ["Faces tracked", s.faces],
    ["Extra coverage", s.uncertain.toLocaleString()],
    ["Speed", `${Math.round(s.fps)} fps`],
    ["Took", fmtTime(seconds)],
  ];
  $("#stats").innerHTML = chips.map(([k, v]) => `<div class="stat"><b>${v}</b>${k}</div>`).join("");
  $("#saved-path").textContent = `Saved to outputs/${j.output}`;
}

$("#back-to-edit").addEventListener("click", () => view("editor"));
$("#error-close").addEventListener("click", () => show($("#error"), false));

/* ---------------- init ---------------- */
(async function init() {
  try {
    const c = await api("/api/config");
    state.settings = { ...c.defaults, ...c.settings };
    state.defaults = c.defaults;
    if (state.settings.sticker && state.settings.sticker.endsWith("assets/sticker.png")) state.settings.sticker = null;
  } catch (err) {
    showError("Couldn't load settings: " + err.message);
  }
  applySettingsToUI();
  view("drop");
})();
