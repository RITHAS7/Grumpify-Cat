"use strict";

const $ = (id) => document.getElementById(id);
const MAX_BYTES = 10 * 1024 * 1024;
const MAX_PIXELS = 20_000_000;
const ACCEPTED = new Set(["image/jpeg", "image/png", "image/webp"]);
const state = {
  source: null, crop: null, draft: null, originalUrl: null, generatedUrl: null,
  busy: false, ready: false, loading: false, cropBusy: false, example: false
};

function message(text = "", error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
}
function cropMessage(text = "") {
  $("crop-message").textContent = text;
  $("crop-message").classList.toggle("error", Boolean(text));
}
function direction() {
  return document.querySelector('input[name="direction"]:checked').value;
}
function revoke(url) {
  if (url?.startsWith("blob:")) URL.revokeObjectURL(url);
}
function setView(slider) {
  const enabled = slider && Boolean(state.generatedUrl);
  if (state.example) $("result-meta").textContent = enabled ? "Drag to compare." : "Select a screen to enlarge.";
  $("side-panel").hidden = enabled;
  $("slider-panel").hidden = !enabled;
  $("side-view").setAttribute("aria-pressed", String(!enabled));
  $("slider-view").setAttribute("aria-pressed", String(enabled));
}
function reveal(value) {
  $("compare-range").value = value;
  $("compare-range").setAttribute("aria-valuetext", value + "% original");
  $("compare-stage").style.setProperty("--reveal", value + "%");
}
function syncControls() {
  const blocked = state.busy || state.loading;
  $("generate").disabled = !state.crop || !state.ready || blocked;
  for (const id of ["choose-file", "file-input", "recrop", "clear"]) $(id).disabled = blocked;
  document.querySelectorAll('input[name="direction"]').forEach(el => el.disabled = blocked);
  $("slider-view").disabled = !state.generatedUrl || state.busy;
  $("generate-label").textContent = state.busy ? "Generating…" : "Generate image";
  $("generate-arrow").hidden = state.busy;
  $("spinner").hidden = !state.busy;
  $("result-busy").hidden = !state.busy || Boolean(state.generatedUrl);
  $("result-empty").hidden = state.busy || Boolean(state.generatedUrl);
  $("result-screen").disabled = !state.generatedUrl || state.busy;
  $("result-screen").setAttribute("aria-busy", String(state.busy));
  $("dropzone").setAttribute("aria-disabled", String(blocked));
}

function setPhoto(id, url) {
  if (url) $(id).src = url;
  else $(id).removeAttribute("src");
}
function setOriginal(url, size) {
  revoke(state.originalUrl);
  state.originalUrl = url;
  setPhoto("original", url);
  setPhoto("compare-before", url);
  $("original").hidden = !url;
  $("original-empty").hidden = Boolean(url);
  $("original-screen").closest("figure").classList.toggle("is-on", Boolean(url));
  $("original-screen").setAttribute("aria-label", url ? "Enlarge original image" : "Choose a photo");
  $("input-dimensions").textContent = size ? size + " × " + size : "Square crop";
  $("preview-title").textContent = state.example ? "Example preview" : "Your preview";
  const chosen = Boolean(state.crop);
  $("file-info").hidden = $("clear").hidden = !chosen;
  $("dropzone").classList.toggle("selected", chosen);
  $("choose-file").querySelector("strong").textContent = chosen ? "Change photo" : "Choose a photo";
  setPhoto("thumb", chosen ? url : null);
  $("file-name").title = $("file-name").textContent = state.source?.name || "";
  $("crop-size").textContent = chosen ? size + " × " + size + " PNG" : "";
}
function setResult(url, meta = "", dimensions = "256 × 256") {
  revoke(state.generatedUrl);
  state.generatedUrl = url;
  setPhoto("result", url);
  setPhoto("compare-after", url);
  $("result").hidden = !url;
  $("result-screen").closest("figure").classList.toggle("is-on", Boolean(url));
  $("slider-panel").querySelector(".tv-cabinet").classList.toggle("is-on", Boolean(url));
  $("output-dimensions").textContent = dimensions;
  $("result-meta").textContent = meta;
  const link = $("download");
  if (url) link.href = url;
  else link.removeAttribute("href");
  const name = direction() === "A2B" ? "grumpified-cat" : "degrumpified-cat";
  link.download = name + (state.example ? "-example.png" : ".png");
  link.setAttribute("aria-disabled", String(!url));
  link.tabIndex = url ? 0 : -1;
  $("download-label").textContent = state.example ? "Save example" : "Download PNG";
  if (!url) setView(false);
  else if (state.example && !$("slider-panel").hidden) setView(true);
  reveal(50);
  syncControls();
}

// Saved examples never become uploads. Only a confirmed crop can be sent to the API.
function showExamples(enabled = document.querySelector(".studio").dataset.examples === "true") {
  state.example = enabled;
  const path = "/examples/" + direction();
  setOriginal(enabled ? path + "-original.png" : null, enabled ? 256 : null);
  setResult(enabled ? path + "-translated.png" : null, enabled ? "Select a screen to enlarge." : "");
}
for (const id of ["original", "result"]) {
  $(id).addEventListener("error", () => {
    if (state.example) showExamples(false);
  });
}
$("clear").addEventListener("click", () => {
  state.source = state.crop = null;
  setView(false);
  message();
  showExamples();
  $("choose-file").focus();
});
async function checkHealth() {
  state.ready = false;
  syncControls();
  $("health").className = "status";
  $("health-text").textContent = "Connecting…";
  $("retry-health").hidden = true;
  try {
    const res = await fetch("/health", {
      cache: "no-store",
      signal: AbortSignal.timeout(8000)
    });
    if (!res.ok) throw new Error("Health request failed");
    const data = await res.json();
    if (data.status !== "ready") throw new Error("Model not ready");
    state.ready = true;
    $("health").classList.add("ready");
    $("health-text").textContent = String(data.device || "CPU").toUpperCase() + " ready";
  } catch {
    state.ready = false;
    $("health").classList.add("offline");
    $("health-text").textContent = "Offline";
    $("retry-health").hidden = false;
  }
  syncControls();
}

function validateFile(file) {
  if (!file) throw new Error("Choose an image first.");
  if (file.type && !ACCEPTED.has(file.type)) {
    throw new Error("Choose a JPG, PNG or WebP image.");
  }
  if (!file.size || file.size > MAX_BYTES) {
    throw new Error("Image must be nonempty and no larger than 10 MiB.");
  }
}

// A selected source is decoded once and kept for subsequent recrops.
// Its temporary object URL is released when decoding completes.
async function selectFile(file) {
  if (state.busy || state.loading || document.querySelector("dialog[open]")) return;
  try { validateFile(file); }
  catch (err) { message(err.message, true); return; }
  state.loading = true;
  syncControls();
  message("Opening image…");
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    if (!image.naturalWidth || !image.naturalHeight ||
        image.naturalWidth * image.naturalHeight > MAX_PIXELS) {
      throw new Error("Image exceeds the 20 megapixel limit.");
    }
    message();
    openCrop({ image, name: file.name }, null);
  } catch (err) {
    message(err.name === "EncodingError" ? "Cannot open this image. Try another file." : err.message, true);
  } finally {
    revoke(url);
    state.loading = false;
    syncControls();
  }
}

// Crop coordinates are in source pixels, not CSS pixels.
// The square always remains within the source image.
function bounds() {
  const d = state.draft;
  const w = d.source.image.naturalWidth, h = d.source.image.naturalHeight;
  const side = Math.min(w, h) / d.zoom;
  return { w, h, side };
}
function clampCrop() {
  const d = state.draft;
  const { w, h, side } = bounds();
  d.x = Math.min(w - side / 2, Math.max(side / 2, d.x));
  d.y = Math.min(h - side / 2, Math.max(side / 2, d.y));
}
function drawCrop() {
  if (!state.draft) return;
  clampCrop();
  const { source, x, y, zoom } = state.draft;
  const { side } = bounds();
  const canvas = $("crop-canvas");
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(source.image, x-side/2, y-side/2, side, side,
    0, 0, canvas.width, canvas.height);
  $("zoom").value = zoom;
  $("zoom-value").value = zoom.toFixed(1) + "×";
}
function centerCrop() {
  const draft = state.draft;
  draft.zoom = 1;
  draft.x = draft.source.image.naturalWidth / 2;
  draft.y = draft.source.image.naturalHeight / 2;
  drawCrop();
}
function openCrop(source, existing) {
  state.draft = { source, zoom: 1, x: source.image.naturalWidth / 2,
    y: source.image.naturalHeight / 2 };
  if (existing) Object.assign(state.draft, existing);
  cropMessage();
  $("crop-dialog").returnValue = "";
  $("crop-dialog").showModal();
  drawCrop();
  $("crop-canvas").focus();
}
function cancelCrop() {
  if (state.cropBusy) return;
  $("crop-dialog").close("cancel");
}
$("crop-dialog").addEventListener("cancel", (event) => {
  if (state.cropBusy) event.preventDefault();
});
$("crop-dialog").addEventListener("close", () => {
  state.draft = null;
  pointers.clear();
  if (state.crop && !$("recrop").disabled) $("recrop").focus();
  else $("choose-file").focus();
});

// Track up to two fingers. Keep the source pixel under their midpoint stationary
// while zooming, and translate the crop when the midpoint moves.
const pointers = new Map();
const canvas = $("crop-canvas");
function gesture() {
  const [a, b = a] = pointers.values();
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, span: Math.hypot(a.x - b.x, a.y - b.y) };
}
canvas.addEventListener("pointerdown", e => {
  if (!state.draft || state.cropBusy || pointers.size === 2 || e.button !== 0) return;
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
});
canvas.addEventListener("pointermove", e => {
  if (!pointers.has(e.pointerId) || !state.draft || state.cropBusy) return;
  const prev = gesture();
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  const next = gesture();
  const rect = canvas.getBoundingClientRect();
  const cx = rect.x + rect.width / 2, cy = rect.y + rect.height / 2;
  const scale = bounds().side / rect.width;
  const draft = state.draft;
  if (prev.span > 1) draft.zoom = Math.max(1, Math.min(5, draft.zoom * next.span / prev.span));
  const newScale = bounds().side / rect.width;
  draft.x += (prev.x - cx) * scale - (next.x - cx) * newScale;
  draft.y += (prev.y - cy) * scale - (next.y - cy) * newScale;
  drawCrop();
});
for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
  canvas.addEventListener(event, e => pointers.delete(e.pointerId));
}
$("crop-canvas").addEventListener("keydown", (e) => {
  if (!state.draft || state.cropBusy) return;
  const signs = { ArrowLeft: [-1,0], ArrowRight:[1,0], ArrowUp:[0,-1], ArrowDown:[0,1] };
  if (!signs[e.key]) return;
  e.preventDefault();
  const step = bounds().side * (e.shiftKey ? 0.1 : 0.02);
  const [dx, dy] = signs[e.key];
  state.draft.x -= dx * step; state.draft.y -= dy * step;
  drawCrop();
});
$("zoom").addEventListener("input", e => {
  if (state.draft && !state.cropBusy) { state.draft.zoom = Number(e.target.value); drawCrop(); }
});
$("reset-crop").addEventListener("click", () => { if (state.draft && !state.cropBusy) centerCrop(); });
$("cancel-crop").addEventListener("click", cancelCrop);
$("close-crop").addEventListener("click", cancelCrop);

function setCropBusy(flag) {
  state.cropBusy = flag;
  for (const id of ["apply-crop", "cancel-crop", "close-crop", "reset-crop", "zoom"]) $(id).disabled = flag;
  $("apply-crop").textContent = flag ? "Preparing…" : "Use crop";
}
$("apply-crop").addEventListener("click", async () => {
  if (!state.draft || state.cropBusy) return;
  setCropBusy(true);
  cropMessage();
  try {
    clampCrop();
    const { source, x, y, zoom } = state.draft;
    const { side } = bounds();
    // Cap transfer resolution: the backend ultimately resizes to 256x256.
    const size = Math.max(1, Math.min(1024, Math.round(side)));
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, size, size);
    ctx.drawImage(source.image, x-side/2, y-side/2, side, side, 0, 0, size, size);
    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob(b => b ? resolve(b) : reject(new Error("Crop could not be encoded.")), "image/png");
    });
    if (blob.size > MAX_BYTES) throw new Error("Cropped image is too large.");
    state.example = false;
    state.source = source;
    state.crop = { blob, size, x, y, zoom };
    setOriginal(URL.createObjectURL(blob), size);
    setResult(null);
    message();
    $("crop-dialog").close("applied");
  } catch (err) {
    cropMessage(err.message || "Crop failed.");
  } finally {
    setCropBusy(false);
    syncControls();
  }
});

$("choose-file").addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) selectFile(file);
});
$("recrop").addEventListener("click", () => {
  if (!state.source || !state.crop || state.busy) return;
  const { x, y, zoom } = state.crop;
  openCrop(state.source, { x, y, zoom });
});
let dragDepth = 0;
$("dropzone").addEventListener("dragenter", e => {
  e.preventDefault();
  dragDepth++;
  if (!state.busy && !state.loading) $("dropzone").classList.add("dragging");
});
$("dropzone").addEventListener("dragover", e => {
  e.preventDefault();
  e.dataTransfer.dropEffect = state.busy || state.loading ? "none" : "copy";
});
$("dropzone").addEventListener("dragleave", e => {
  e.preventDefault();
  dragDepth = Math.max(0, dragDepth-1);
  if (!dragDepth) $("dropzone").classList.remove("dragging");
});
$("dropzone").addEventListener("drop", e => {
  e.preventDefault();
  dragDepth = 0;
  $("dropzone").classList.remove("dragging");
  if (e.dataTransfer.files.length !== 1) {
    message("Drop one image at a time.", true); return;
  }
  selectFile(e.dataTransfer.files[0]);
});
// Prevent the browser from navigating to dropped files outside the upload area.
window.addEventListener("dragover", e => { if (e.dataTransfer.types.includes("Files")) e.preventDefault(); });
window.addEventListener("drop", e => { if (e.dataTransfer.files.length) e.preventDefault(); });

window.addEventListener("paste", e => {
  const image = Array.from(e.clipboardData?.files || []).find(f => ACCEPTED.has(f.type));
  if (image) selectFile(image);
});
document.querySelectorAll('input[name="direction"]').forEach(el => {
  el.addEventListener("change", () => {
    message();
    if (state.crop) setResult(null);
    else showExamples();
  });
});
$("side-view").addEventListener("click", () => setView(false));
$("slider-view").addEventListener("click", () => setView(true));
$("compare-range").addEventListener("input", e => reveal(e.target.value));

function enlarge(after) {
  const url = after ? state.generatedUrl : state.originalUrl;
  if (!url) return;
  const label = after ? "Generated" : "Original";
  $("large-title").textContent = (state.example ? "Example · " : "") + label;
  $("large-image").alt = label + " cat portrait";
  $("large-image").src = url;
  $("large-switch").hidden = !state.generatedUrl || state.busy;
  $("large-before").setAttribute("aria-pressed", String(!after));
  $("large-after").setAttribute("aria-pressed", String(after));
  if (!$("large-preview").open) $("large-preview").showModal();
}
$("original-screen").addEventListener("click", () => {
  if (state.originalUrl) enlarge(false);
  else $("choose-file").click();
});
$("result-screen").addEventListener("click", () => enlarge(true));
$("large-before").addEventListener("click", () => enlarge(false));
$("large-after").addEventListener("click", () => enlarge(true));
$("large-preview").addEventListener("keydown", e => {
  if (!$("large-switch").hidden && ["ArrowLeft", "ArrowRight"].includes(e.key)) {
    e.preventDefault();
    enlarge(e.key === "ArrowRight");
  }
});
// A native dialog also receives clicks on its backdrop. Exclude the inner padding.
$("large-preview").addEventListener("click", event => {
  const dialog = event.currentTarget;
  if (event.target !== dialog) return;
  const { left, right, top, bottom } = dialog.getBoundingClientRect();
  if (event.clientX < left || event.clientX > right ||
      event.clientY < top || event.clientY > bottom) {
    dialog.close();
  }
});
$("close-large").addEventListener("click", () => $("large-preview").close());
$("large-preview").addEventListener("close", () => $("large-image").removeAttribute("src"));

async function responseError(res) {
  try {
    const data = await res.json();
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail)) return data.detail.map(x => x.msg || "Invalid request").join(". ");
    if (typeof data.error === "string") return data.error;
  } catch { /* Fall back to status for non-JSON responses. */ }
  return "Translation failed (HTTP " + res.status + ").";
}

$("generate").addEventListener("click", async () => {
  if (!state.crop || !state.ready || state.busy || state.loading) return;
  state.busy = true;
  syncControls();
  message();
  const started = performance.now();
  try {
    const form = new FormData();
    form.append("image", state.crop.blob, "cropped.png");
    form.append("direction", direction());
    const res = await fetch("/translate", { method: "POST", body: form, signal: AbortSignal.timeout(120000) });
    if (!res.ok) {
      if (res.status === 503) checkHealth();
      throw new Error(await responseError(res));
    }
    const blob = await res.blob();
    if (blob.type !== "image/png" || !blob.size) throw new Error("The server did not return a PNG.");
    const url = URL.createObjectURL(blob);
    const image = new Image();
    try {
      image.src = url;
      await image.decode();
    } catch {
      revoke(url);
      throw new Error("The generated image could not be opened.");
    }
    const seconds = ((performance.now() - started) / 1000).toFixed(2);
    setResult(url, "Generated in " + seconds + " s", image.naturalWidth + " × " + image.naturalHeight);
    if ($("large-preview").open) enlarge(false);
    else if (matchMedia("(max-width: 880px)").matches) {
      const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
      document.querySelector(".workspace").scrollIntoView({ block: "nearest", behavior: reduceMotion ? "instant" : "smooth" });
    }
  } catch (err) {
    let text = err.message;
    if (err.name === "TimeoutError") text = "Translation timed out. Try again.";
    if (err.name === "TypeError") {
      text = "Cannot reach the local server. Check that FastAPI is running.";
      checkHealth();
    }
    message(text, true);
  } finally {
    state.busy = false;
    syncControls();
    if ($("large-preview").open) $("large-switch").hidden = !state.generatedUrl;
  }
});
$("retry-health").addEventListener("click", checkHealth);
window.addEventListener("pagehide", e => {
  if (!e.persisted) {
    revoke(state.originalUrl);
    revoke(state.generatedUrl);
  }
});
showExamples();
checkHealth();
