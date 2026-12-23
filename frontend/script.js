const $ = (selector) => document.querySelector(selector);
const API_BASE = window.location.protocol === "file:" || window.location.port !== "8000" ? "http://127.0.0.1:8000" : "";
const api = (path, options = {}) => fetch(`${API_BASE}${path}`, { headers: { "Content-Type": "application/json" }, ...options });
let latestDownloadUrl = null;

function showToast(message, error = false) {
  const toast = $("#toast"); toast.textContent = message; toast.style.borderColor = error ? "#d89a9a" : "#bfd0e7"; toast.classList.add("show"); clearTimeout(showToast.timer); showToast.timer = setTimeout(() => toast.classList.remove("show"), 3600);
}
function connectRange(id, outputId, format = (value) => value) {
  const input = $(`#${id}`); const output = $(`#${outputId}`); const update = () => { output.textContent = format(input.value); }; input.addEventListener("input", update); update();
}
connectRange("epochs", "epochs-value"); connectRange("context", "context-value"); connectRange("length", "length-value"); connectRange("temperature", "temperature-value", (value) => Number(value).toFixed(1)); connectRange("tempo", "tempo-value");

async function loadDataset() {
  const response = await api("/api/health"); if (!response.ok) throw new Error("Backend health check failed"); const data = await response.json();
  $("#server-status").textContent = "Engine online"; $("#total-files").textContent = data.dataset.total_files; $("#usable-files").textContent = data.dataset.usable_files; $("#rejected-files").textContent = data.dataset.rejected_files; $("#device").textContent = data.device.toUpperCase();
  const select = $("#seed-file"); select.innerHTML = '<option value="">First available composition</option>'; data.dataset.files.filter((file) => file.status === "valid").forEach((file) => { const option = document.createElement("option"); option.value = file.name; option.textContent = file.name; select.appendChild(option); });
  $("#generation-message").textContent = data.model_checkpoint ? "Checkpoint ready. Configure the controls and generate music." : "Train the model first to enable generation.";
}
function formatBytes(bytes) { return bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KB`; }
async function loadGenerated() {
  const response = await api("/api/generated"); if (!response.ok) throw new Error("Could not load generated music"); const files = (await response.json()).files; const list = $("#music-list");
  if (!files.length) { list.innerHTML = '<div class="empty-state"><div class="empty-icon">∿</div><h3>No compositions yet</h3><p>Generate your first piece to see it here.</p></div>'; return; }
  list.innerHTML = files.map((file) => `<div class="music-row"><div class="music-main"><div class="music-art">♫</div><div><div class="music-name">${file.filename}</div><div class="music-meta">${new Date(file.created_at).toLocaleString()} · ${formatBytes(file.size_bytes)} · MIDI</div></div></div><a class="download-link" href="${API_BASE}${file.download_url}" download>Download MIDI</a></div>`).join("");
}
async function trainModel() {
  const button = $("#train-button"); button.disabled = true; $("#training-status").textContent = "Starting training..."; $("#training-progress").style.width = "2%";
  try { const response = await api("/api/train", { method: "POST", body: JSON.stringify({ epochs: Number($("#epochs").value), sequence_length: Number($("#context").value) }) }); const data = await response.json(); if (!response.ok) throw new Error(data.detail || "Training could not start");
    const poll = async () => { const status = await (await api("/api/training")).json(); const percent = status.epochs ? Math.round(status.epoch / status.epochs * 100) : 0; $("#training-progress").style.width = `${percent}%`; $("#training-status").textContent = status.message || "Training in progress"; $("#training-loss").textContent = status.loss == null ? "" : `Epoch ${status.epoch}/${status.epochs} · loss ${Number(status.loss).toFixed(3)}`; if (status.status === "running") return setTimeout(poll, 800); button.disabled = false; if (status.status === "complete") showToast("Training complete — checkpoint saved."); else showToast(status.error || "Training failed", true); }; await poll();
  } catch (error) { button.disabled = false; showToast(error.message, true); }
}
async function generateMusic() {
  const button = $("#generate-button"); button.disabled = true; button.textContent = "Generating..."; $("#generation-message").textContent = "Sampling note patterns from the LSTM...";
  try { const response = await api("/api/generate", { method: "POST", body: JSON.stringify({ generated_length: Number($("#length").value), temperature: Number($("#temperature").value), tempo: Number($("#tempo").value), seed_file: $("#seed-file").value || null }) }); const data = await response.json(); if (!response.ok) throw new Error(data.detail || "Generation failed"); latestDownloadUrl = `${API_BASE}${data.download_url}`; $("#play-button").disabled = false; $("#download-button").disabled = false; $("#generation-message").textContent = `Generated ${data.generated_events} events. Press Play Music or download the MIDI.`; $("#generation-message").classList.add("success"); showToast("New MIDI composition generated."); await loadGenerated(); } catch (error) { $("#generation-message").textContent = error.message; showToast(error.message, true); } finally { button.disabled = false; button.textContent = "Generate Music"; }
}
$("#train-button").addEventListener("click", trainModel); $("#generate-button").addEventListener("click", generateMusic); $("#refresh-button").addEventListener("click", () => loadGenerated().catch((error) => showToast(error.message, true)));
$("#download-button").addEventListener("click", () => { if (latestDownloadUrl) window.location.href = latestDownloadUrl; });
$("#play-button").addEventListener("click", () => showToast("MIDI files need a MIDI-capable player or DAW for audio playback."));
window.addEventListener("load", () => Promise.all([loadDataset(), loadGenerated()]).catch((error) => { $("#server-status").textContent = "Engine offline"; showToast(error.message, true); }));
