const imageInput = document.querySelector('#image-input');
const dropZone = document.querySelector('#drop-zone');
const uploadPreview = document.querySelector('#upload-preview');
const previewImage = document.querySelector('#preview-image');
const classifyButton = document.querySelector('#classify-button');
const uploadPane = document.querySelector('#upload-pane');
const cameraPane = document.querySelector('#camera-pane');
const video = document.querySelector('#camera-video');
const canvas = document.querySelector('#camera-canvas');
const cameraStart = document.querySelector('#camera-start');
const cameraScan = document.querySelector('#camera-scan');
const cameraMessage = document.querySelector('#camera-message');
const cameraPlaceholder = document.querySelector('#camera-placeholder');
const cameraLiveLabel = document.querySelector('#camera-live-label');
const modeStatus = document.querySelector('#model-status');
const statusText = document.querySelector('#model-status-text');
const modeNote = document.querySelector('#mode-note');
let selectedFile = null;
let stream = null;
let scanTimer = null;
let requestInFlight = false;
let previewUrl = null;

async function checkHealth() {
  try {
    const response = await fetch('/api/health');
    const health = await response.json();
    if (!response.ok) throw new Error('Model status unavailable');
    modeStatus.dataset.mode = health.mode;
    statusText.textContent = health.model_ready ? 'TRAINED MODEL' : 'DEMO MODE';
    modeNote.textContent = health.model_ready
      ? 'Predictions use the installed image-classification model.'
      : 'Demo heuristic only. Train a CNN model before reporting results.';
  } catch {
    modeStatus.dataset.mode = 'error';
    statusText.textContent = 'API OFFLINE';
    modeNote.textContent = 'The classifier API is not responding.';
  }
}

function switchSource(source) {
  const isCamera = source === 'camera';
  document.querySelectorAll('.source-tab').forEach((tab) => {
    const active = tab.dataset.source === source;
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-selected', String(active));
  });
  uploadPane.hidden = isCamera;
  cameraPane.hidden = !isCamera;
  stopLiveScan();
  if (!isCamera) stopCamera();
}

document.querySelectorAll('.source-tab').forEach((tab) => {
  tab.addEventListener('click', () => switchSource(tab.dataset.source));
});

function setFile(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    showError('Choose a supported image file.');
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showError('Image is too large. The maximum is 10 MB.');
    return;
  }
  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  dropZone.classList.add('hidden');
  uploadPreview.classList.remove('hidden');
  classifyButton.disabled = false;
  resetResult();
}

imageInput.addEventListener('change', () => setFile(imageInput.files[0]));
dropZone.addEventListener('dragover', (event) => {
  event.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', (event) => {
  event.preventDefault();
  dropZone.classList.remove('drag-over');
  setFile(event.dataTransfer.files[0]);
});
document.querySelector('#clear-image').addEventListener('click', () => {
  selectedFile = null;
  imageInput.value = '';
  uploadPreview.classList.add('hidden');
  dropZone.classList.remove('hidden');
  classifyButton.disabled = true;
  resetResult();
});
classifyButton.addEventListener('click', () => selectedFile && classify(selectedFile));

async function startCamera() {
  if (stream) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    cameraMessage.textContent = 'Camera access is not available in this browser. Use localhost or HTTPS.';
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false });
    video.srcObject = stream;
    cameraPlaceholder.classList.add('hidden');
    cameraLiveLabel.classList.remove('hidden');
    cameraStart.textContent = 'Camera enabled';
    cameraScan.disabled = false;
    cameraMessage.textContent = 'Live preview ready.';
  } catch (error) {
    cameraMessage.textContent = error.name === 'NotAllowedError'
      ? 'Camera permission was denied. Allow access in browser settings.'
      : 'Could not open the camera. Check that it is connected and available.';
  }
}

function stopCamera() {
  stopLiveScan();
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
  cameraPlaceholder.classList.remove('hidden');
  cameraLiveLabel.classList.add('hidden');
  cameraStart.textContent = 'Enable camera';
  cameraScan.disabled = true;
}

cameraStart.addEventListener('click', startCamera);
cameraScan.addEventListener('click', async () => {
  if (scanTimer) {
    stopLiveScan();
    cameraMessage.textContent = 'Live scan paused.';
    return;
  }
  await startCamera();
  if (!stream) return;
  cameraScan.innerHTML = 'Stop live scan <span class="button-arrow" aria-hidden="true">×</span>';
  cameraMessage.textContent = 'Sampling a frame every 1.5 seconds.';
  scanTimer = window.setInterval(scanFrame, 1500);
  scanFrame();
});

function stopLiveScan() {
  if (scanTimer) window.clearInterval(scanTimer);
  scanTimer = null;
  cameraScan.innerHTML = 'Start live scan <span class="button-arrow" aria-hidden="true">↗</span>';
  if (stream) cameraMessage.textContent = 'Live preview ready.';
}

async function scanFrame() {
  if (!stream || requestInFlight || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  if (!canvas.width || !canvas.height) return;
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.88));
  if (blob) await classify(new File([blob], 'camera-frame.jpg', { type: 'image/jpeg' }), true);
}

async function classify(file, live = false) {
  if (requestInFlight) return;
  requestInFlight = true;
  setBusy(true, live ? 'SCANNING LIVE FRAME' : 'ANALYZING IMAGE');
  const formData = new FormData();
  formData.append('image', file, file.name || 'camera-frame.jpg');
  try {
    const response = await fetch('/api/predict', { method: 'POST', body: formData });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Could not classify this image.');
    showResult(result);
  } catch (error) {
    showError(error.message || 'The classifier API could not be reached.');
  } finally {
    requestInFlight = false;
    setBusy(false);
  }
}

function setBusy(busy, label = 'ANALYZING IMAGE') {
  classifyButton.disabled = busy || !selectedFile;
  if (busy) setResultState(label, '');
}

function showResult(result) {
  const label = result.label;
  document.querySelector('#result-label').innerHTML = `${escapeHtml(label)}<span>.</span>`;
  document.querySelector('#result-confidence').innerHTML = `${Math.round(result.confidence * 100)}<small>%</small>`;
  document.querySelector('#result-swatch').className = `result-swatch ${label}`;
  const mode = result.mode === 'trained-model' ? 'TRAINED CNN MODEL' : 'DEMO HEURISTIC · NOT ML';
  setResultState(mode, 'done');
  document.querySelector('#result-note').textContent = `${result.image_size.width} × ${result.image_size.height} px · ${mode === 'TRAINED CNN MODEL' ? 'Model inference' : 'Visual estimate only'}`;
  document.querySelector('#prediction-list').innerHTML = result.top_predictions.map((item) => `
    <div class="prediction-row">
      <span>${escapeHtml(item.label)}</span>
      <span class="prediction-track"><span class="prediction-fill ${item.label}" style="width:${Math.round(item.confidence * 100)}%"></span></span>
      <span class="prediction-value">${Math.round(item.confidence * 100)}%</span>
    </div>`).join('');
}

function showError(message) {
  setResultState('ANALYSIS FAILED', 'error');
  document.querySelector('#result-note').textContent = message;
}

function resetResult() {
  document.querySelector('#result-label').innerHTML = 'Awaiting<br>sample<span>.</span>';
  document.querySelector('#result-confidence').innerHTML = '--<small>%</small>';
  document.querySelector('#result-swatch').className = 'result-swatch';
  document.querySelector('#result-note').textContent = 'Submit an image to begin analysis.';
  document.querySelector('#prediction-list').replaceChildren();
  setResultState('WAITING FOR IMAGE', '');
}

function setResultState(text, state) {
  const element = document.querySelector('#result-state');
  element.textContent = text;
  element.dataset.state = state;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[character]);
}

window.addEventListener('pagehide', stopCamera);
checkHealth();
