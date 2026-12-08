/**
 * Main Application Logic for ML Dataset Collector Web App
 * Handles camera stream, interactive ROI, prefix & index state,
 * train/test 80:20 ratio tracking, one-click capture, and keyboard shortcuts.
 */

document.addEventListener('DOMContentLoaded', () => {
  // ------------------------------------------------------------------------
  // DOM Elements
  // ------------------------------------------------------------------------
  const videoStream = document.getElementById('videoStream');
  const viewportWrapper = document.getElementById('viewportWrapper');
  const viewportInner = document.getElementById('viewportInner');
  const roiOverlay = document.getElementById('roiOverlay');
  const roiBox = document.getElementById('roiBox');
  const roiBoxLabel = document.getElementById('roiBoxLabel');
  const roiSizeTag = document.getElementById('roiSizeTag');
  const shutterFlash = document.getElementById('shutterFlash');

  const resolutionTag = document.getElementById('resolutionTag');
  const fpsTag = document.getElementById('fpsTag');
  const cameraStatusBadge = document.getElementById('cameraStatusBadge');
  const cameraStatusText = document.getElementById('cameraStatusText');

  // ROI Tools
  const aspectButtons = document.querySelectorAll('[data-aspect]');
  const btnCenterCrop = document.getElementById('btnCenterCrop');
  const btnResetCrop = document.getElementById('btnResetCrop');
  const btnToggleFreeze = document.getElementById('btnToggleFreeze');

  // Split & Ratio Elements
  const radioTrain = document.getElementById('radioTrain');
  const radioTest = document.getElementById('radioTest');
  const labelTrain = document.getElementById('labelTrain');
  const labelTest = document.getElementById('labelTest');
  const badgeTrainCount = document.getElementById('badgeTrainCount');
  const badgeTestCount = document.getElementById('badgeTestCount');

  const checkAutoSplit = document.getElementById('checkAutoSplit');
  const ratioNumbers = document.getElementById('ratioNumbers');
  const ratioStatusBadge = document.getElementById('ratioStatusBadge');
  const ratioTrainFill = document.getElementById('ratioTrainFill');
  const ratioTestFill = document.getElementById('ratioTestFill');
  const trainFillText = document.getElementById('trainFillText');
  const testFillText = document.getElementById('testFillText');
  const statTrainCount = document.getElementById('statTrainCount');
  const statTestCount = document.getElementById('statTestCount');
  const statTotalCount = document.getElementById('statTotalCount');

  // Naming & Index Elements
  const inputPrefix = document.getElementById('inputPrefix');
  const prefixChipsContainer = document.getElementById('prefixChipsContainer');
  const inputIndex = document.getElementById('inputIndex');
  const btnIndexDec = document.getElementById('btnIndexDec');
  const btnIndexInc = document.getElementById('btnIndexInc');
  const selectPadding = document.getElementById('selectPadding');
  const checkAutoIncrement = document.getElementById('checkAutoIncrement');
  const checkClassSubfolder = document.getElementById('checkClassSubfolder');
  const filenamePreview = document.getElementById('filenamePreview');

  // Capture Button & Feedback
  const btnCapture = document.getElementById('btnCapture');
  const lastCaptureCard = document.getElementById('lastCaptureCard');
  const lastCaptureThumb = document.getElementById('lastCaptureThumb');
  const lastCaptureName = document.getElementById('lastCaptureName');
  const lastCaptureMeta = document.getElementById('lastCaptureMeta');
  const btnDeleteLast = document.getElementById('btnDeleteLast');

  // Gallery
  const galleryFilmstrip = document.getElementById('galleryFilmstrip');
  const emptyGalleryNotice = document.getElementById('emptyGalleryNotice');
  const recentBadgeCount = document.getElementById('recentBadgeCount');
  const btnRefreshGallery = document.getElementById('btnRefreshGallery');

  // Modals & Navigation
  const btnCameraSettings = document.getElementById('btnCameraSettings');
  const modalSettings = document.getElementById('modalSettings');
  const btnCloseSettings = document.getElementById('btnCloseSettings');
  const btnCancelSettings = document.getElementById('btnCancelSettings');
  const btnApplyCamera = document.getElementById('btnApplyCamera');
  const inputCameraDevice = document.getElementById('inputCameraDevice');
  const selectResolution = document.getElementById('selectResolution');

  const btnHelp = document.getElementById('btnHelp');
  const modalHelp = document.getElementById('modalHelp');
  const btnCloseHelp = document.getElementById('btnCloseHelp');
  const btnDismissHelp = document.getElementById('btnDismissHelp');
  const toastContainer = document.getElementById('toastContainer');

  // ------------------------------------------------------------------------
  // State
  // ------------------------------------------------------------------------
  let isFrozen = false;
  let lastCapturedRecord = null;
  let cameraInfo = { width: 1280, height: 720, fps: 0, is_mock: false, device: '/dev/video0' };

  // Audio Shutter Effect via Web Audio API (zero audio file dependencies)
  const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  function playShutterSound() {
    try {
      if (audioCtx.state === 'suspended') {
        audioCtx.resume();
      }
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(800, audioCtx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(150, audioCtx.currentTime + 0.08);

      gain.gain.setValueAtTime(0.3, audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.08);

      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start();
      osc.stop(audioCtx.currentTime + 0.09);
    } catch (e) {
      // Audio autoplay policy fallback
    }
  }

  // ------------------------------------------------------------------------
  // Initialize ROI Manager
  // ------------------------------------------------------------------------
  const roiManager = new ROIManager({
    wrapper: viewportWrapper,
    inner: viewportInner,
    video: videoStream,
    overlay: roiOverlay,
    box: roiBox,
    label: roiBoxLabel,
    sizeTag: roiSizeTag,
    onChange: () => {
      updateFilenamePreview();
    }
  });

  // ------------------------------------------------------------------------
  // Filename Formatting & Preview
  // ------------------------------------------------------------------------
  function getSanitizedPrefix() {
    const raw = (inputPrefix.value || 'Cover').trim();
    return raw.replace(/[^a-zA-Z0-9_\-]/g, '_') || 'sample';
  }

  function getFormattedIndex(idx) {
    const padding = parseInt(selectPadding.value, 10);
    const num = parseInt(idx, 10) || 1;
    return padding > 0 ? String(num).padStart(padding, '0') : String(num);
  }

  function getActiveSplit() {
    return radioTest.checked ? 'test' : 'train';
  }

  function updateFilenamePreview() {
    const prefix = getSanitizedPrefix();
    const split = getActiveSplit();
    const idxStr = getFormattedIndex(inputIndex.value);
    const useSub = checkClassSubfolder.checked;

    const fn = `${prefix}_${idxStr}.jpg`;
    const fullPreview = useSub ? `dataset/${split}/${prefix}/${fn}` : `dataset/${split}/${fn}`;

    filenamePreview.textContent = fullPreview;
  }

  // ------------------------------------------------------------------------
  // Split Selection Handlers
  // ------------------------------------------------------------------------
  function setActiveSplit(split) {
    if (split === 'test') {
      radioTest.checked = true;
      radioTrain.checked = false;
      labelTest.classList.add('active');
      labelTrain.classList.remove('active');
    } else {
      radioTrain.checked = true;
      radioTest.checked = false;
      labelTrain.classList.add('active');
      labelTest.classList.remove('active');
    }
    updateFilenamePreview();
  }

  radioTrain.addEventListener('change', () => setActiveSplit('train'));
  radioTest.addEventListener('change', () => setActiveSplit('test'));

  // ------------------------------------------------------------------------
  // Fetch Next Index from Server
  // ------------------------------------------------------------------------
  async function fetchNextIndex() {
    try {
      const prefix = getSanitizedPrefix();
      const split = getActiveSplit();
      const res = await fetch(`/api/next_index?prefix=${encodeURIComponent(prefix)}&split=${split}`);
      if (res.ok) {
        const data = await res.json();
        if (data.next_index) {
          inputIndex.value = data.next_index;
          updateFilenamePreview();
        }
      }
    } catch (e) {
      console.warn('Could not fetch next index:', e);
    }
  }

  // ------------------------------------------------------------------------
  // Fetch Live Ratio & Stats
  // ------------------------------------------------------------------------
  async function updateStats() {
    try {
      const prefix = getSanitizedPrefix();
      const res = await fetch(`/api/stats?prefix=${encodeURIComponent(prefix)}`);
      if (!res.ok) return;

      const data = await res.json();
      renderStats(data);
    } catch (e) {
      console.warn('Error fetching stats:', e);
    }
  }

  function renderStats(data) {
    const pStats = data.prefix_stats || {};
    const trainCount = pStats.train_count || 0;
    const testCount = pStats.test_count || 0;
    const totalCount = pStats.total_count || 0;
    const trainPct = pStats.train_pct || 0;
    const testPct = pStats.test_pct || 0;

    // Badge counts
    badgeTrainCount.textContent = trainCount;
    badgeTestCount.textContent = testCount;
    statTrainCount.textContent = trainCount;
    statTestCount.textContent = testCount;
    statTotalCount.textContent = totalCount;

    // Ratio Bar Fills
    if (totalCount === 0) {
      ratioNumbers.textContent = '0% Train : 0% Test';
      ratioTrainFill.style.width = '80%';
      ratioTestFill.style.width = '20%';
      trainFillText.textContent = '80% (Target)';
      testFillText.textContent = '20% (Target)';
    } else {
      ratioNumbers.textContent = `${trainPct.toFixed(0)}% Train : ${testPct.toFixed(0)}% Test`;
      ratioTrainFill.style.width = `${trainPct}%`;
      ratioTestFill.style.width = `${testPct}%`;
      trainFillText.textContent = trainPct >= 15 ? `${trainPct.toFixed(0)}% Train` : `${trainPct.toFixed(0)}%`;
      testFillText.textContent = testPct >= 15 ? `${testPct.toFixed(0)}% Test` : `${testPct.toFixed(0)}%`;
    }

    // Status Badge & Recommended Split
    const status = data.ratio_status || {};
    ratioStatusBadge.textContent = status.text || 'Target 80:20';
    ratioStatusBadge.className = 'ratio-badge';

    if (status.color === 'optimal') {
      ratioStatusBadge.classList.add('badge-optimal');
    } else if (status.color === 'warning') {
      ratioStatusBadge.classList.add('badge-warning');
    } else {
      ratioStatusBadge.classList.add('badge-info');
    }

    // Auto 80:20 Split: If active, adjust split selection for next capture
    if (checkAutoSplit.checked && status.recommended_split) {
      setActiveSplit(status.recommended_split);
    }
  }

  // ------------------------------------------------------------------------
  // Camera Status Check
  // ------------------------------------------------------------------------
  async function checkCameraStatus() {
    try {
      const res = await fetch('/api/camera_status');
      if (res.ok) {
        cameraInfo = await res.json();
        resolutionTag.textContent = `${cameraInfo.width}x${cameraInfo.height}`;
        fpsTag.textContent = `${cameraInfo.fps} FPS`;

        roiManager.setSourceResolution(cameraInfo.width, cameraInfo.height);

        if (cameraInfo.is_mock) {
          cameraStatusBadge.classList.add('mock');
          cameraStatusText.textContent = `Mock Feed (${cameraInfo.device} not found)`;
        } else {
          cameraStatusBadge.classList.remove('mock');
          cameraStatusText.textContent = `LIVE: ${cameraInfo.device}`;
        }
      }
    } catch (e) {
      cameraStatusText.textContent = 'Disconnected';
    }
  }

  // ------------------------------------------------------------------------
  // Capture Action
  // ------------------------------------------------------------------------
  let isCapturing = false;

  async function captureImage() {
    if (isCapturing) return;
    isCapturing = true;

    btnCapture.disabled = true;

    // Trigger visual shutter flash
    shutterFlash.classList.add('flash');
    setTimeout(() => shutterFlash.classList.remove('flash'), 80);

    // Audio click
    playShutterSound();

    const prefix = getSanitizedPrefix();
    const index = parseInt(inputIndex.value, 10) || 1;
    const split = getActiveSplit();
    const padding = parseInt(selectPadding.value, 10);
    const useSubfolder = checkClassSubfolder.checked;

    const cropBox = roiManager.getNormalized();

    const payload = {
      prefix: prefix,
      index: index,
      split: split,
      crop_box: cropBox,
      normalized: true,
      padding: padding,
      extension: 'jpg',
      use_class_subfolder: useSubfolder
    };

    try {
      const res = await fetch('/api/capture', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.message || 'Capture failed');
      }

      const data = await res.json();
      const img = data.image;
      lastCapturedRecord = img;

      // Update Last Capture Card
      lastCaptureCard.style.display = 'flex';
      lastCaptureThumb.src = `${img.web_url}?t=${Date.now()}`;
      lastCaptureName.textContent = img.filename;
      const cropW = img.crop_box?.w || cameraInfo.width;
      const cropH = img.crop_box?.h || cameraInfo.height;
      const sizeKb = Math.round(img.file_size / 1024);
      lastCaptureMeta.textContent = `${img.split.toUpperCase()} · ${cropW}x${cropH} · ${sizeKb} KB`;

      // Auto-increment index
      if (checkAutoIncrement.checked) {
        inputIndex.value = data.next_index || (index + 1);
      }

      // Update stats and ratio
      if (data.stats) {
        renderStats(data.stats);
      }

      // Prepend to filmstrip gallery
      prependToGallery(img);
      updateFilenamePreview();
      showToast(`Captured ${img.filename} [${split.toUpperCase()}]`, 'success');

    } catch (e) {
      console.error('Capture error:', e);
      showToast(`Capture failed: ${e.message}`, 'danger');
    } finally {
      isCapturing = false;
      btnCapture.disabled = false;
    }
  }

  // ------------------------------------------------------------------------
  // Recent Gallery
  // ------------------------------------------------------------------------
  async function loadRecentGallery() {
    try {
      const res = await fetch('/api/recent');
      if (!res.ok) return;
      const data = await res.json();
      const recent = data.recent || [];

      recentBadgeCount.textContent = `${recent.length} images`;
      galleryFilmstrip.innerHTML = '';

      if (recent.length === 0) {
        galleryFilmstrip.appendChild(emptyGalleryNotice);
        return;
      }

      recent.forEach(img => {
        const item = createGalleryItem(img);
        galleryFilmstrip.appendChild(item);
      });
    } catch (e) {
      console.warn('Could not load gallery:', e);
    }
  }

  function createGalleryItem(img) {
    const div = document.createElement('div');
    div.className = 'gallery-item';
    div.dataset.url = img.web_url;

    const badgeClass = img.split === 'train' ? 'badge-item-train' : 'badge-item-test';

    div.innerHTML = `
      <img src="${img.web_url}?t=${Date.now()}" alt="${img.filename}" loading="lazy">
      <span class="gallery-item-badge ${badgeClass}">${img.split}</span>
      <span class="gallery-item-name" title="${img.filename}">${img.filename}</span>
      <button class="gallery-item-del" title="Delete image">✕</button>
    `;

    // Delete handler
    const delBtn = div.querySelector('.gallery-item-del');
    delBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      deleteImage(img.web_url, div);
    });

    return div;
  }

  function prependToGallery(img) {
    if (emptyGalleryNotice.parentNode === galleryFilmstrip) {
      emptyGalleryNotice.remove();
    }
    const item = createGalleryItem(img);
    galleryFilmstrip.insertBefore(item, galleryFilmstrip.firstChild);

    const count = galleryFilmstrip.querySelectorAll('.gallery-item').length;
    recentBadgeCount.textContent = `${count} images`;
  }

  async function deleteImage(webUrl, domElement) {
    if (!confirm('Are you sure you want to delete this captured image?')) return;

    try {
      const res = await fetch('/api/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: webUrl, prefix: getSanitizedPrefix() })
      });

      if (res.ok) {
        const data = await res.json();
        if (domElement) domElement.remove();
        if (lastCapturedRecord && lastCapturedRecord.web_url === webUrl) {
          lastCaptureCard.style.display = 'none';
        }
        if (data.stats) {
          renderStats(data.stats);
        }
        showToast('Image deleted', 'warning');
      }
    } catch (e) {
      showToast('Failed to delete image', 'danger');
    }
  }

  btnDeleteLast.addEventListener('click', () => {
    if (lastCapturedRecord) {
      deleteImage(lastCapturedRecord.web_url, null);
    }
  });

  // ------------------------------------------------------------------------
  // Event Listeners: ROI Toolbar
  // ------------------------------------------------------------------------
  aspectButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      aspectButtons.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const aspect = btn.getAttribute('data-aspect');
      roiManager.setAspectRatio(aspect);
    });
  });

  btnCenterCrop.addEventListener('click', () => roiManager.centerCrop(0.6));
  btnResetCrop.addEventListener('click', () => {
    aspectButtons.forEach(b => b.classList.remove('active'));
    document.querySelector('[data-aspect="free"]')?.classList.add('active');
    roiManager.resetToFullFrame();
  });

  btnToggleFreeze.addEventListener('click', () => {
    isFrozen = !isFrozen;
    if (isFrozen) {
      videoStream.src = '';
      btnToggleFreeze.textContent = '▶ Resume Feed';
    } else {
      videoStream.src = `/video_feed?t=${Date.now()}`;
      btnToggleFreeze.textContent = '⏸ Pause Feed';
    }
  });

  // ------------------------------------------------------------------------
  // Prefix & Stepper Listeners
  // ------------------------------------------------------------------------
  inputPrefix.addEventListener('input', () => {
    updateFilenamePreview();
    updateStats();
    fetchNextIndex();
  });

  // Quick prefix chips
  prefixChipsContainer.querySelectorAll('.chip').forEach(chip => {
    chip.addEventListener('click', () => {
      prefixChipsContainer.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
      chip.classList.add('active');
      inputPrefix.value = chip.getAttribute('data-prefix');
      updateFilenamePreview();
      updateStats();
      fetchNextIndex();
    });
  });

  btnIndexInc.addEventListener('click', () => {
    const cur = parseInt(inputIndex.value, 10) || 0;
    inputIndex.value = cur + 1;
    updateFilenamePreview();
  });

  btnIndexDec.addEventListener('click', () => {
    const cur = parseInt(inputIndex.value, 10) || 1;
    if (cur > 1) {
      inputIndex.value = cur - 1;
      updateFilenamePreview();
    }
  });

  inputIndex.addEventListener('input', updateFilenamePreview);
  selectPadding.addEventListener('change', updateFilenamePreview);
  checkClassSubfolder.addEventListener('change', updateFilenamePreview);

  btnCapture.addEventListener('click', captureImage);
  btnRefreshGallery.addEventListener('click', loadRecentGallery);

  // ------------------------------------------------------------------------
  // Modals & Settings
  // ------------------------------------------------------------------------
  btnCameraSettings.addEventListener('click', () => {
    modalSettings.classList.add('show');
  });
  btnCloseSettings.addEventListener('click', () => modalSettings.classList.remove('show'));
  btnCancelSettings.addEventListener('click', () => modalSettings.classList.remove('show'));

  btnApplyCamera.addEventListener('click', async () => {
    const dev = inputCameraDevice.value.trim() || '/dev/video0';
    const [wStr, hStr] = selectResolution.value.split('x');
    const w = parseInt(wStr, 10);
    const h = parseInt(hStr, 10);

    btnApplyCamera.disabled = true;
    btnApplyCamera.textContent = 'Reconnecting...';

    try {
      const res = await fetch('/api/reconnect_camera', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ device: dev, width: w, height: h })
      });

      if (res.ok) {
        modalSettings.classList.remove('show');
        showToast('Camera settings applied', 'success');
        setTimeout(() => {
          videoStream.src = `/video_feed?t=${Date.now()}`;
          checkCameraStatus();
        }, 500);
      }
    } catch (e) {
      showToast('Failed to reconnect camera', 'danger');
    } finally {
      btnApplyCamera.disabled = false;
      btnApplyCamera.textContent = 'Apply & Reconnect';
    }
  });

  btnHelp.addEventListener('click', () => modalHelp.classList.add('show'));
  btnCloseHelp.addEventListener('click', () => modalHelp.classList.remove('show'));
  btnDismissHelp.addEventListener('click', () => modalHelp.classList.remove('show'));

  window.addEventListener('click', (e) => {
    if (e.target === modalSettings) modalSettings.classList.remove('show');
    if (e.target === modalHelp) modalHelp.classList.remove('show');
  });

  // ------------------------------------------------------------------------
  // Keyboard Shortcuts
  // ------------------------------------------------------------------------
  window.addEventListener('keydown', (e) => {
    // If user is typing in an input field, do not trigger single-key hotkeys
    const tag = e.target.tagName.toLowerCase();
    if (tag === 'input' || tag === 'select' || tag === 'textarea') {
      if (e.key === 'Enter') {
        e.preventDefault();
        captureImage();
      }
      return;
    }

    if (e.code === 'Space' || e.key === 'Enter') {
      e.preventDefault();
      captureImage();
    } else if (e.key === 't' || e.key === 'T') {
      setActiveSplit('train');
    } else if (e.key === 'e' || e.key === 'E') {
      setActiveSplit('test');
    } else if (e.key === '+' || e.key === '=') {
      btnIndexInc.click();
    } else if (e.key === '-' || e.key === '_') {
      btnIndexDec.click();
    } else if (e.key === 'f' || e.key === 'F') {
      btnResetCrop.click();
    } else if (e.key === 'c' || e.key === 'C') {
      btnCenterCrop.click();
    } else if (e.key === '1') {
      document.querySelector('[data-aspect="1:1"]')?.click();
    } else if (e.key === 'Escape') {
      modalSettings.classList.remove('show');
      modalHelp.classList.remove('show');
    }
  });

  // ------------------------------------------------------------------------
  // Toast Notification Helper
  // ------------------------------------------------------------------------
  function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.innerHTML = `<span>${message}</span>`;
    toastContainer.appendChild(toast);

    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(10px)';
      toast.style.transition = 'all 0.3s ease';
      setTimeout(() => toast.remove(), 300);
    }, 2800);
  }

  // ------------------------------------------------------------------------
  // Startup
  // ------------------------------------------------------------------------
  updateFilenamePreview();
  checkCameraStatus();
  updateStats();
  fetchNextIndex();
  loadRecentGallery();

  // Periodic camera status & FPS polling
  setInterval(checkCameraStatus, 3000);
});
