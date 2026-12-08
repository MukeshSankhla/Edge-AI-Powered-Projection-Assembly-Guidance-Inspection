/**
 * ROI (Region of Interest) Crop Box Manager
 * Supports interactive dragging, 8-handle resizing, aspect ratio locks (1:1, 4:3, 16:9),
 * and boundary clamping on the live video stream viewport.
 */

class ROIManager {
  constructor(options) {
    this.wrapper = options.wrapper;         // #viewportWrapper
    this.inner = options.inner;             // #viewportInner
    this.video = options.video;             // #videoStream
    this.overlay = options.overlay;         // #roiOverlay
    this.box = options.box;                 // #roiBox
    this.label = options.label;             // #roiBoxLabel
    this.sizeTag = options.sizeTag;         // #roiSizeTag
    this.onChange = options.onChange || (() => {});

    // Normalized coordinates (0.0 to 1.0)
    this.roi = {
      x: 0.2,
      y: 0.15,
      w: 0.6,
      h: 0.7
    };

    this.aspectRatio = null; // null = free, 1.0 = 1:1, 4/3, 16/9
    this.isFullFrame = false;

    // Dragging state
    this.dragMode = null; // 'move' or handle name e.g. 'tl', 'br', 'r'
    this.dragStart = { x: 0, y: 0 };
    this.initialRoi = { ...this.roi };

    this.sourceResolution = { w: 1280, h: 720 };

    this._bindEvents();
    this.updateDOM();
  }

  setSourceResolution(w, h) {
    if (w > 0 && h > 0) {
      this.sourceResolution = { w, h };
      this.updateDOM();
    }
  }

  setAspectRatio(ratioStr) {
    if (ratioStr === '1:1') {
      this.aspectRatio = 1.0;
    } else if (ratioStr === '4:3') {
      this.aspectRatio = 4 / 3;
    } else if (ratioStr === '16:9') {
      this.aspectRatio = 16 / 9;
    } else {
      this.aspectRatio = null; // freeform
    }

    if (this.aspectRatio !== null) {
      this._enforceAspectRatio();
    }
    this.isFullFrame = false;
    this.updateDOM();
  }

  _enforceAspectRatio() {
    if (this.aspectRatio === null) return;

    const sourceAspect = this.sourceResolution.w / this.sourceResolution.h;
    // In normalized coords: (w * sourceW) / (h * sourceH) = targetRatio
    // Therefore normW / normH = targetRatio / sourceAspect
    const normalizedTargetAspect = this.aspectRatio / sourceAspect;

    let newW = this.roi.w;
    let newH = newW / normalizedTargetAspect;

    if (this.roi.y + newH > 1.0) {
      newH = 1.0 - this.roi.y;
      newW = newH * normalizedTargetAspect;
    }

    if (this.roi.x + newW > 1.0) {
      newW = 1.0 - this.roi.x;
      newH = newW / normalizedTargetAspect;
    }

    this.roi.w = Math.max(0.05, Math.min(1.0, newW));
    this.roi.h = Math.max(0.05, Math.min(1.0, newH));
  }

  resetToFullFrame() {
    this.roi = { x: 0.0, y: 0.0, w: 1.0, h: 1.0 };
    this.aspectRatio = null;
    this.isFullFrame = true;
    this.updateDOM();
  }

  centerCrop(sizeRatio = 0.6) {
    this.isFullFrame = false;
    let w = sizeRatio;
    let h = sizeRatio;

    if (this.aspectRatio !== null) {
      const sourceAspect = this.sourceResolution.w / this.sourceResolution.h;
      const normalizedTargetAspect = this.aspectRatio / sourceAspect;
      h = w / normalizedTargetAspect;
      if (h > 0.9) {
        h = 0.9;
        w = h * normalizedTargetAspect;
      }
    }

    w = Math.min(0.95, w);
    h = Math.min(0.95, h);

    this.roi = {
      x: (1.0 - w) / 2,
      y: (1.0 - h) / 2,
      w: w,
      h: h
    };
    this.updateDOM();
  }

  getNormalized() {
    return { ...this.roi };
  }

  getAbsolutePixels() {
    const sw = this.sourceResolution.w;
    const sh = this.sourceResolution.h;
    return {
      x: Math.round(this.roi.x * sw),
      y: Math.round(this.roi.y * sh),
      w: Math.round(this.roi.w * sw),
      h: Math.round(this.roi.h * sh),
      orig_w: sw,
      orig_h: sh
    };
  }

  updateDOM() {
    if (!this.box) return;

    // Apply percentage positions
    const leftPct = (this.roi.x * 100).toFixed(2);
    const topPct = (this.roi.y * 100).toFixed(2);
    const widthPct = (this.roi.w * 100).toFixed(2);
    const heightPct = (this.roi.h * 100).toFixed(2);

    this.box.style.left = `${leftPct}%`;
    this.box.style.top = `${topPct}%`;
    this.box.style.width = `${widthPct}%`;
    this.box.style.height = `${heightPct}%`;

    const abs = this.getAbsolutePixels();
    const dimText = `${abs.w} × ${abs.h} px`;

    if (this.label) {
      this.label.textContent = this.isFullFrame ? `Full Frame (${dimText})` : `Crop: ${dimText}`;
    }

    if (this.sizeTag) {
      this.sizeTag.textContent = this.isFullFrame ? `Full Frame (${dimText})` : `ROI: ${dimText}`;
    }

    this.onChange(this.roi, abs);
  }

  _bindEvents() {
    // Pointer down on box or handles
    this.box.addEventListener('mousedown', (e) => this._onPointerDown(e));
    this.box.addEventListener('touchstart', (e) => this._onTouchStart(e), { passive: false });

    // Global move and up
    window.addEventListener('mousemove', (e) => this._onPointerMove(e));
    window.addEventListener('mouseup', (e) => this._onPointerUp(e));

    window.addEventListener('touchmove', (e) => this._onTouchMove(e), { passive: false });
    window.addEventListener('touchend', (e) => this._onPointerUp(e));

    // Also support clicking on overlay outside box to start new crop
    this.overlay.addEventListener('mousedown', (e) => {
      if (e.target === this.overlay) {
        this._startNewCrop(e.clientX, e.clientY);
      }
    });

    // Resize observer to keep ROI synced with image element rendering
    if (window.ResizeObserver && this.video) {
      const ro = new ResizeObserver(() => {
        this.updateDOM();
      });
      ro.observe(this.video);
    }
  }

  _getPointerClientPos(e) {
    if (e.touches && e.touches.length > 0) {
      return { x: e.touches[0].clientX, y: e.touches[0].clientY };
    }
    return { x: e.clientX, y: e.clientY };
  }

  _onPointerDown(e) {
    e.stopPropagation();
    e.preventDefault();

    const handle = e.target.getAttribute('data-handle');
    this.dragMode = handle || 'move';

    const pos = this._getPointerClientPos(e);
    this.dragStart = pos;
    this.initialRoi = { ...this.roi };
    this.isFullFrame = false;
  }

  _onTouchStart(e) {
    if (e.touches.length === 1) {
      this._onPointerDown(e);
    }
  }

  _startNewCrop(clientX, clientY) {
    const rect = this.video.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const nx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));

    this.roi = { x: nx, y: ny, w: 0.05, h: 0.05 };
    this.dragMode = 'br'; // expand bottom right
    this.dragStart = { x: clientX, y: clientY };
    this.initialRoi = { ...this.roi };
    this.isFullFrame = false;
    this.updateDOM();
  }

  _onPointerMove(e) {
    if (!this.dragMode) return;
    e.preventDefault();

    const pos = this._getPointerClientPos(e);
    const rect = this.video.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const dxNorm = (pos.x - this.dragStart.x) / rect.width;
    const dyNorm = (pos.y - this.dragStart.y) / rect.height;

    let { x, y, w, h } = this.initialRoi;

    if (this.dragMode === 'move') {
      x = Math.max(0, Math.min(1.0 - w, x + dxNorm));
      y = Math.max(0, Math.min(1.0 - h, y + dyNorm));
      this.roi = { x, y, w, h };
    } else {
      // Handle resizing
      const mode = this.dragMode;
      const minSize = 0.03;

      if (mode.includes('r')) {
        w = Math.max(minSize, Math.min(1.0 - x, w + dxNorm));
      }
      if (mode.includes('l')) {
        const newX = Math.max(0, Math.min(x + w - minSize, x + dxNorm));
        w = w + (x - newX);
        x = newX;
      }
      if (mode.includes('b')) {
        h = Math.max(minSize, Math.min(1.0 - y, h + dyNorm));
      }
      if (mode.includes('t')) {
        const newY = Math.max(0, Math.min(y + h - minSize, y + dyNorm));
        h = h + (y - newY);
        y = newY;
      }

      this.roi = { x, y, w, h };

      if (this.aspectRatio !== null) {
        this._enforceAspectRatio();
      }
    }

    this.updateDOM();
  }

  _onTouchMove(e) {
    if (this.dragMode && e.touches.length === 1) {
      this._onPointerMove(e);
    }
  }

  _onPointerUp() {
    if (this.dragMode) {
      this.dragMode = null;
      // Clamping final values
      this.roi.x = Math.max(0, Math.min(1.0 - this.roi.w, this.roi.x));
      this.roi.y = Math.max(0, Math.min(1.0 - this.roi.h, this.roi.y));
      this.roi.w = Math.max(0.02, Math.min(1.0, this.roi.w));
      this.roi.h = Math.max(0.02, Math.min(1.0, this.roi.h));
      this.updateDOM();
    }
  }
}
