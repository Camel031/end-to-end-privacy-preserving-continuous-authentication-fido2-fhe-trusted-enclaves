// Browser-side touch-trajectory capture for the HMOG four-modal mobile
// path. Produces the (n,6) touch matrix
//   [dt_norm, dx_norm, dy_norm, pressure_raw, contact_size_raw, state]
// that the touch encoder expects (configs/hmog_touch.yaml, num_features 6,
// key_vocab_size 4 = PAD+down/move/up), via extractTouchFeatures in
// hmogFeatures.ts (the exact mirror of hmog_loader._extract_touch_features).
//
// We capture Pointer Events (pointerdown/move/up) rather than legacy Touch
// Events so a single code path covers touch, pen and mouse. Only the primary
// active pointer is tracked (HMOG writing sessions are single-finger). Moves
// are recorded only while that pointer is down.
//
// Domain gaps (documented; require on-device calibration — see the task
// report): PointerEvent.pressure is [0,1] (typically 0.5 on devices without
// a force sensor, 0 on release), whereas HMOG Pressure is raw Android units
// (and is nearly constant in HMOG anyway); contact size uses the pointer's
// width/height in CSS px as a raw proxy; x/y are CSS px, not device px, so
// dx/dy magnitudes differ from HMOG by roughly the device-pixel ratio.

import {
  extractTouchFeatures,
  TOUCH_STATE,
  type RawTouchSample,
  type TouchStateId,
} from "./hmogFeatures";

export class MobileTouchRecorder {
  private buffer: RawTouchSample[] = [];
  private listeners = new Set<(count: number) => void>();
  private maxBufferSize: number;
  private activePointerId: number | null = null;

  constructor(maxBufferSize = 1024) {
    this.maxBufferSize = maxBufferSize;
  }

  onCountChange(cb: (count: number) => void): () => void {
    this.listeners.add(cb);
    return () => {
      this.listeners.delete(cb);
    };
  }

  private notify(): void {
    for (const cb of this.listeners) cb(this.buffer.length);
  }

  private push(sample: RawTouchSample): void {
    this.buffer.push(sample);
    if (this.buffer.length > this.maxBufferSize) {
      this.buffer.splice(0, this.buffer.length - this.maxBufferSize);
    }
    this.notify();
  }

  private sampleFrom(e: PointerEvent, state: TouchStateId): RawTouchSample {
    // Contact-size proxy: the larger of the pointer's contact box sides.
    // Falls back to 0 when the platform does not report a contact area.
    const size = Math.max(e.width || 0, e.height || 0);
    return {
      t: performance.now(),
      x: e.clientX,
      y: e.clientY,
      pressure: e.pressure,
      size,
      state,
    };
  }

  handlePointerDown = (e: PointerEvent): void => {
    // Track only the first active pointer; ignore extra fingers.
    if (this.activePointerId !== null) return;
    this.activePointerId = e.pointerId;
    this.push(this.sampleFrom(e, TOUCH_STATE.DOWN));
  };

  handlePointerMove = (e: PointerEvent): void => {
    if (e.pointerId !== this.activePointerId) return;
    this.push(this.sampleFrom(e, TOUCH_STATE.MOVE));
  };

  handlePointerUp = (e: PointerEvent): void => {
    if (e.pointerId !== this.activePointerId) return;
    this.push(this.sampleFrom(e, TOUCH_STATE.UP));
    this.activePointerId = null;
  };

  handlePointerCancel = (e: PointerEvent): void => {
    if (e.pointerId !== this.activePointerId) return;
    // No UP row on cancel (gesture stolen by scroll/pan); just release.
    this.activePointerId = null;
  };

  count(): number {
    return this.buffer.length;
  }

  clear(): void {
    this.buffer = [];
    this.activePointerId = null;
    this.notify();
  }

  /**
   * Emit the (n,6) touch matrix. When `windowSize` is given, only the most
   * recent N raw points are used and deltas are recomputed from the window
   * start (so the first row of the window has dt=dx=dy=0), matching how the
   * keystroke recorder windows.
   */
  getFeatures(windowSize?: number): number[][] {
    const events =
      typeof windowSize === "number"
        ? this.buffer.slice(-windowSize)
        : this.buffer.slice();
    return extractTouchFeatures(events);
  }
}
