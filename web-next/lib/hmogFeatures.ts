// HMOG four-modal capture normalisation, mirrored verbatim from the
// Python training pipeline so the browser emits exactly the values the
// trained encoders expect.
//
// Source of truth:
//   - src/data/hmog_loader.py       — touch (n,6) and IMU (n,4) layouts,
//                                      imu_decimate, raw pressure/size.
//   - src/data/bbmas_tablet_loader.py — _norm_dt, _norm_d, _touch_state_for,
//                                      which hmog_loader imports unchanged.
//
// This module is intentionally dependency-free (pure math + pure array
// transforms + plain data types) so the numeric-parity harness can compile
// and run it standalone under Node against the Python loader.
//
// HMOG vs the BB-MAS tablet path (lib/tabletKeys.ts): the touch row keeps
// pressure and contact_size RAW here (the server's train-only
// ClipMinMaxScaler handles their scaling); the tablet loader pre-divided
// pressure/area by _PRESSURE_DENOM / _TOUCH_AREA_DENOM. Do NOT reintroduce
// those denominators for the HMOG path — hmog_loader._extract_touch_features
// passes pressure and size straight through.

// log1p(1000) — _LOG_DT_DENOM in the loaders. Identical to tabletKeys.LOG_DT_DENOM.
export const LOG_DT_DENOM = Math.log1p(1000.0);
// log1p(2000) — _LOG_D_DENOM in bbmas_tablet_loader.
export const LOG_D_DENOM = Math.log1p(2000.0);

// Browser DeviceMotionEvent.rotationRate is deg/s; HMOG Gyroscope is rad/s.
export const DEG_TO_RAD = Math.PI / 180;

// Touch state passthrough column (kept LAST in the touch row): 1=down,
// 2=move, 3=up. Mirrors bbmas_tablet_loader._TOUCH_{DOWN,MOVE,UP}. id 0 is
// the PAD slot handled downstream (TOUCH_STATE_VOCAB_SIZE = 4).
export const TOUCH_STATE = { DOWN: 1, MOVE: 2, UP: 3 } as const;
export type TouchStateId = (typeof TOUCH_STATE)[keyof typeof TOUCH_STATE];

// Target IMU sample rate after decimation. HMOG trains on ~100 Hz decimated
// by imu_decimate=4 -> ~25 Hz (configs/hmog_{accel,gyro}.yaml). Browser
// devicemotion is variable (often ~60 Hz), so we resample by wall time to
// land near this rate; see decimateImu.
export const TARGET_IMU_HZ = 25;
export const IMU_MIN_INTERVAL_MS = 1000 / TARGET_IMU_HZ; // 40 ms

/**
 * Log-scale inter-sample time normalisation, identical to `_norm_dt` in
 * src/data/bbmas_tablet_loader.py: 0 for non-positive dt, otherwise
 * log1p(dt_ms) / log1p(1000).
 */
export function normDt(dtMs: number): number {
  if (dtMs <= 0.0) return 0.0;
  return Math.log1p(dtMs) / LOG_DT_DENOM;
}

/**
 * Signed-log displacement normalisation, identical to `_norm_d` in
 * src/data/bbmas_tablet_loader.py: 0 at exactly 0, otherwise
 * sign(d) * log1p(|d|) / log1p(2000).
 */
export function normD(d: number): number {
  if (d === 0.0) return 0.0;
  const s = d > 0.0 ? 1.0 : -1.0;
  return s * (Math.log1p(Math.abs(d)) / LOG_D_DENOM);
}

/** deg/s -> rad/s for one rotationRate axis (null/undefined -> 0). */
export function gyroDegToRad(deg: number | null | undefined): number {
  return deg == null ? 0 : deg * DEG_TO_RAD;
}

// ---- raw sample shapes ------------------------------------------------------

/** One captured touch point (pre-normalisation). Time in ms (monotonic). */
export interface RawTouchSample {
  t: number; // performance.now() ms
  x: number; // clientX (CSS px) — see domain-gap note in the report
  y: number; // clientY (CSS px)
  pressure: number; // PointerEvent.pressure, kept RAW
  size: number; // contact size proxy (max of width/height, px), kept RAW
  state: TouchStateId;
}

/** One captured IMU sample (pre-normalisation). x/y/z RAW in target units. */
export interface RawImuSample {
  t: number; // performance.now() ms
  x: number;
  y: number;
  z: number;
}

// ---- feature extractors (mirror hmog_loader) --------------------------------

/**
 * Build the (n,6) touch matrix, mirroring
 * hmog_loader._extract_touch_features exactly.
 *
 * Row layout: [normDt(dt), normD(dx), normD(dy), pressure, size, state].
 * `events` MUST be in time order (capture order). The first row has
 * dt = dx = dy = 0; pressure and size pass through RAW.
 */
export function extractTouchFeatures(events: RawTouchSample[]): number[][] {
  const rows: number[][] = [];
  let prevT: number | null = null;
  let prevX = 0;
  let prevY = 0;
  for (const e of events) {
    let dt: number;
    let dx: number;
    let dy: number;
    if (prevT === null) {
      dt = 0.0;
      dx = 0.0;
      dy = 0.0;
    } else {
      dt = Math.max(e.t - prevT, 0.0);
      dx = e.x - prevX;
      dy = e.y - prevY;
    }
    rows.push([normDt(dt), normD(dx), normD(dy), e.pressure, e.size, e.state]);
    prevT = e.t;
    prevX = e.x;
    prevY = e.y;
  }
  return rows;
}

/**
 * Build the (n,4) IMU matrix, mirroring hmog_loader._extract_imu_features
 * exactly. Row layout: [normDt(dt), x, y, z] with RAW axes. `events` MUST
 * already be decimated/time-ordered (see decimateImu); the first row has
 * dt = 0.
 */
export function extractImuFeatures(events: RawImuSample[]): number[][] {
  const rows: number[][] = [];
  let prevT: number | null = null;
  for (const e of events) {
    const dt = prevT === null ? 0.0 : Math.max(e.t - prevT, 0.0);
    rows.push([normDt(dt), e.x, e.y, e.z]);
    prevT = e.t;
  }
  return rows;
}

/**
 * Resample a raw IMU stream toward ~TARGET_IMU_HZ by wall time.
 *
 * hmog_loader decimates a clean ~100 Hz grid by a fixed stride of 4 to reach
 * ~25 Hz. Browser devicemotion is variable-rate (commonly ~60 Hz and not a
 * clean multiple of 25), so a fixed count stride would not land on 25 Hz.
 * Instead we keep the first sample and then the next sample that reaches a
 * fixed 1000/target-Hz grid boundary, advancing the grid past each kept
 * sample (catch-up) so a stall does not cause a burst. On a steady 60 Hz
 * stream this yields alternating ~33/50 ms gaps averaging ~40 ms, i.e.
 * dt_norm centred near the ~25 Hz training value. The exact realised rate is
 * device-dependent and MUST be checked on-device.
 */
export function decimateImu<T extends { t: number }>(
  samples: T[],
  targetHz: number = TARGET_IMU_HZ,
): T[] {
  if (samples.length === 0) return [];
  const interval = 1000 / targetHz;
  const out: T[] = [samples[0]];
  let nextBoundary = samples[0].t + interval;
  for (let i = 1; i < samples.length; i++) {
    const s = samples[i];
    if (s.t >= nextBoundary) {
      out.push(s);
      do {
        nextBoundary += interval;
      } while (nextBoundary <= s.t);
    }
  }
  return out;
}
