"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import {
  DEG_TO_RAD,
  IMU_MIN_INTERVAL_MS,
  extractImuFeatures,
  type RawImuSample,
} from "./hmogFeatures";

// DeviceMotion capture for the HMOG four-modal mobile path. Emits two IMU
// streams that mirror hmog_loader's accel/gyro rows [dt_norm, x, y, z]:
//
//   accel: acceleration INCLUDING gravity in m/s^2. NOTE: the hmog_loader
//     docstring calls this channel "gravity-subtracted", but that is wrong for
//     the shipped data — sampled real sessions have |a| ~ 9.2 m/s^2 and the
//     trained accel scaler's z band is [3.34, 10.50], i.e. gravity IS present.
//     Emitting gravity-removed accel saturates that channel to 0 (verified via
//     the scaler-saturation check), so we send accelerationIncludingGravity
//     (the raw Android accelerometer HMOG actually recorded). The
//     gravity-removed `acceleration` field is only a degraded fallback when the
//     gravity-included one is unavailable.
//   gyro: angular velocity in rad/s. Browser rotationRate is deg/s, so each
//     axis is multiplied by pi/180. The alpha/beta/gamma -> x/y/z axis and
//     sign mapping is a domain gap (flagged for on-device testing).
//
// Both streams are resampled to ~25 Hz (TARGET_IMU_HZ) to match the training
// decimation (imu_decimate=4 from ~100 Hz), so dt_norm and window content
// line up with the encoders. dt between kept samples (hence dt_norm) is
// computed by extractImuFeatures, exactly as in Python.
//
// Secure context is required: modern Android Chrome and iOS Safari only fire
// `devicemotion` over HTTPS, and iOS 13+ additionally needs a
// user-gesture-triggered DeviceMotionEvent.requestPermission().

export type MotionPermission =
  | "unsupported"
  | "prompt"
  | "granted"
  | "denied";

interface DeviceMotionEventStatic {
  requestPermission?: () => Promise<"granted" | "denied">;
}

// Cap on retained decimated samples per stream (~25 Hz -> ~160 s of buffer).
const MAX_ROWS = 4096;

export interface DeviceMotionState {
  supported: boolean;
  permission: MotionPermission;
  count: number; // decimated accel samples
  gyroCount: number; // decimated gyro samples
  start: () => Promise<void>;
  stop: () => void;
  clear: () => void;
  // Accelerometer rows [dt_norm, ax, ay, az], gravity-INCLUDED, ~25 Hz.
  getAccelFeatures: () => number[][];
  // Gyroscope rows [dt_norm, gx, gy, gz], rad/s, ~25 Hz.
  getGyroFeatures: () => number[][];
}

function detectSupported(): boolean {
  if (typeof window === "undefined") return false;
  if (typeof (window as { DeviceMotionEvent?: unknown }).DeviceMotionEvent === "undefined") {
    return false;
  }
  // Insecure contexts never deliver motion events on modern browsers.
  return window.isSecureContext !== false;
}

export function useDeviceMotion(): DeviceMotionState {
  // Stored samples are already gravity-removed / rad-converted and decimated
  // to ~25 Hz; getAccel/GyroFeatures run the exact hmog_loader row builder.
  const accelRef = useRef<RawImuSample[]>([]);
  const gyroRef = useRef<RawImuSample[]>([]);
  // Shared decimation grid: accel and gyro arrive on the same event, so one
  // fixed-interval gate keeps both streams at the same cadence.
  const nextBoundaryRef = useRef<number | null>(null);
  const listeningRef = useRef(false);

  const [count, setCount] = useState(0);
  const [gyroCount, setGyroCount] = useState(0);
  const [supported, setSupported] = useState(false);
  const [permission, setPermission] = useState<MotionPermission>("unsupported");

  // Detect support after mount so SSR output stays deterministic.
  useEffect(() => {
    const ok = detectSupported();
    setSupported(ok);
    setPermission(ok ? "prompt" : "unsupported");
  }, []);

  // Acceleration for this event (gravity INCLUDED to match HMOG training), or
  // null if the event carries no usable acceleration. The gravity-removed
  // `acceleration` field is a degraded fallback only.
  const accelSample = useCallback(
    (e: DeviceMotionEvent): { x: number; y: number; z: number } | null => {
      const inc = e.accelerationIncludingGravity;
      if (inc && inc.x != null && inc.y != null && inc.z != null) {
        return { x: inc.x, y: inc.y, z: inc.z };
      }
      const lin = e.acceleration;
      if (lin && lin.x != null && lin.y != null && lin.z != null) {
        return { x: lin.x, y: lin.y, z: lin.z };
      }
      return null;
    },
    [],
  );

  const handleMotion = useCallback(
    (e: DeviceMotionEvent) => {
      const acc = accelSample(e);
      // Gyro: rotationRate deg/s -> rad/s. W3C axis convention: beta≈x,
      // gamma≈y, alpha≈z (mapping/sign is a flagged domain gap).
      const r = e.rotationRate;
      const hasGyro =
        !!r && (r.alpha != null || r.beta != null || r.gamma != null);
      if (!acc && !hasGyro) return;

      const t = performance.now();
      // Fixed-interval decimation grid shared by both streams.
      const boundary = nextBoundaryRef.current;
      let keep: boolean;
      if (boundary == null) {
        keep = true;
        nextBoundaryRef.current = t + IMU_MIN_INTERVAL_MS;
      } else if (t >= boundary) {
        keep = true;
        let nb = boundary;
        do {
          nb += IMU_MIN_INTERVAL_MS;
        } while (nb <= t);
        nextBoundaryRef.current = nb;
      } else {
        keep = false;
      }
      if (!keep) return;

      if (acc) {
        const rows = accelRef.current;
        rows.push({ t, x: acc.x, y: acc.y, z: acc.z });
        if (rows.length > MAX_ROWS) rows.splice(0, rows.length - MAX_ROWS);
        setCount(rows.length);
      }
      if (hasGyro && r) {
        const rows = gyroRef.current;
        rows.push({
          t,
          x: (r.beta ?? 0) * DEG_TO_RAD,
          y: (r.gamma ?? 0) * DEG_TO_RAD,
          z: (r.alpha ?? 0) * DEG_TO_RAD,
        });
        if (rows.length > MAX_ROWS) rows.splice(0, rows.length - MAX_ROWS);
        setGyroCount(rows.length);
      }
    },
    [accelSample],
  );

  const start = useCallback(async () => {
    if (!detectSupported()) {
      setSupported(false);
      setPermission("unsupported");
      return;
    }
    const ctor = (window as unknown as { DeviceMotionEvent: DeviceMotionEventStatic })
      .DeviceMotionEvent;
    // iOS 13+: explicit permission, must be called from a user gesture.
    if (typeof ctor.requestPermission === "function") {
      try {
        const res = await ctor.requestPermission();
        if (res !== "granted") {
          setPermission("denied");
          return;
        }
      } catch {
        setPermission("denied");
        return;
      }
    }
    if (!listeningRef.current) {
      window.addEventListener("devicemotion", handleMotion);
      listeningRef.current = true;
    }
    setPermission("granted");
  }, [handleMotion]);

  const stop = useCallback(() => {
    if (listeningRef.current) {
      window.removeEventListener("devicemotion", handleMotion);
      listeningRef.current = false;
    }
  }, [handleMotion]);

  const clear = useCallback(() => {
    accelRef.current = [];
    gyroRef.current = [];
    nextBoundaryRef.current = null;
    setCount(0);
    setGyroCount(0);
  }, []);

  const getAccelFeatures = useCallback(
    () => extractImuFeatures(accelRef.current),
    [],
  );
  const getGyroFeatures = useCallback(
    () => extractImuFeatures(gyroRef.current),
    [],
  );

  // Detach the listener on unmount.
  useEffect(() => {
    return () => {
      if (listeningRef.current) {
        window.removeEventListener("devicemotion", handleMotion);
        listeningRef.current = false;
      }
    };
  }, [handleMotion]);

  return {
    supported,
    permission,
    count,
    gyroCount,
    start,
    stop,
    clear,
    getAccelFeatures,
    getGyroFeatures,
  };
}
