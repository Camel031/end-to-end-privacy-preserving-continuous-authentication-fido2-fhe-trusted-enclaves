"use client";

import { useEffect, useRef, useState } from "react";

import { Button } from "@/components/Button";
import { MobileKeystrokeRecorder } from "@/lib/keystrokes";
import { MobileTouchRecorder } from "@/lib/touchCapture";
import { useDeviceMotion } from "@/lib/useDeviceMotion";
import type { MobileSample } from "@/lib/api";
import { cn } from "@/lib/cn";

// Combined capture for the HMOG four-modal mobile path: a native
// soft-keyboard textarea (keystroke), DeviceMotion accelerometer + gyroscope
// (gravity-removed accel and rad/s gyro, resampled to ~25 Hz), and a
// pointer-based touch-trajectory recorder. Keystroke + accel must both be
// non-empty before a sample can be submitted (the /enroll/mobile and
// /authenticate/mobile endpoints reject an empty matrix on those modalities);
// touch + gyro are attached opportunistically when captured and are omitted
// from the request when empty (the server accepts them as optional).

export interface MobileCapturePadHandle {
  // Returns { keystrokeFeatures, accelFeatures, touchFeatures?, gyroFeatures? }
  // once keystroke + accel both have data; null otherwise. `keystrokeWindow`
  // trims the keystroke matrix to the most recent N events (verify probe).
  getSample(keystrokeWindow?: number): MobileSample | null;
  clear(): void;
  keystrokeCount(): number;
  accelCount(): number;
  gyroCount(): number;
  touchCount(): number;
}

interface MobileCapturePadProps {
  minKeystrokes?: number;
  minAccel?: number;
  placeholder?: string;
  rows?: number;
  onReadyChange?: (ready: boolean) => void;
  onReady?: (handle: MobileCapturePadHandle) => void;
}

function ProgressRow({
  label,
  count,
  target,
}: {
  label: string;
  count: number;
  target: number;
}) {
  const pct = Math.min(100, (count / Math.max(1, target)) * 100);
  const enough = count >= target;
  return (
    <div className="flex items-center gap-3">
      <span className="w-14 shrink-0 label-mono text-[10px]">{label}</span>
      <div className="relative h-1 flex-1 overflow-hidden rounded-full bg-bg-elevated">
        <div
          className={cn(
            "absolute inset-y-0 left-0 transition-[width] duration-200",
            enough ? "bg-success" : "bg-gold",
          )}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className="font-mono text-xs text-ink-secondary">
        {count}
        <span className="text-ink-tertiary"> / {target}</span>
      </span>
    </div>
  );
}

export function MobileCapturePad({
  minKeystrokes = 16,
  minAccel = 24,
  placeholder = "Type a sentence on your phone keyboard while holding the device naturally…",
  rows = 4,
  onReadyChange,
  onReady,
}: MobileCapturePadProps) {
  const padRef = useRef<HTMLDivElement>(null);
  const taRef = useRef<HTMLTextAreaElement>(null);
  const recorderRef = useRef<MobileKeystrokeRecorder | null>(null);
  const touchRecorderRef = useRef<MobileTouchRecorder | null>(null);
  const motion = useDeviceMotion();
  const [ksCount, setKsCount] = useState(0);
  const [touchCount, setTouchCount] = useState(0);

  // Keep the latest onReadyChange without re-subscribing the readiness
  // effect on every parent render.
  const onReadyChangeRef = useRef(onReadyChange);
  onReadyChangeRef.current = onReadyChange;

  useEffect(() => {
    const recorder = new MobileKeystrokeRecorder();
    recorderRef.current = recorder;
    const touchRecorder = new MobileTouchRecorder();
    touchRecorderRef.current = touchRecorder;
    const ta = taRef.current;
    const pad = padRef.current;
    if (!ta) return;

    ta.addEventListener("input", recorder.handleInput);
    const unsubKs = recorder.onCountChange((c) => setKsCount(c));
    const unsubTouch = touchRecorder.onCountChange((c) => setTouchCount(c));
    // Pointer-based touch trajectory. Attached to the pad container so taps
    // and swipes anywhere in the capture surface are recorded.
    if (pad) {
      pad.addEventListener("pointerdown", touchRecorder.handlePointerDown);
      pad.addEventListener("pointermove", touchRecorder.handlePointerMove);
      pad.addEventListener("pointerup", touchRecorder.handlePointerUp);
      pad.addEventListener("pointercancel", touchRecorder.handlePointerCancel);
    }

    if (onReady) {
      onReady({
        getSample: (keystrokeWindow) => {
          const keystrokeFeatures = recorder.getFeatures(keystrokeWindow);
          const accelFeatures = motion.getAccelFeatures();
          if (keystrokeFeatures.length === 0 || accelFeatures.length === 0) {
            return null;
          }
          const sample: MobileSample = { keystrokeFeatures, accelFeatures };
          const gyroFeatures = motion.getGyroFeatures();
          if (gyroFeatures.length > 0) sample.gyroFeatures = gyroFeatures;
          const touchFeatures = touchRecorder.getFeatures();
          if (touchFeatures.length > 0) sample.touchFeatures = touchFeatures;
          return sample;
        },
        clear: () => {
          recorder.clear();
          touchRecorder.clear();
          motion.clear();
          if (ta) ta.value = "";
        },
        keystrokeCount: () => recorder.count(),
        accelCount: () => motion.getAccelFeatures().length,
        gyroCount: () => motion.getGyroFeatures().length,
        touchCount: () => touchRecorder.count(),
      });
    }

    return () => {
      ta.removeEventListener("input", recorder.handleInput);
      if (pad) {
        pad.removeEventListener("pointerdown", touchRecorder.handlePointerDown);
        pad.removeEventListener("pointermove", touchRecorder.handlePointerMove);
        pad.removeEventListener("pointerup", touchRecorder.handlePointerUp);
        pad.removeEventListener(
          "pointercancel",
          touchRecorder.handlePointerCancel,
        );
      }
      unsubKs();
      unsubTouch();
    };
    // motion.* helpers are stable (useCallback); bind once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const accelCount = motion.count;
  const gyroCount = motion.gyroCount;
  const ready =
    ksCount >= minKeystrokes &&
    accelCount >= minAccel &&
    motion.permission === "granted";

  useEffect(() => {
    onReadyChangeRef.current?.(ready);
  }, [ready]);

  return (
    <div ref={padRef} className="flex flex-col gap-4">
      {!motion.supported ? (
        <p className="text-sm text-danger" role="alert">
          Motion sensors are unavailable here. The mobile path needs the
          accelerometer, which only works on a phone over HTTPS — open this
          page on your device.
        </p>
      ) : motion.permission !== "granted" ? (
        <div className="flex flex-col gap-2">
          <Button
            variant="ghost"
            onClick={() => {
              void motion.start();
            }}
          >
            Enable motion sensor
          </Button>
          {motion.permission === "denied" ? (
            <p className="text-sm text-danger" role="alert">
              Motion access was denied. Grant motion &amp; orientation access
              and tap again — without it the mobile sample cannot be sent.
            </p>
          ) : (
            <p className="text-xs text-ink-tertiary">
              Tap to grant accelerometer access, then start typing.
            </p>
          )}
        </div>
      ) : null}

      <textarea
        ref={taRef}
        rows={rows}
        autoComplete="off"
        spellCheck={false}
        placeholder={placeholder}
        className="textarea"
        aria-label="Mobile keystroke capture area"
      />

      <div className="flex flex-col gap-2">
        <ProgressRow label="Keystroke" count={ksCount} target={minKeystrokes} />
        <ProgressRow label="Motion" count={accelCount} target={minAccel} />
        <ProgressRow label="Gyro" count={gyroCount} target={minAccel} />
        <ProgressRow label="Touch" count={touchCount} target={minKeystrokes} />
      </div>

      <p className="text-xs text-ink-tertiary">
        Soft-keyboard capture is a degraded signal (real inter-key timing,
        synthesised key dwell) and the verdict is illustrative — the fused
        threshold is calibrated on HMOG-collected data, not this device.
        Gyroscope and touch streams are attached when the device provides
        them; browser sensor units and rates differ from the training set.
      </p>
    </div>
  );
}
