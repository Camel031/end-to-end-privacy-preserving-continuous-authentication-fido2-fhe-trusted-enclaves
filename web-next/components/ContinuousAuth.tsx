"use client";

import { useEffect, useRef, useState } from "react";

import {
  authenticateMobile,
  authenticateStream,
  getTrust,
} from "@/lib/api";
import { useSession } from "@/lib/auth-context";
import { KeystrokeRecorder, MobileKeystrokeRecorder } from "@/lib/keystrokes";
import type { DeviceMotionState } from "@/lib/useDeviceMotion";

// Background continuous-auth runner for the dashboard. Subscribes to
// global key events, keeps a circular buffer of the last N keystrokes,
// and re-verifies:
//
//   - keystroke modality: through /authenticate/stream (Aalto model,
//     physical keydown/keyup);
//   - mobile-4modal: through /authenticate/mobile with the soft-keyboard
//     recorder + the shared DeviceMotion stream, then refreshes the
//     trust meter via GET /trust/:id (the mobile endpoint advances trust
//     server-side but does not stream it back).
//
// In both modes the FIRST verify fires as soon as WINDOW keystrokes are
// collected, then one verify runs every CYCLE_MS. A small status readout
// shows collection progress, the countdown, and the last verdict.

const CYCLE_MS = 30_000; // steady-state re-verify cadence
const WINDOW = 16; // events per re-verify call

interface LastCycle {
  passed: boolean;
  totalMs: number | null;
  at: number;
}

export function ContinuousAuthRunner({
  paused,
  motion,
}: {
  paused: boolean;
  motion?: DeviceMotionState;
}) {
  const session = useSession();
  const isMobile = session.modality === "mobile-4modal";
  const recorderRef = useRef<KeystrokeRecorder | MobileKeystrokeRecorder | null>(null);
  const motionRef = useRef<DeviceMotionState | undefined>(motion);
  motionRef.current = motion;
  const timerRef = useRef<number | null>(null);
  const firstFiredRef = useRef(false);
  const [keyCount, setKeyCount] = useState(0);
  const [nextAt, setNextAt] = useState<number | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [lastCycle, setLastCycle] = useState<LastCycle | null>(null);
  const [, setClock] = useState(0); // 1 Hz re-render for the countdown

  // One global capture for the whole dashboard. Keystroke modality binds
  // keydown/keyup (physical keys); mobile binds the bubbling `input`
  // event so the native soft keyboard is captured.
  useEffect(() => {
    if (isMobile) {
      const recorder = new MobileKeystrokeRecorder(64);
      recorderRef.current = recorder;
      const unsubscribe = recorder.onCountChange(setKeyCount);
      document.addEventListener("input", recorder.handleInput);
      return () => {
        unsubscribe();
        document.removeEventListener("input", recorder.handleInput);
        recorderRef.current = null;
      };
    }
    const recorder = new KeystrokeRecorder(64);
    recorderRef.current = recorder;
    const unsubscribe = recorder.onCountChange(setKeyCount);
    document.addEventListener("keydown", recorder.handleKeyDown);
    document.addEventListener("keyup", recorder.handleKeyUp);
    return () => {
      unsubscribe();
      document.removeEventListener("keydown", recorder.handleKeyDown);
      document.removeEventListener("keyup", recorder.handleKeyUp);
      recorderRef.current = null;
    };
  }, [isMobile]);

  // 1 Hz tick so the countdown readout advances.
  useEffect(() => {
    const id = window.setInterval(() => setClock((c) => c + 1), 1000);
    return () => window.clearInterval(id);
  }, []);

  // Periodic re-verify. Skipped when paused (e.g. lock modal open) or
  // when there is no logged-in user.
  useEffect(() => {
    if (paused || !session.username) {
      setNextAt(null);
      return;
    }
    let cancelled = false;
    let controller: AbortController | null = null;

    async function tickMobile(recorder: MobileKeystrokeRecorder) {
      const ks = recorder.getFeatures(WINDOW);
      const accel = motionRef.current?.getAccelFeatures() ?? [];
      if (ks.length < WINDOW || accel.length === 0) return;
      const gyro = motionRef.current?.getGyroFeatures() ?? [];
      setVerifying(true);
      try {
        const r = await authenticateMobile(session.username!, {
          keystrokeFeatures: ks,
          accelFeatures: accel,
          ...(gyro.length > 0 ? { gyroFeatures: gyro } : {}),
        });
        if (cancelled) return;
        setLastCycle({
          passed: Boolean(r.verdict),
          totalMs: r.timings ? r.timings.total_ms : null,
          at: Date.now(),
        });
        // The mobile endpoint advances trust server-side but returns no
        // score; pull the authoritative trust state for the meter.
        try {
          const t = await getTrust(session.username!);
          if (!cancelled) session.setTrust(t.trust_score, t.locked, t.fail_streak);
        } catch {
          // tolerate transient trust-fetch failures
        }
      } catch {
        // Network errors are non-fatal — trust simply does not advance.
      } finally {
        if (!cancelled) setVerifying(false);
      }
    }

    async function tickKeystroke(recorder: KeystrokeRecorder) {
      const features = recorder.toFeatures(WINDOW);
      if (features.length < WINDOW) return;
      controller = new AbortController();
      setVerifying(true);
      try {
        for await (const ev of authenticateStream(
          session.username!,
          features,
          controller.signal,
        )) {
          if (cancelled) break;
          if (ev.event === "result") {
            const score =
              typeof ev.trust_score === "number"
                ? ev.trust_score
                : session.trustScore;
            const locked = Boolean(ev.locked);
            const fs =
              typeof ev.fail_streak === "number"
                ? ev.fail_streak
                : session.failStreak;
            session.setTrust(score, locked, fs);
            setLastCycle({
              passed: Boolean(ev.passed),
              totalMs: typeof ev.total_ms === "number" ? ev.total_ms : null,
              at: Date.now(),
            });
          }
        }
      } catch {
        // Non-fatal; trust state simply does not advance this cycle.
      } finally {
        if (!cancelled) setVerifying(false);
      }
    }

    async function tick() {
      const recorder = recorderRef.current;
      if (!recorder) return;
      if (recorder.count() < WINDOW) return;
      if (isMobile) {
        await tickMobile(recorder as MobileKeystrokeRecorder);
      } else {
        await tickKeystroke(recorder as KeystrokeRecorder);
      }
    }

    function schedule(delayMs: number) {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      setNextAt(Date.now() + delayMs);
      timerRef.current = window.setTimeout(() => {
        void tick().finally(() => {
          if (!cancelled) schedule(CYCLE_MS);
        });
      }, delayMs);
    }

    schedule(CYCLE_MS);

    // Fast first feedback: the moment the buffer reaches WINDOW for the
    // first time, verify immediately and restart the cadence from now.
    const recorder = recorderRef.current;
    const unsubscribe = recorder
      ? recorder.onCountChange((n) => {
          if (firstFiredRef.current || n < WINDOW) return;
          firstFiredRef.current = true;
          schedule(0);
        })
      : null;
    if (!firstFiredRef.current && recorder && recorder.count() >= WINDOW) {
      firstFiredRef.current = true;
      schedule(0);
    }

    return () => {
      cancelled = true;
      controller?.abort();
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      timerRef.current = null;
      unsubscribe?.();
    };
    // session.username + isMobile are the triggers; setters are stable.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [paused, session.username, isMobile]);

  // ---- status readout ----

  const collecting = keyCount < WINDOW;
  const secondsLeft =
    nextAt !== null ? Math.max(0, Math.ceil((nextAt - Date.now()) / 1000)) : null;
  const motionMissing =
    isMobile && (!motion || motion.permission !== "granted" || motion.count === 0);

  let stateLine: string;
  if (paused) {
    stateLine = "Paused — session locked";
  } else if (motionMissing) {
    stateLine = "Enable the motion sensor above so the mobile loop can sample accel + keystroke";
  } else if (verifying) {
    stateLine = "Verifying rhythm inside the enclave…";
  } else if (collecting) {
    stateLine = `Collecting keystrokes ${keyCount}/${WINDOW} — verify fires the moment the buffer fills`;
  } else if (secondsLeft !== null) {
    stateLine = `Next re-verify in ${secondsLeft} s`;
  } else {
    stateLine = "Idle";
  }

  return (
    <div className="mt-4 rounded-md border border-gold-line/60 bg-bg-elevated/40 p-4">
      <div className="flex items-baseline justify-between gap-4">
        <span className="label-mono text-[10px]">Continuous auth</span>
        {verifying ? (
          <span className="chip chip-success">
            <span aria-hidden="true">●</span>
            <span>cycle running</span>
          </span>
        ) : null}
      </div>
      <p className="mt-2 text-sm text-ink-primary" aria-live="polite">
        {stateLine}
      </p>
      <p className="mt-1 text-xs text-ink-tertiary">
        {lastCycle
          ? `Last cycle: ${lastCycle.passed ? "passed" : "failed"}` +
            (lastCycle.totalMs !== null
              ? ` in ${Math.round(lastCycle.totalMs)} ms`
              : "") +
            ` · ${Math.max(0, Math.round((Date.now() - lastCycle.at) / 1000))} s ago`
          : "No cycle yet — type anywhere on this page to fill the buffer."}
        {isMobile && motion ? ` · motion samples ${motion.count}` : ""}
      </p>
    </div>
  );
}
