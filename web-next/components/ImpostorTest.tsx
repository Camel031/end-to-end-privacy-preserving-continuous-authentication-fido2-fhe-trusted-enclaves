"use client";

import { useRef, useState } from "react";

import { Button } from "@/components/Button";
import { ConfidenceBar } from "@/components/ConfidenceBar";
import { demoVerify, demoVerifyMobile } from "@/lib/api";
import { useSession } from "@/lib/auth-context";
import { KeystrokeRecorder, MobileKeystrokeRecorder } from "@/lib/keystrokes";
import type { DeviceMotionState } from "@/lib/useDeviceMotion";

// Demo-only "can someone else get in?" panel. Captures typing in a
// dedicated box and runs the stateless demo verdict against the
// logged-in user's enrolled template. Type with your own rhythm ->
// accepted; have a friend type, or type very differently (slow
// one-finger) -> rejected. It never advances trust/lockout, so it can be
// run as many times as you like without locking the account.
//
// Keystroke modality uses /authenticate/demo (physical keydown/keyup,
// Aalto model). Mobile-4modal uses /authenticate/mobile/demo with the
// soft-keyboard recorder + the shared DeviceMotion stream (passed in
// from the dashboard so a single motion permission covers the page).

const WINDOW = 32; // desktop probe length: more keys -> a more stable probe
const MOBILE_WINDOW = 16; // soft-keyboard typing is slower; shorter probe
const EMA_ALPHA = 0.3; // matches production TRUST_ALPHA_PASS
const LOCK_FLOOR = 0.2; // FR-8 floor
const MAX_TRAJ = 12;

type DemoResult = {
  accepted: boolean;
  transparent: boolean;
  confidence: number | null;
  distanceSquared: number | null;
  thresholdSquared: number | null;
  at: number;
};

// Sparkline of the confidence-weighted trust EMA across repeated demo
// verifications. This mirrors the production trust loop (FR-8): each new
// match confidence is blended into the running score; if it drops below
// the lock floor the line goes red and the label notes a would-be lock.
function TrustTrajectory({ points }: { points: number[] }) {
  if (points.length < 2) return null;
  const W = 240, H = 40, n = points.length;
  const x = (i: number) => (i / (n - 1)) * W;
  const y = (v: number) => H - Math.max(0, Math.min(1, v)) * H;
  const d = points.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const lockY = H - LOCK_FLOOR * H;
  const lastBelow = points[points.length - 1] < LOCK_FLOOR;
  return (
    <div className="mt-3">
      <span className="label-mono text-[10px]">
        Confidence-weighted trust (demo){lastBelow ? " — would lock" : ""}
      </span>
      <svg viewBox={`0 0 ${W} ${H}`} className="mt-1 h-10 w-full" preserveAspectRatio="none">
        <line x1="0" y1={lockY} x2={W} y2={lockY} stroke="#e07878" strokeDasharray="3 3" strokeWidth="1" opacity="0.6" />
        <path d={d} fill="none" stroke={lastBelow ? "#e07878" : "#88e0a4"} strokeWidth="2" />
      </svg>
    </div>
  );
}

export function ImpostorTest({ motion }: { motion?: DeviceMotionState }) {
  const session = useSession();
  const isMobile = session.modality === "mobile-4modal";
  const probeWindow = isMobile ? MOBILE_WINDOW : WINDOW;

  const recorderRef = useRef<KeystrokeRecorder | MobileKeystrokeRecorder | null>(null);
  if (recorderRef.current === null) {
    recorderRef.current = isMobile
      ? new MobileKeystrokeRecorder(128)
      : new KeystrokeRecorder(128);
  }
  const [count, setCount] = useState(0);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<DemoResult | null>(null);
  const [traj, setTraj] = useState<number[]>([]);
  const [error, setError] = useState<string | null>(null);

  const onKey = (handler: "handleKeyDown" | "handleKeyUp") =>
    (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
      if (isMobile) return;
      (recorderRef.current as KeystrokeRecorder)[handler](e.nativeEvent);
      setCount(recorderRef.current?.count() ?? 0);
    };

  const onInput = (e: React.FormEvent<HTMLTextAreaElement>) => {
    if (!isMobile) return;
    (recorderRef.current as MobileKeystrokeRecorder).handleInput(e.nativeEvent);
    setCount(recorderRef.current?.count() ?? 0);
  };

  async function run() {
    const recorder = recorderRef.current;
    if (!recorder || !session.username) return;
    setError(null);
    try {
      if (isMobile) {
        const ks = (recorder as MobileKeystrokeRecorder).getFeatures(probeWindow);
        const accel = motion?.getAccelFeatures() ?? [];
        if (ks.length < probeWindow) return;
        if (accel.length === 0) {
          setError("Enable the motion sensor and hold the device while typing.");
          return;
        }
        setBusy(true);
        const gyro = motion?.getGyroFeatures() ?? [];
        const r = await demoVerifyMobile(session.username, {
          keystrokeFeatures: ks,
          accelFeatures: accel,
          ...(gyro.length > 0 ? { gyroFeatures: gyro } : {}),
        });
        applyResult(r);
      } else {
        const features = (recorder as KeystrokeRecorder).toFeatures(probeWindow);
        if (features.length < probeWindow) return;
        setBusy(true);
        const r = await demoVerify(session.username, features);
        applyResult(r);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  function applyResult(r: {
    accepted: boolean;
    transparent: boolean;
    confidence: number | null;
    distance_squared: number | null;
    threshold: number | null;
  }) {
    setResult({
      accepted: r.accepted,
      transparent: r.transparent,
      confidence: r.confidence,
      distanceSquared: r.distance_squared,
      thresholdSquared: r.threshold,
      at: Date.now(),
    });
    if (r.transparent && r.confidence !== null) {
      setTraj((prev) => {
        const last = prev.length ? prev[prev.length - 1] : 1.0;
        const next = (1 - EMA_ALPHA) * last + EMA_ALPHA * r.confidence!;
        return [...prev, next].slice(-MAX_TRAJ);
      });
    }
  }

  function reset() {
    recorderRef.current?.clear();
    setCount(0);
    setResult(null);
    setTraj([]);
    setError(null);
  }

  const accelReady = !isMobile || (motion?.permission === "granted" && motion.count > 0);
  const ready = count >= probeWindow && accelReady;

  return (
    <div className="mt-7 rounded-md border border-gold-line/60 bg-bg-elevated/40 p-4">
      <div className="flex items-baseline justify-between gap-4">
        <span className="label-mono text-[10px]">Impostor test</span>
        {result ? (
          <span className={result.accepted ? "chip chip-success" : "chip chip-danger"}>
            <span aria-hidden="true">●</span>
            <span>{result.accepted ? `accepted as ${session.username}` : "rejected"}</span>
          </span>
        ) : null}
      </div>
      <p className="mt-2 text-sm text-ink-secondary">
        Type below as <em>{session.username}</em>, then verify. Your own
        rhythm is accepted; a different person — or a deliberately
        different rhythm (slow one-finger poking) — is rejected. This does
        not affect your trust score.
      </p>
      {isMobile && motion && motion.permission !== "granted" ? (
        <p className="mt-2 text-xs text-gold">
          Enable the motion sensor above, then type and verify.
        </p>
      ) : null}
      <textarea
        rows={3}
        className="textarea mt-3"
        placeholder="Have someone else type a sentence here, then press Verify…"
        spellCheck={false}
        onKeyDown={onKey("handleKeyDown")}
        onKeyUp={onKey("handleKeyUp")}
        onInput={onInput}
      />
      <div className="mt-3 flex flex-wrap items-center gap-3">
        <Button
          variant="primary"
          loading={busy}
          disabled={!ready || busy}
          onClick={() => void run()}
        >
          {busy ? "Verifying" : `Verify rhythm as ${session.username}`}
        </Button>
        <Button variant="ghost" onClick={reset} disabled={busy}>
          Clear
        </Button>
        <span className="text-xs text-ink-tertiary">
          {ready ? `${count} keystrokes captured` : `Collecting ${count}/${probeWindow}`}
          {isMobile && motion ? ` · motion ${motion.count}` : ""}
        </span>
      </div>
      {result ? (
        <p className="mt-3 text-sm" aria-live="polite">
          {result.accepted ? (
            <span className="text-ink-primary">
              Accepted — this typing rhythm matches{" "}
              <em>{session.username}</em>&rsquo;s enrolled template.
            </span>
          ) : (
            <span className="text-ink-primary">
              Rejected — this rhythm does not match{" "}
              <em>{session.username}</em>. The blind server&rsquo;s encrypted
              distance was above threshold.
            </span>
          )}
        </p>
      ) : null}
      {result?.transparent && result.confidence !== null &&
       result.distanceSquared !== null && result.thresholdSquared !== null ? (
        <>
          <ConfidenceBar
            confidence={result.confidence}
            distanceSquared={result.distanceSquared}
            thresholdSquared={result.thresholdSquared}
          />
          <TrustTrajectory points={traj} />
        </>
      ) : null}
      {error ? (
        <p className="mt-3 text-sm text-danger" aria-live="polite">
          {error}
        </p>
      ) : null}
    </div>
  );
}
