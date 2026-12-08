"use client";

import { useState } from "react";

import { authenticate, authenticateMobile, resetTrust } from "@/lib/api";
import { useSession } from "@/lib/auth-context";

import { Button } from "./Button";
import { KeystrokePad, type KeystrokePadHandle } from "./KeystrokePad";
import {
  MobileCapturePad,
  type MobileCapturePadHandle,
} from "./MobileCapturePad";

// Full-screen takeover modal shown when continuous auth flips the
// user's trust into the locked state. The user types a short phrase
// to recover; on the server side this issues /trust/reset followed by
// a fresh verify. A successful pass restores trust instantly to 1.0
// and resumes the dashboard session.
//
// Keystroke modality re-verifies via /authenticate (physical keyboard).
// Mobile-4modal re-verifies via /authenticate/mobile, capturing the
// soft keyboard + DeviceMotion through MobileCapturePad (self-contained
// motion permission so the locked modal works even if the page's motion
// stream was never started).

export function LockModal({
  open,
  onResolved,
}: {
  open: boolean;
  onResolved: () => void;
}) {
  const session = useSession();
  const isMobile = session.modality === "mobile-4modal";
  const [handle, setHandle] = useState<KeystrokePadHandle | null>(null);
  const [mobileHandle, setMobileHandle] =
    useState<MobileCapturePadHandle | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit() {
    if (!session.username) return;
    setBusy(true);
    setError(null);
    try {
      if (isMobile) {
        const sample = mobileHandle?.getSample(16);
        if (!sample) {
          setError("Type at least 16 keystrokes and enable the motion sensor.");
          return;
        }
        // Reset the lockout first; the hard 5-minute lock would otherwise
        // refuse the verify outright.
        await resetTrust(session.username);
        const r = await authenticateMobile(session.username, sample);
        if (r.verdict) {
          session.setTrust(1.0, false, 0);
          mobileHandle?.clear();
          onResolved();
        } else {
          setError(
            "Verify failed — rhythm/motion does not match the enrolled template.",
          );
        }
        return;
      }
      if (!handle) return;
      const features = handle.getFeatures(16);
      if (!features || features.length < 16) {
        setError("Please type at least 16 keystrokes.");
        return;
      }
      await resetTrust(session.username);
      const r = await authenticate(session.username, features);
      if (r.passed) {
        session.setTrust(1.0, false, 0);
        handle.clear();
        onResolved();
      } else {
        setError(
          "Verify failed — typing rhythm does not match the enrolled template.",
        );
      }
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  if (!open) return null;

  const canSubmit = isMobile ? Boolean(mobileHandle) : Boolean(handle);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Session locked"
      className="fixed inset-0 z-50 overflow-y-auto bg-bg-deepest/85 backdrop-blur-sm"
    >
      <div className="flex min-h-full items-center justify-center p-4">
        <div className="card w-full max-w-xl animate-fade-in p-6 sm:p-9">
        <div className="mb-2 flex items-center gap-2">
          <span className="chip chip-danger">
            <span aria-hidden="true">●</span>
            <span>Session locked</span>
          </span>
        </div>
        <h2 className="display-title text-3xl text-ink-primary">
          Re-authenticate to continue
        </h2>
        <p className="mt-3 text-sm text-ink-secondary">
          Continuous behavioural auth has flagged the recent typing pattern
          as inconsistent with the enrolled template. Type the phrase below
          to verify it is still you.
        </p>
        <div className="mt-6">
          {isMobile ? (
            <MobileCapturePad
              minKeystrokes={16}
              placeholder="Type a sentence on your phone keyboard while holding the device…"
              onReady={setMobileHandle}
            />
          ) : (
            <KeystrokePad
              minKeystrokes={16}
              placeholder="Type a sentence so the server can re-verify your rhythm…"
              onReady={setHandle}
            />
          )}
        </div>
        {error ? (
          <p className="mt-3 text-sm text-danger" role="alert">
            {error}
          </p>
        ) : null}
        <div className="mt-6 flex gap-3">
          <Button onClick={handleSubmit} loading={busy} disabled={!canSubmit}>
            Verify and resume
          </Button>
        </div>
        </div>
      </div>
    </div>
  );
}
