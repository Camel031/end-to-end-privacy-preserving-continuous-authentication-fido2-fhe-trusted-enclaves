"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useMemo, useState } from "react";

import { Button } from "@/components/Button";
import { Card, CardHeader } from "@/components/Card";
import { HeroMark } from "@/components/HeroMark";
import { KeystrokePad, type KeystrokePadHandle } from "@/components/KeystrokePad";
import {
  MobileCapturePad,
  type MobileCapturePadHandle,
} from "@/components/MobileCapturePad";
import { ModalitySwitcher } from "@/components/ModalitySwitcher";
import { WebAuthnRegister } from "@/components/WebAuthnControls";
import { enroll, enrollMobile, type Modality } from "@/lib/api";
import { useSession } from "@/lib/auth-context";

// Two-step enrollment:
//   1. Pick username + modality, create platform passkey
//   2. Enroll biometric template (typing ≥ 64 keystrokes)
//
// A longer enrolment sample is windowed into several overlapping windows
// and mean-pooled, so the template is a more stable centroid of the user's
// rhythm than a single 16-key window. Authentication still probes with 16
// keys; enrol-with-more / probe-with-fewer tightens genuine distances.
const ENROLL_MIN = 64;
// Mobile soft-keyboard typing is slower; a shorter enrol sample still
// clears the server quality gate (>= 16 events) while staying tolerable
// to type on a phone.
const MOBILE_ENROLL_MIN = 24;

export default function RegisterPage() {
  const router = useRouter();
  const session = useSession();
  const [username, setUsername] = useState("");
  const [modality, setModality] = useState<Modality>("keystroke");
  const [step, setStep] = useState<1 | 2>(1);
  const [padHandle, setPadHandle] = useState<KeystrokePadHandle | null>(null);
  const [mobilePadHandle, setMobilePadHandle] =
    useState<MobileCapturePadHandle | null>(null);
  const [mobileReady, setMobileReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [count, setCount] = useState(0);

  const usernameOk = useMemo(
    () => username.length >= 2 && /^[a-zA-Z0-9_.-]+$/.test(username),
    [username],
  );

  const enoughKeystrokes = count >= ENROLL_MIN;

  const onPasskeyResult = useCallback(
    (r: { ok: true } | { ok: false; error: string }) => {
      if (r.ok) {
        setStep(2);
        setError(null);
      } else {
        setError(r.error);
      }
    },
    [],
  );

  async function handleEnroll() {
    setBusy(true);
    setError(null);
    try {
      if (modality === "mobile-4modal") {
        const sample = mobilePadHandle?.getSample();
        if (!sample) {
          setError("Keep typing and enable the motion sensor before enrolling.");
          return;
        }
        await enrollMobile(username, sample);
      } else {
        if (!padHandle) return;
        const features = padHandle.getFeatures();
        if (!features || features.length < ENROLL_MIN) {
          setError(`Need at least ${ENROLL_MIN} keystrokes — keep typing.`);
          return;
        }
        await enroll(username, features);
      }
      session.login(username, modality);
      router.push("/dashboard");
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="mx-auto max-w-[1100px] animate-fade-in">
      <header className="mb-12">
        <HeroMark label="REGISTRATION" />
        <h1 className="display-title text-3xl sm:text-4xl md:text-5xl">
          Two factors, one ceremony.
        </h1>
        <p className="mt-4 max-w-xl text-sm text-ink-secondary">
          First we create a passkey bound to this browser. Then we
          capture your typing rhythm so the enclave has a behavioural
          template to compare against.
        </p>
      </header>

      <div className="grid gap-6 lg:grid-cols-[1fr_1fr]">
        <Card>
          <CardHeader
            num="01"
            title="Identity + passkey"
            subtitle="Pick a username and create a WebAuthn credential."
          />
          <label className="block">
            <span className="label-mono text-[10px]">Username</span>
            <input
              type="text"
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value.trim())}
              className="input mt-2"
              placeholder="alice"
              disabled={step !== 1}
            />
            {!usernameOk && username.length > 0 ? (
              <p className="mt-2 text-xs text-danger">
                Use 2+ letters/digits/_/./- only.
              </p>
            ) : null}
          </label>

          <div className="mt-6">
            <span className="label-mono text-[10px]">Modality</span>
            <div className="mt-2">
              <ModalitySwitcher
                value={modality}
                onChange={setModality}
                disabled={step !== 1}
              />
            </div>
          </div>

          <div className="mt-7">
            <WebAuthnRegister
              username={username}
              disabled={!usernameOk || step !== 1}
              onResult={onPasskeyResult}
            />
            {step === 2 ? (
              <p className="mt-3">
                <span className="chip chip-success">
                  <span aria-hidden="true">●</span>
                  <span>Passkey created</span>
                </span>
              </p>
            ) : null}
          </div>
        </Card>

        <Card>
          <CardHeader
            num="02"
            title="Biometric template"
            subtitle={
              modality === "keystroke"
                ? `Type ≥ ${ENROLL_MIN} keystrokes so the model can capture your rhythm.`
                : "Mobile capture — type on your phone keyboard and enable the motion sensor."
            }
          />
          {step === 1 ? (
            <p className="text-sm text-ink-tertiary">
              Complete step 01 first.
            </p>
          ) : modality === "mobile-4modal" ? (
            <>
              <MobileCapturePad
                minKeystrokes={MOBILE_ENROLL_MIN}
                onReady={setMobilePadHandle}
                onReadyChange={setMobileReady}
              />
              {error ? (
                <p className="mt-4 text-sm text-danger" role="alert">
                  {error}
                </p>
              ) : null}
              <div className="mt-6 flex flex-wrap gap-3">
                <Button
                  onClick={handleEnroll}
                  disabled={!mobileReady || !mobilePadHandle}
                  loading={busy}
                >
                  Enroll template
                </Button>
                <Button
                  variant="ghost"
                  onClick={() => {
                    mobilePadHandle?.clear();
                    setMobileReady(false);
                    setError(null);
                  }}
                >
                  Clear
                </Button>
              </div>
            </>
          ) : (
            <>
              <KeystrokePad
                minKeystrokes={ENROLL_MIN}
                placeholder="The quick brown fox jumps over the lazy dog."
                onCountChange={setCount}
                onReady={setPadHandle}
              />
              {error ? (
                <p className="mt-4 text-sm text-danger" role="alert">
                  {error}
                </p>
              ) : null}
              <div className="mt-6 flex flex-wrap gap-3">
                <Button
                  onClick={handleEnroll}
                  disabled={!enoughKeystrokes || !padHandle}
                  loading={busy}
                >
                  Enroll template
                </Button>
                <Button
                  variant="ghost"
                  onClick={() => {
                    padHandle?.clear();
                    setCount(0);
                    setError(null);
                  }}
                >
                  Clear
                </Button>
              </div>
            </>
          )}
        </Card>
      </div>

      <footer className="mt-12 flex items-center justify-between text-xs text-ink-tertiary">
        <Link href="/" className="hover:text-ink-secondary">
          ← Back to overview
        </Link>
        <Link href="/login" className="hover:text-ink-secondary">
          Already enrolled? Sign in
        </Link>
      </footer>
    </main>
  );
}
