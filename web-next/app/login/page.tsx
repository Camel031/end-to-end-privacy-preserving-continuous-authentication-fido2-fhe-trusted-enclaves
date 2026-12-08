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
import { WebAuthnAuthenticate } from "@/components/WebAuthnControls";
import { authenticate, authenticateMobile } from "@/lib/api";
import { useSession } from "@/lib/auth-context";

// Two-step authentication:
//   1. Passkey assertion
//   2. Biometric verify (typing rhythm matches the enrolled template)

export default function LoginPage() {
  const router = useRouter();
  const session = useSession();
  const [username, setUsername] = useState("");
  const [step, setStep] = useState<1 | 2>(1);
  const [padHandle, setPadHandle] = useState<KeystrokePadHandle | null>(null);
  const [mobilePadHandle, setMobilePadHandle] =
    useState<MobileCapturePadHandle | null>(null);
  const [mobileReady, setMobileReady] = useState(false);
  const [count, setCount] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const usernameOk = useMemo(
    () => username.length >= 2 && /^[a-zA-Z0-9_.-]+$/.test(username),
    [username],
  );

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

  async function handleVerify() {
    setBusy(true);
    setError(null);
    try {
      if (session.modality === "mobile-4modal") {
        const sample = mobilePadHandle?.getSample(16);
        if (!sample) {
          setError("Keep typing and enable the motion sensor before verifying.");
          return;
        }
        const r = await authenticateMobile(username, sample);
        if (r.verdict) {
          session.login(username, session.modality);
          router.push("/dashboard");
        } else {
          setError(
            "Biometric verify failed — rhythm/motion does not match the enrolled template.",
          );
        }
        return;
      }
      if (!padHandle) return;
      const features = padHandle.getFeatures();
      if (!features || features.length < 16) {
        setError("Need at least 16 keystrokes — keep typing.");
        return;
      }
      const r = await authenticate(username, features);
      if (r.passed) {
        // Carry the previously-stored modality if any; default to
        // keystroke for fresh sessions.
        session.login(username, session.modality);
        router.push("/dashboard");
      } else {
        setError(
          "Biometric verify failed — typing rhythm does not match the enrolled template.",
        );
      }
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="mx-auto max-w-[1100px] animate-fade-in">
      <header className="mb-12">
        <HeroMark label="SIGN IN" />
        <h1 className="display-title text-3xl sm:text-4xl md:text-5xl">
          Welcome back.
        </h1>
        <p className="mt-4 max-w-xl text-sm text-ink-secondary">
          Two-factor authentication: present your passkey, then type
          a short phrase so the enclave can compare your rhythm against
          the encrypted template.
        </p>
      </header>

      <div className="grid gap-6 lg:grid-cols-[1fr_1fr]">
        <Card>
          <CardHeader
            num="01"
            title="Passkey"
            subtitle="The device you registered must be present."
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
          </label>
          <div className="mt-7">
            <WebAuthnAuthenticate
              username={username}
              disabled={!usernameOk || step !== 1}
              onResult={onPasskeyResult}
            />
            {step === 2 ? (
              <p className="mt-3">
                <span className="chip chip-success">
                  <span aria-hidden="true">●</span>
                  <span>Passkey verified</span>
                </span>
              </p>
            ) : null}
          </div>
        </Card>

        <Card>
          <CardHeader
            num="02"
            title="Biometric verify"
            subtitle={
              session.modality === "mobile-4modal"
                ? "Mobile verify — type on your phone keyboard and enable the motion sensor."
                : "Type ≥ 16 keystrokes. The server compares under FHE."
            }
          />
          {step === 1 ? (
            <p className="text-sm text-ink-tertiary">
              Complete step 01 first.
            </p>
          ) : session.modality === "mobile-4modal" ? (
            <>
              <MobileCapturePad
                minKeystrokes={16}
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
                  onClick={handleVerify}
                  disabled={!mobileReady || !mobilePadHandle}
                  loading={busy}
                >
                  Verify rhythm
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
                minKeystrokes={16}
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
                  onClick={handleVerify}
                  disabled={count < 16 || !padHandle}
                  loading={busy}
                >
                  Verify rhythm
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
        <Link href="/register" className="hover:text-ink-secondary">
          Need to enroll? Create an account
        </Link>
      </footer>
    </main>
  );
}
