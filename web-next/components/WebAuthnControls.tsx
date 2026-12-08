"use client";

import { useState } from "react";

import {
  startAuthentication,
  startRegistration,
} from "@simplewebauthn/browser";

import {
  webauthnLoginBegin,
  webauthnLoginComplete,
  webauthnRegisterBegin,
  webauthnRegisterComplete,
} from "@/lib/api";

import { Button } from "./Button";

// Two thin wrappers around the @simplewebauthn/browser helpers. Each
// triggers the platform authenticator dialog (Windows Hello, Touch
// ID, security key, etc.) and reports success/error back via the
// `onResult` callback so the parent page can advance to the next
// step or show an inline error.

interface ResultCallback {
  (result: { ok: true } | { ok: false; error: string }): void;
}

export function WebAuthnRegister({
  username,
  disabled,
  onResult,
}: {
  username: string;
  disabled?: boolean;
  onResult: ResultCallback;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleClick() {
    setError(null);
    setBusy(true);
    try {
      const options = await webauthnRegisterBegin(username);
      // startRegistration shows the browser's passkey UI and returns
      // the AuthenticatorAttestationResponse in the JSON shape the
      // server library expects.
      const att = await startRegistration(options);
      await webauthnRegisterComplete(username, att);
      onResult({ ok: true });
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      setError(msg);
      onResult({ ok: false, error: msg });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <Button
        type="button"
        onClick={handleClick}
        disabled={disabled || !username || busy}
        loading={busy}
      >
        Create passkey
      </Button>
      {error ? (
        <p className="mt-2 text-xs text-danger">{error}</p>
      ) : null}
    </div>
  );
}

export function WebAuthnAuthenticate({
  username,
  disabled,
  onResult,
}: {
  username: string;
  disabled?: boolean;
  onResult: ResultCallback;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleClick() {
    setError(null);
    setBusy(true);
    try {
      const options = await webauthnLoginBegin(username);
      const assertion = await startAuthentication(options);
      await webauthnLoginComplete(username, assertion);
      onResult({ ok: true });
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      setError(msg);
      onResult({ ok: false, error: msg });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <Button
        type="button"
        onClick={handleClick}
        disabled={disabled || !username || busy}
        loading={busy}
      >
        Verify with passkey
      </Button>
      {error ? (
        <p className="mt-2 text-xs text-danger">{error}</p>
      ) : null}
    </div>
  );
}
