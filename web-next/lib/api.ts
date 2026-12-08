// Browser-side helpers that talk to the FastAPI backend through the
// /api/* rewrite configured in next.config.mjs. Keeping the URL building
// in one file means the rewrite can be replaced with a different base
// (e.g. an absolute origin in production) by editing API_BASE alone.

const API_BASE = "/api";

export type Modality = "keystroke" | "mobile-4modal";

export interface AuthStreamEvent {
  event: string;
  task?: string;
  name?: string;
  phase?: string;
  passed?: boolean;
  distance_squared?: number | null;
  threshold?: number | null;
  total_ms?: number;
  trust_score?: number;
  fail_streak?: number;
  locked?: boolean;
  elapsed_ms?: number;
  details?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface KeystrokeSample {
  // Five-feature vector matching the Aalto-trained model:
  // hold_s, inter_s, press_lat_s, release_lat_s, key_id (printable ASCII).
  features: [number, number, number, number, number];
}

export interface AttestationInfo {
  mrenclave_hex: string;
  mr_signer_hex: string;
  fido_pubkey_der_b64: string;
  attestation_kind: string;
  verifiable: boolean;
  real_dcap_available?: boolean;
  expected_mrenclave_hex?: string;
  limitations?: string;
}

export interface TrustState {
  user_id: string;
  trust_score: number;
  fail_streak: number;
  locked: boolean;
  seconds_until_unlock: number;
}

// ----- WebAuthn ceremony helpers -----

export async function webauthnRegisterBegin(
  username: string,
): Promise<PublicKeyCredentialCreationOptionsJSON> {
  const r = await fetch(`${API_BASE}/webauthn/register/begin`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ username }),
  });
  if (!r.ok) throw new Error(`register/begin ${r.status}: ${await r.text()}`);
  const body = (await r.json()) as { publicKey: PublicKeyCredentialCreationOptionsJSON };
  return body.publicKey;
}

export async function webauthnRegisterComplete(
  username: string,
  response: unknown,
): Promise<{ status: string; credential_id: string }> {
  const r = await fetch(`${API_BASE}/webauthn/register/complete`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ username, response }),
  });
  if (!r.ok) throw new Error(`register/complete ${r.status}: ${await r.text()}`);
  return r.json();
}

export async function webauthnLoginBegin(
  username: string,
): Promise<PublicKeyCredentialRequestOptionsJSON> {
  const r = await fetch(`${API_BASE}/webauthn/login/begin`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ username }),
  });
  if (!r.ok) throw new Error(`login/begin ${r.status}: ${await r.text()}`);
  const body = (await r.json()) as { publicKey: PublicKeyCredentialRequestOptionsJSON };
  return body.publicKey;
}

export async function webauthnLoginComplete(
  username: string,
  response: unknown,
): Promise<{ status: string }> {
  const r = await fetch(`${API_BASE}/webauthn/login/complete`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ username, response }),
  });
  if (!r.ok) throw new Error(`login/complete ${r.status}: ${await r.text()}`);
  return r.json();
}

// ----- Biometric enroll / auth -----

// Sample shape for the mobile four-modal path. keystroke + accel are always
// required; touch + gyro are optional extra modalities used by the HMOG
// four-modal engine (server request models accept them as optional). Per-row
// widths must match the trained encoders:
//   keystroke: 5 features  [hold, inter, press_lat, release_lat, key_id]
//   accel:     4 features  [dt_norm, ax, ay, az]
//   touch:     6 features  [dt_norm, dx_norm, dy_norm, pressure, size, state]
//   gyro:      4 features  [dt_norm, gx, gy, gz]
export interface MobileSample {
  keystrokeFeatures: number[][];
  accelFeatures: number[][];
  touchFeatures?: number[][];
  gyroFeatures?: number[][];
}

// Build the optional touch_features/gyro_features request fields, included
// only when non-empty so an empty matrix stays absent (server treats them as
// Optional; omit rather than send []).
function mobileExtraFeatures(sample: MobileSample): Record<string, number[][]> {
  const extra: Record<string, number[][]> = {};
  if (sample.touchFeatures && sample.touchFeatures.length > 0) {
    extra.touch_features = sample.touchFeatures;
  }
  if (sample.gyroFeatures && sample.gyroFeatures.length > 0) {
    extra.gyro_features = sample.gyroFeatures;
  }
  return extra;
}

// When the backend runs the fused four-modal encoder inside the SGX
// enclave (the deployed configuration), responses carry
// `protected: true` and the plaintext diagnostic fields are null --
// the host never sees fused or per-modality distances (NFR-6). The
// legacy host-process fallback keeps the plaintext fields and reports
// `protected: false`.
export interface MobileEnrollResult {
  status: string;
  user_id: string;
  n_enrol_samples: number;
  fused_embedding_dim: number | null;
  ks_embedding_dim: number | null;
  accel_embedding_dim: number | null;
  protected: boolean;
  ciphertext_bytes: number | null;
}

export interface MobileAuthResult {
  verdict: boolean;
  score: number | null;
  threshold: number | null;
  ks_distance: number | null;
  accel_distance: number | null;
  ks_weight: number | null;
  accel_weight: number | null;
  user_id: string;
  protected: boolean;
  fido_accepted: boolean | null;
  timings: {
    onnx_inference_ms: number;
    ckks_encrypt_ms: number;
    fhe_distance_ms: number;
    threshold_judge_ms: number;
    total_ms: number;
  } | null;
}

export async function enroll(
  userId: string,
  keystrokes: number[][],
): Promise<{ status: string; user_id: string }> {
  const r = await fetch(`${API_BASE}/enroll`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ user_id: userId, keystrokes }),
  });
  if (!r.ok) throw new Error(`enroll ${r.status}: ${await r.text()}`);
  return r.json();
}

export async function enrollMobile(
  userId: string,
  sample: MobileSample,
): Promise<MobileEnrollResult> {
  const r = await fetch(`${API_BASE}/enroll/mobile`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      user_id: userId,
      keystroke_features: sample.keystrokeFeatures,
      accel_features: sample.accelFeatures,
      ...mobileExtraFeatures(sample),
    }),
  });
  if (!r.ok) throw new Error(`enroll/mobile ${r.status}: ${await r.text()}`);
  return r.json();
}

export interface AuthenticateResult {
  passed: boolean;
  distance_squared: number;
  timings: {
    total_ms: number;
    onnx_inference_ms: number;
    ckks_encrypt_ms: number;
    fhe_distance_ms: number;
    threshold_judge_ms: number;
  };
}

export async function authenticate(
  userId: string,
  keystrokes: number[][],
  nonceHex?: string,
): Promise<AuthenticateResult> {
  const body: Record<string, unknown> = {
    user_id: userId,
    keystrokes,
  };
  if (nonceHex) body.nonce_hex = nonceHex;
  const r = await fetch(`${API_BASE}/authenticate`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`authenticate ${r.status}: ${await r.text()}`);
  return r.json();
}

// Stateless impostor test for the demo UI: runs the same encode ->
// blind distance -> judge pipeline as authenticate but returns only the
// verdict and never advances trust/lockout/template. Lets a second
// person (or a deliberately different rhythm) be tried against an
// enrolled template and visibly rejected.
//
// When the transparent demo flag is enabled the backend also unmasks the
// encrypted squared distance for illustration, returning `transparent:
// true` plus the distance/threshold/margin/confidence fields. With the
// flag off these fields are null and only the verdict is meaningful.
// Confidence is in [0,1] and equals 0.5 at the decision boundary.
export interface DemoVerifyResult {
  accepted: boolean;
  user_id: string;
  transparent: boolean;
  distance_squared: number | null;
  threshold: number | null;
  margin: number | null;
  confidence: number | null;
}

export async function demoVerify(
  userId: string,
  keystrokes: number[][],
): Promise<DemoVerifyResult> {
  const r = await fetch(`${API_BASE}/authenticate/demo`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ user_id: userId, keystrokes }),
  });
  if (!r.ok) throw new Error(`authenticate/demo ${r.status}: ${await r.text()}`);
  return r.json();
}

// Stateless transparent impostor test for the mobile-4modal path — the
// fused keystroke+accel analogue of demoVerify. Runs the fused embed ->
// blind distance pipeline against the enrolled mobile template and
// returns the verdict (+ real distance/confidence when the transparent
// demo is enabled) without touching trust/lockout/template. Judged at
// the mobile operating point (tau^2), not the keystroke tau.
export async function demoVerifyMobile(
  userId: string,
  sample: MobileSample,
): Promise<DemoVerifyResult> {
  const r = await fetch(`${API_BASE}/authenticate/mobile/demo`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      user_id: userId,
      keystroke_features: sample.keystrokeFeatures,
      accel_features: sample.accelFeatures,
      ...mobileExtraFeatures(sample),
    }),
  });
  if (!r.ok) {
    throw new Error(`authenticate/mobile/demo ${r.status}: ${await r.text()}`);
  }
  return r.json();
}

export async function authenticateMobile(
  userId: string,
  sample: MobileSample,
  nonceHex?: string,
): Promise<MobileAuthResult> {
  const r = await fetch(`${API_BASE}/authenticate/mobile`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      user_id: userId,
      keystroke_features: sample.keystrokeFeatures,
      accel_features: sample.accelFeatures,
      ...mobileExtraFeatures(sample),
      ...(nonceHex ? { nonce_hex: nonceHex } : {}),
    }),
  });
  if (!r.ok) throw new Error(`authenticate/mobile ${r.status}: ${await r.text()}`);
  return r.json();
}

// Modality-aware dispatch. Callers that have a session.modality value
// should use these so the same code path lights up the right backend
// without duplicating the URL choice everywhere.
//
// Mobile sample format is symmetric with the desktop sample for
// callers that already collect MobileSample-shaped data; if your call
// site only has a flat keystroke matrix you must keep using `enroll` /
// `authenticate` directly.
export async function enrollForModality(
  userId: string,
  modality: Modality,
  sample: number[][] | MobileSample,
): Promise<
  { status: string; user_id: string } | MobileEnrollResult
> {
  if (modality === "mobile-4modal") {
    if (Array.isArray((sample as number[][])[0])) {
      // Heuristic: if caller passed a flat 2D array on the mobile
      // modality, that's a programmer bug — the mobile path needs both
      // keystroke and accel matrices. Fail loud rather than 422-on-server.
      const isFlat = !(sample as MobileSample).keystrokeFeatures;
      if (isFlat) {
        throw new Error(
          "enrollForModality(mobile-4modal) requires { keystrokeFeatures, accelFeatures }, got flat 2D array",
        );
      }
    }
    return enrollMobile(userId, sample as MobileSample);
  }
  return enroll(userId, sample as number[][]);
}

export async function authenticateForModality(
  userId: string,
  modality: Modality,
  sample: number[][] | MobileSample,
  nonceHex?: string,
): Promise<AuthenticateResult | MobileAuthResult> {
  if (modality === "mobile-4modal") {
    const isFlat = !(sample as MobileSample).keystrokeFeatures;
    if (isFlat) {
      throw new Error(
        "authenticateForModality(mobile-4modal) requires { keystrokeFeatures, accelFeatures }, got flat 2D array",
      );
    }
    return authenticateMobile(userId, sample as MobileSample, nonceHex);
  }
  return authenticate(userId, sample as number[][], nonceHex);
}

// Authenticate via NDJSON streaming endpoint. Yields one parsed event
// per server-emitted line. The dashboard continuous-auth loop consumes
// the stream to drive the trust meter and lock state.
export async function* authenticateStream(
  userId: string,
  keystrokes: number[][],
  signal?: AbortSignal,
): AsyncGenerator<AuthStreamEvent, void, void> {
  const r = await fetch(`${API_BASE}/authenticate/stream`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ user_id: userId, keystrokes }),
    signal,
  });
  if (!r.ok || !r.body) {
    throw new Error(`authenticate/stream ${r.status}: ${await r.text()}`);
  }
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let nl = buf.indexOf("\n");
    while (nl !== -1) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (line.length > 0) {
        try {
          yield JSON.parse(line) as AuthStreamEvent;
        } catch {
          // Swallow malformed lines — server should never emit them.
        }
      }
      nl = buf.indexOf("\n");
    }
  }
}

export async function getAttestation(): Promise<AttestationInfo> {
  const r = await fetch(`${API_BASE}/attestation`);
  if (!r.ok) throw new Error(`attestation ${r.status}`);
  return r.json();
}

export async function getTrust(userId: string): Promise<TrustState> {
  const r = await fetch(`${API_BASE}/trust/${encodeURIComponent(userId)}`);
  if (!r.ok) throw new Error(`trust ${r.status}`);
  return r.json();
}

export async function resetTrust(userId: string): Promise<void> {
  const r = await fetch(`${API_BASE}/trust/${encodeURIComponent(userId)}/reset`, {
    method: "POST",
  });
  if (!r.ok) throw new Error(`trust reset ${r.status}`);
}

export async function listUsers(): Promise<{ users: string[] }> {
  const r = await fetch(`${API_BASE}/users`);
  if (!r.ok) throw new Error(`users ${r.status}`);
  return r.json();
}

// Aliased types from @simplewebauthn/browser — kept here so callers
// don't have to import them directly.
export type PublicKeyCredentialCreationOptionsJSON = Parameters<
  typeof import("@simplewebauthn/browser").startRegistration
>[0];

export type PublicKeyCredentialRequestOptionsJSON = Parameters<
  typeof import("@simplewebauthn/browser").startAuthentication
>[0];
