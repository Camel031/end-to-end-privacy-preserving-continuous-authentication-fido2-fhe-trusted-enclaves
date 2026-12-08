# Architecture

This page describes the deployed system in more detail than the README: who holds which key, what crosses each network link, and what each module does.

## Parties and keys

| Party | Runs | Holds | Never sees |
|---|---|---|---|
| Client (browser) | `web-next/` or `web/` | Behavioral features of its own user; optionally a per-user Trivium key (transcipher path) | Any server key |
| Authenticator host OS | `src/server/app.py` (FastAPI) on the SGX VM | Nothing secret; relays messages, keeps trust scores | Plaintext embeddings, CKKS secret key, distances |
| Enclave worker | `src/enclave/worker.py` under Gramine-SGX on the same VM | Encoders (ONNX), CKKS secret key, Paillier/DGK secret keys, FIDO2 signing key, sealed Trivium keys | The distance, the margin to the threshold, the stored template in the clear |
| Blind server | `src/fhe_remote/app.py` on a second VM without SGX | Encrypted templates, CKKS public and evaluation keys, Paillier/DGK public keys, per-user thresholds, the per-cycle mask `r`; also runs the relying-party check of the FIDO2 signature | Any secret key, any plaintext embedding, the verdict before the enclave signs it |

Keys generated inside the enclave are sealed to disk with Gramine's encrypted mount (MRSIGNER policy). The blind server is provisioned once at startup (`/init`) with the CKKS context, public key and evaluation keys, and with the public halves of the Paillier/DGK schemes (`/compare/schemes`). With `BBMAS_ATTESTATION_STRICT=1` and `BBMAS_PINNED_MRENCLAVE_HEX` set, the blind server refuses provisioning that does not come with a DCAP quote for the pinned enclave measurement.

## One authentication cycle

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as Host (FastAPI)
    participant E as Enclave worker
    participant B as Blind server
    C->>H: features (or Trivium ciphertext of the embedding)
    H->>E: embed_and_encrypt
    E->>E: ONNX encoder, L2-normalize, CKKS encrypt
    E-->>H: Enc(x)
    H->>B: /distance/blind (Enc(x))
    B->>B: Enc(D) = Enc(||x - t||^2) against stored Enc(t)
    B->>B: pick r < 2^48, Enc(D + r/2^16), keep y = tau_q + r
    B-->>H: Enc(D + r/2^16), session id
    H->>E: compare_init
    E->>E: decrypt share d = round(D * 2^16) + r
    loop DGK/Veugen comparison (relayed by the host)
        E->>B: compare messages (Paillier / DGK ciphertexts)
        B->>E: compare messages
    end
    E->>E: verdict bit b = [d <= y], sign (b, nonce, H(ct))
    E-->>H: b, ECDSA signature
    H->>B: /fido/verify (relying-party check)
    H-->>C: accept / reject, trust score
```

Two properties matter here:

1. The enclave decrypts only the blinded share `d`. Because `r` is drawn from 48 bits and `D * 2^16` is at most about 2^18, `d` hides the distance statistically (roughly 29 bits of hiding at the deployed parameters). The threshold side `y` never leaves the blind server.
2. The comparison returns one bit to the enclave. The host API on the protected path is verdict-only: `distance_squared`, `score` and `threshold` are `null` in the response.

## Earlier design and the C1 leak

The first version of the protocol (still in the code as the `decrypt_and_judge_masked` op, used only when `BBMAS_SECURE_COMPARE` is unset) added the same random value `r` to both the encrypted distance and the threshold, and let the enclave decrypt both. That hides the absolute distance from the host, but the enclave computes `(D + r) - (tau + r) = D - tau`, the exact margin. Anyone who can observe the enclave's computation (for example through an SGX side channel) learns a real-valued score for every probe, which is enough for hill-climbing template reconstruction. We found this in our own security review while writing the paper, and replaced it with the two-party comparison above ("Solution 2"). An alternative based on CKKS-to-FHEW scheme switching was prototyped and dropped: it needed N = 65536 at depth 17, took about 8 to 11 s per comparison, and the required keys could not be serialized from the OpenFHE 1.5 Python bindings.

Two bugs only showed up on SGX hardware and are worth knowing about if you change this code:

- The blinding mask overflowed a single RNS limb at scale 2^40 when the distance ciphertext was compressed to one limb, which corrupted the recovered share. `/distance/blind` therefore compresses to two limbs (`compress_to=2`); see `tests/test_secure_compare.py::test_post_distance_blind_recovers_exactly`.
- The TNO libraries start background randomness threads per scheme object. Under Gramine's fixed thread budget this made each comparison slower than the last. `src/fhe/secure_compare.py` patches randomness generation to run synchronously; `tests/test_secure_compare_relay.py::test_no_thread_leak_across_comparisons` guards it.

## Modules

| Path | Role |
|---|---|
| `src/server/app.py` | Host API: enrollment, `/authenticate` (keystroke), `/authenticate/trivium`, `/authenticate/mobile` (four-modal), streaming, attestation endpoints, trust decay and lockout |
| `src/server/webauthn_routes.py` | WebAuthn passkey registration and login for the browser client |
| `src/server/enclave_client.py` | Length-prefixed RPC client for the enclave worker, including multi-round compare sessions |
| `src/server/mobile_engine.py` | Plaintext reference implementation of the four-modal fusion (no-SGX fallback and evaluation baseline) |
| `src/enclave/worker.py` | Enclave entry point: inference, CKKS encrypt/decrypt, KeyHolder half of the comparison, FIDO2 signing, DCAP quote |
| `src/enclave/gramine.manifest.template`, `Makefile` | Gramine manifest (trusted files, encrypted `/sealed` mount, DCAP attestation) and build targets |
| `src/fhe/ckks_context.py`, `ckks_ops.py` | OpenFHE CKKS context and the depth-1 encrypted squared distance with rotation-sum |
| `src/fhe/secure_compare.py`, `secure_compare_relay.py` | Encrypted-domain blinding, share recovery, DGK/Veugen comparison, and the relay that lets each half pause between RPC calls |
| `src/fhe_remote/app.py` | Blind server: template store, `/distance/blind`, Initiator half of the comparison, FIDO2 relying-party verification, per-user thresholds |
| `src/fhe_remote/enclave_backed.py` | Host-side driver for the remote topology (provisioning handshake, secure-compare loop) |
| `src/fido/credential.py` | Enclave-bound ECDSA P-256 credential that signs `(verdict, nonce, sha256(ciphertext))` |
| `src/transcipher/` | Trivium stream cipher, 12-bit quantization, ECDH key provisioning and sealed key store; lets the client send a 397-byte ciphertext instead of a ~1 MB CKKS ciphertext |
| `src/model/`, `src/data/`, `src/eval/`, `src/export/` | Transformer encoders, SupCon/triplet training, dataset loaders (HMOG, Aalto, BB-MAS, CMU and others), EER metrics, ONNX export |
| `web-next/` | Next.js client: passkey login, keystroke pad, mobile capture of touch and motion sensors, continuous-auth view, attestation badge |
| `web/` | Earlier single-page client, served by the host at `/`, with an in-browser Trivium implementation and an Azure Attestation check of the MRENCLAVE pin |

## Requirement IDs in comments

Code comments refer to requirement IDs from the project's original specification. The ones that appear most often:

| ID | Meaning |
|---|---|
| FR-3 | Transciphering: client sends a symmetric (Trivium) ciphertext, the enclave converts it to CKKS |
| FR-4 | Biometric templates are stored only in encrypted form |
| FR-5 | Inference, CKKS encrypt/decrypt and the comparison run inside the enclave |
| FR-6 | FIDO2 two-step signature: device proof at registration, signed verdict per cycle |
| FR-7 | Chained nonces so a signed verdict cannot be replayed |
| FR-8 | Trust decay and lockout after repeated rejections |
| FR-9 | Encrypted-domain template update (EMA) and per-user thresholds |
| NFR-2 | Per-cycle latency budget |
| NFR-3 | Client uplink of at most 1 KB per cycle |
| NFR-6 | Templates are never in plaintext outside the enclave |
