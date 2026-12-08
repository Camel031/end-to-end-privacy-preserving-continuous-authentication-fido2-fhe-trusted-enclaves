# An End-to-End Privacy-Preserving Continuous Authentication System Based on FIDO2 and FHE in Trusted Enclaves

This is the code for our paper at IEEE DSC 2026 (Yi-Cian Huang and Po-Wen Chi). The system keeps checking, throughout a session, that the person using a session is still the person who logged in, based on how they type and how they hold and touch their phone. It does this without any server ever holding a user's behavioral template or a match score in the clear.

It is a research prototype. It ran on Azure (an SGX VM plus an ordinary VM) for the measurements in the paper, and everything except the enclave itself also runs on a laptop.

![Local run of the verdict-only authentication cycle](docs/images/demo_local.png)

*Output of `python scripts/demo_local.py`: one enrollment and four probes through CKKS distance, encrypted-domain blinding and the two-party comparison, on a laptop. The embeddings are synthetic; the reference distance column is computed in the clear by the demo only so you can check the verdicts.*

## The problem

A login (password, passkey) proves who started a session, not who is using it ten minutes later. Behavioral biometrics can answer the second question continuously, but a server that stores behavioral templates holds data that cannot be revoked like a password, and even a bare similarity score per attempt can be used to rebuild a template by hill-climbing.

## What the system does

Each authentication cycle:

1. The client sends behavioral features (keystroke timings; on phones also touch, accelerometer and gyroscope). On the transcipher path it instead computes the embedding itself and sends a 397-byte Trivium ciphertext.
2. Inside an SGX enclave, a Transformer encoder turns the features into a 128-d embedding (512-d for the four-modal phone path), which is encrypted with CKKS.
3. A separate blind server, which stores only encrypted templates, computes the encrypted squared distance and adds a random mask r to it while it is still encrypted.
4. The enclave decrypts only the masked value. The enclave and the blind server then run a DGK/Veugen secure comparison, and the enclave learns one bit: accept or reject.
5. The enclave signs that bit, bound to a fresh nonce and to the ciphertext, with a FIDO2 credential (ECDSA P-256) whose public key was registered with a DCAP attestation quote. The relying party verifies the signature.

A trust score decays on rejections and locks the session after repeated failures.

## Threat model in plain terms

- The blind server is honest but curious: it follows the protocol and tries to learn templates or scores from what it stores and sees. It never gets a secret key.
- The operating system of the authenticator VM is untrusted. Keys, the encoder and every decryption live in the enclave; the host only relays ciphertexts and the final bit.
- The blind server and the authenticator do not collude. This is an assumption, not something the architecture enforces (see Limitations).
- The relying party trusts a verdict only if it carries a valid signature from an enclave whose measurement (MRENCLAVE) matches the pinned value.

Out of scope: a malicious (protocol-deviating) blind server, SGX microarchitectural attacks beyond the leakage discussed below, and malware on the user's own device, which could record and replay that user's typing.

## Architecture

```mermaid
flowchart LR
    subgraph Client["Client (browser)"]
        W["web-next / web<br/>features, passkey,<br/>attestation check"]
    end
    subgraph VM1["Authenticator VM (SGX)"]
        H["Host API<br/>src/server<br/>(untrusted OS)"]
        subgraph Enc["Gramine-SGX enclave"]
            E["src/enclave/worker.py<br/>encoders, CKKS secret key,<br/>Paillier/DGK keys, FIDO2 key"]
        end
    end
    subgraph VM2["Blind server VM (no SGX)"]
        B["src/fhe_remote/app.py<br/>Enc(templates), Enc(distance),<br/>blinding, 2PC Initiator,<br/>FIDO2 relying party"]
    end
    AAS["Azure Attestation"]
    W -- "features or Trivium ciphertext" --> H
    H <-- "local RPC" --> E
    H <-- "CKKS ciphertexts,<br/>2PC messages" --> B
    W -. "DCAP quote check" .-> AAS
    H -- "verdict + signature" --> W
```

Who holds which key, the per-cycle message sequence and a module-by-module map are in [docs/architecture.md](docs/architecture.md).

| Component | Where |
|---|---|
| Host API (enroll, authenticate, streaming, attestation, trust policy) | `src/server/` |
| Enclave worker, Gramine manifest and build | `src/enclave/` |
| CKKS context and encrypted distance; blinding and secure comparison | `src/fhe/` |
| Blind server and the host-side driver for it | `src/fhe_remote/` |
| Enclave FIDO2 credential | `src/fido/` |
| Trivium transciphering, quantization, sealed per-user keys | `src/transcipher/` |
| Encoders, training, dataset loaders, metrics, ONNX export | `src/model/`, `src/data/`, `src/eval/`, `src/export/` |
| Browser clients | `web-next/` (Next.js), `web/` (single page) |
| Benchmarks, evaluation and deployment scripts | `scripts/` |
| Configurations (deployed: `deploy.yaml`; laptop: `local.yaml`) | `configs/` |

## Running it

Requirements: Python 3.10, OpenFHE 1.5 with its Python bindings (`openfhe`), and for the web client Node 20. Install the Python package and test tools:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Tests (no SGX needed)

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

The plugin variable stops a pytest plugin shipped with the TNO MPC packages from loading (it needs `pytest_asyncio`). Tests that need trained models or datasets skip themselves when those files are missing.

### Protocol demo (no SGX, no models)

```bash
python scripts/demo_local.py
```

This runs the cryptographic core of the cycle in one process with the deployed parameters (CKKS N = 16384 at 128-bit security, Paillier-2048, DGK-1024).

### Local server (no SGX)

`configs/local.yaml` loads the Aalto keystroke encoder from `models/aalto_supcon_20000u_T0p05_keyemb_ms_s0/`. Weights are not published; [docs/evaluation.md](docs/evaluation.md#1-train-the-encoders) gives the download, `train.py` and export commands that produce that directory. Then:

```bash
FHE_FIDO_CONFIG=configs/local.yaml uvicorn src.server.app:app --port 8000
cd web-next && npm ci && npm run dev      # http://localhost:3000, proxies /api to :8000
```

`configs/local.yaml` runs inference, CKKS and the distance in one process. That is useful for working on the API and the client, but it has none of the trust separation of the real deployment, and the verdict comes from plain decryption rather than the two-party comparison.

### SGX deployment

The two-VM Azure setup (DC1s_v3 for the enclave, D2s_v3 for the blind server), the Gramine build, attestation pinning, and the recovery procedure when Azure migrates an SGX VM are described in [docs/deployment.md](docs/deployment.md).

## Results

Reproduction commands and the exact conditions are in [docs/evaluation.md](docs/evaluation.md). In short:

- Accuracy (HMOG, 99 subjects, subject-disjoint 69/15/15, cross-session): four-modal equal-weight EER 3.5% over the 30 held-out subjects (95% bootstrap CI 1.3% to 5.1%); 3.4% with nested cross-validation. On the 15 test subjects, four modalities give 2.94% against 6.99% for keystroke alone.
- Protected path: replaying all 1785 held-out test probes through the live deployment gave the same verdict as the plaintext pipeline for 1784 of them. The one disagreement sat 3.5e-4 from the threshold.
- Cost on Azure, keystroke path (`docs/eval/latency_bandwidth_e73841f9.md`): median 466 ms per cycle with plaintext features (1511 B uplink) and 471 ms on the transcipher path (397 B uplink).
- Also reported in the paper, without raw output in this repository: the keystroke cycle splits into about 195 ms homomorphic distance and 227 ms two-party comparison (Table II); a four-modal cycle takes about 1.56 s; throughput saturates near 2.6 authentications per second on the 2-vCPU blind server.

## Limitations

These are also stated in the paper.

- The masked-distance leak (C1) and its fix. Our first protocol added the same random mask to the encrypted distance and to the threshold and let the enclave decrypt both. The difference of the two is the exact margin to the threshold, so an attacker who could observe the enclave's computation would get a real-valued score per attempt, which is enough for template hill-climbing. The final design blinds only the distance, inside the encryption, keeps the masked threshold on the blind server, and decides with a DGK/Veugen two-party comparison, so the enclave learns one bit per cycle. The old op is still in the enclave image and is used only if `BBMAS_SECURE_COMPARE` is not set. Details: [docs/architecture.md](docs/architecture.md#earlier-design-and-the-c1-leak).
- What still leaks: the verdict bit itself, to whoever receives it. Repeated queries are rate-limited only by the lockout policy. The enclave also holds the plaintext embedding for the moment it encrypts it.
- Non-collusion is assumed, not enforced. Two VMs in the same Azure region may share physical hardware; we did not use separate tenants or dedicated hosts.
- Security levels are not uniform: CKKS is configured for 128-bit security, but Paillier-2048 gives about 112 bits, DGK-1024 about 80 bits, and Trivium has an 80-bit key. Breaking the DGK or Paillier modulus would expose the masked share and the margin.
- Accuracy was measured on the plaintext pipeline. The replay shows the protected path agrees at the deployed operating point, but an EER measured fully under encryption across thresholds was not done. With 30 held-out subjects the confidence interval is wide.
- HMOG accelerometer data is gravity-subtracted and its gyroscope is in rad/s; browser sensor APIs report differently, so accuracy for real phone users may be lower than the dataset result.
- The `/authenticate/demo` endpoints can return real distances when `BBMAS_TRANSPARENT_DEMO=1`. The deployment ran with it off, but the op is part of the enclave image; a production build should leave it out.
- The four-modal path takes about 1.56 s per cycle (reported in the paper), dominated by running four encoders in the enclave.

## Citation

```bibtex
@inproceedings{huang2026fido2fhe,
  author    = {Yi-Cian Huang and Po-Wen Chi},
  title     = {An End-to-End Privacy-Preserving Continuous Authentication System
               Based on {FIDO2} and {FHE} in Trusted Enclaves},
  booktitle = {Proceedings of the IEEE Conference on Dependable and Secure Computing (DSC)},
  year      = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). No datasets are included. The loaders support HMOG, Aalto 136M Keystrokes, SU-AIS BB-MAS, the CMU keystroke benchmark, Edge Hill KMT, SapiMouse and Balabit; each must be obtained from its publisher and is subject to its own terms (sources in [docs/evaluation.md](docs/evaluation.md#data)). The secure comparison uses the TNO MPC libraries (Apache 2.0) as dependencies.
