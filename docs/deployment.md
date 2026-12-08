# Deploying on SGX (Azure)

The paper's measurements come from a two-VM deployment on Azure. This page records the setup in enough detail to rebuild it. Host names, addresses and subscription details are deliberately left out; substitute your own.

| Role | VM size used | Notes |
|---|---|---|
| Trusted authenticator (host API + enclave worker + web client) | Standard_DC1s_v3 (1 vCPU, SGX, Ubuntu 22.04) | Needs SGX DCAP support |
| Blind server (encrypted templates, homomorphic distance, comparison Initiator, relying party) | Standard_D2s_v3 (2 vCPU, no SGX) | Reachable from the authenticator over the private VNet only |

Separate VMs are necessary for the non-collusion assumption but not sufficient: Azure does not guarantee they land on different physical hosts. A deployment that relies on non-collusion should put the blind server under a different tenant or on a dedicated host. Ours did not.

## 1. Authenticator VM: SGX and Gramine

1. Install Gramine (1.7 or later) and the Intel SGX packages from the Azure confidential computing documentation. `is-sgx-available` should report SGX1, SGX2 and FLC.
2. DCAP quotes need, on the default DCsv3 image: `libsgx-aesm-quote-ex-plugin`, `az-dcap-client` with `libdcap_quoteprov.so.1` linked into the AESM library path, and the service user in the `sgx_prv` group. Without the quote-ex plugin AESM returns error 30 at enclave init.
3. Create a Python 3.10 virtual environment and install the project (`pip install -e .`), then copy the trained model directories referenced by `configs/deploy.yaml` under `models/`.
4. Generate a Gramine signing key once (`gramine-sgx-gen-private-key`). It lives in `~/.config/gramine/` and must never be committed.
5. Build and sign the enclave:

   ```bash
   cd src/enclave
   make SGX=1 VENV_DIR=$PWD/../../.venv
   gramine-sgx-sigstruct-view gramine.sig   # prints MRENCLAVE
   ```

   The manifest lists every Python source file, model and config as a trusted file, so any change to them changes MRENCLAVE. Build from a directory that persists across reboots (not `/tmp`), and delete stale `__pycache__` directories before building; in our deployment leftover bytecode caches made the worker fail at boot with `EPERM`.

6. Install `scripts/fhe-enclave-worker.service` (adjust `User`, `Group` and paths) and start it. On first boot the worker generates the CKKS keys (several minutes for N = 16384 with the 512-d rotation keys) and the Paillier/DGK keys (under a second), and seals them under `state/sealed/`.

Sealed keys use the MRSIGNER policy and are bound to the physical CPU. If Azure moves the VM to another host (for example after a deallocate and start), the worker cannot unseal them and fails with `PermissionError` on `/sealed/meta.json`. Recovery: stop the worker, move `state/sealed/` aside, start the worker to regenerate keys, then restart the host API so it re-provisions the blind server. Enrolled templates are lost in that case, because they were encrypted under the old CKKS key.

## 2. Blind server VM

```bash
pip install -e .
BBMAS_PINNED_MRENCLAVE_HEX=<your MRENCLAVE> \
BBMAS_ATTESTATION_STRICT=1 \
uvicorn src.fhe_remote.app:app --host 0.0.0.0 --port 8001
```

Bind it to the private interface only. Templates and per-user thresholds are kept in memory, so restarting the blind server requires re-enrollment and a restart of the authenticator's host API (which re-sends `/init`).

## 3. Host API on the authenticator VM

```bash
FHE_FIDO_CONFIG=configs/deploy.yaml \
BBMAS_SECURE_COMPARE=1 \
BBMAS_TRANSPARENT_DEMO=0 \
BBMAS_WEBAUTHN_RP_ID=<your public host name> \
uvicorn src.server.app:app --host 127.0.0.1 --port 8000
```

- `BBMAS_SECURE_COMPARE=1` selects the verdict-only two-party comparison. Without it the host falls back to the earlier masked comparison, which leaks the margin to the enclave (see `docs/architecture.md`).
- `BBMAS_TRANSPARENT_DEMO=0` keeps the `/authenticate/demo` endpoints verdict-only. Setting it to 1 makes them return the real distance for visualization; that op is compiled into the enclave image, so the setting is an operational control, not a build-time guarantee.
- `fhe.remote_url` in `configs/deploy.yaml` must point at the blind server's private address.
- Put the API and the Next.js client (`web-next`, `npm ci && npm run build && npm start`) behind a TLS reverse proxy; WebAuthn and the browser motion-sensor APIs require HTTPS.

## 4. Pin the enclave in the clients

The browser clients check the attestation result against a pinned MRENCLAVE (`PINNED_MRENCLAVE` in `web/app.js`; `MRENCLAVE.txt` records the value of the last build we deployed). Replace it with the value printed by `gramine-sgx-sigstruct-view` for your build. The value committed here will not match a fresh build, because MRENCLAVE depends on the exact files, paths and dependency versions measured into the enclave.
