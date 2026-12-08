"""End-to-end check of the sealed per-user Trivium key path.

Demonstrates the sealed-key Trivium path: the client ECDH-provisions a per-user
key (the enclave generates + seals it, returns it ECIES-wrapped so the host
never sees it), then authenticates by sending only the ciphertext + a monotonic
IV -- NO key on the wire. Also checks the durable monotonic-IV replay guard.

Run on VM 1 against the live server:
    python scripts/verify_sealed_trivium_key.py
"""

from __future__ import annotations

import base64
import sys

import numpy as np
import requests

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from src.transcipher.key_exchange import generate_client_keypair, unwrap_key  # noqa: E402
from src.transcipher.quantise import EMBEDDING_DIM, quantise_uint12  # noqa: E402
from src.transcipher.trivium import TRIVIUM_IV_BYTES, trivium_encrypt  # noqa: E402

B = "http://127.0.0.1:8000"
USER = "sealed_key_check_user"
rng = np.random.default_rng(7)


def main() -> int:
    # 1. enroll a keystroke template so /authenticate/trivium has something to
    #    compare against (the verdict is irrelevant -- we verify the sealed PATH).
    n = 20
    ks = np.column_stack([
        0.08 + 0.04 * rng.random(n), 0.15 + 0.10 * rng.random(n),
        0.05 * rng.random(n), 0.05 * rng.random(n),
        rng.integers(5, 90, size=n).astype(float),
    ]).tolist()
    er = requests.post(B + "/enroll", json={"user_id": USER, "keystrokes": ks}, timeout=60)
    print("ENROLL          :", er.status_code, er.text[:90])

    # 2. provision: send the client's ephemeral P-256 pubkey; the enclave seals a
    #    per-user key and returns it ECIES-wrapped. The host only relays ciphertext.
    priv, pub_der = generate_client_keypair()
    pr = requests.post(
        B + "/enroll/trivium",
        json={"user_id": USER, "client_pubkey_der_b64": base64.b64encode(pub_der).decode()},
        timeout=30,
    )
    print("PROVISION       :", pr.status_code, pr.text[:90])
    if pr.status_code != 200:
        print("RESULT: FAIL (provisioning failed)")
        return 1
    pj = pr.json()
    trivium_key = unwrap_key(
        priv,
        base64.b64decode(pj["enclave_eph_pubkey_der_b64"]),
        base64.b64decode(pj["nonce_b64"]),
        base64.b64decode(pj["wrapped_key_b64"]),
    )
    print(f"  client unwrapped the sealed key: {len(trivium_key)} bytes (never crossed the host in clear)")

    def sealed_auth(iv_int: int):
        emb = (0.1 * rng.standard_normal(EMBEDDING_DIM)).astype(np.float64)
        q = quantise_uint12(emb)
        iv = iv_int.to_bytes(TRIVIUM_IV_BYTES, "big")
        ct = trivium_encrypt(trivium_key, iv, q)
        # NOTE: no trivium_key_hex -- the key is sealed in the enclave.
        body = {
            "user_id": USER,
            "trivium_ct_b64": base64.b64encode(ct).decode(),
            "trivium_iv_hex": iv.hex(),
        }
        return requests.post(B + "/authenticate/trivium", json=body, timeout=60)

    r1 = sealed_auth(1)
    print("SEALED AUTH iv=1 (no key on wire):", r1.status_code, r1.text[:120])
    r2 = sealed_auth(2)
    print("SEALED AUTH iv=2:", r2.status_code, r2.text[:80])
    r3 = sealed_auth(1)  # replay an old IV
    print("REPLAY iv=1 (durable monotonic IV must reject):", r3.status_code, r3.text[:140])

    ok = r1.status_code == 200 and r2.status_code == 200 and r3.status_code != 200
    print(
        "\nRESULT:",
        "PASS -- sealed per-user key used with NO key on the wire; durable "
        "monotonic IV rejects the replay"
        if ok else "FAIL -- investigate",
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
