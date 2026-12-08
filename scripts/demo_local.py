"""Single-process walk-through of the verdict-only authentication cycle.

Runs the cryptographic core of one authentication cycle on a laptop, with no
SGX hardware and no trained model:

  1. The trusted side (the enclave in the deployment) generates the CKKS keys
     and the Paillier/DGK keys for the secure comparison.
  2. A user enrolls: the template embedding is CKKS-encrypted and handed to
     the blind server, which stores only the ciphertext.
  3. For each probe the blind server computes Enc(Dist^2) homomorphically and
     blinds it with a fresh random mask r: Enc(Dist^2 + r / 2^k).
  4. The trusted side decrypts only the blinded share d = round(Dist^2 * 2^k) + r.
  5. Both parties run the DGK/Veugen two-party comparison on [d <= tau_q + r];
     the trusted side learns one bit (accept / reject) and nothing else.

Embeddings are synthetic unit vectors (a genuine probe is the template plus
small noise, an impostor is an unrelated random vector), so this demo shows the
protocol, not biometric accuracy. The parameters are the deployed ones: CKKS
N=16384 with 128-bit security, Paillier-2048, DGK-1024, k=16, 48-bit mask.

    python scripts/demo_local.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fhe import secure_compare as sc  # noqa: E402
from src.fhe.ckks_context import create_ckks_context  # noqa: E402
from src.fhe.ckks_ops import encrypted_distance_squared  # noqa: E402
from src.fhe.secure_compare_relay import RelaySession, drive_local  # noqa: E402


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dim", type=int, default=128, help="embedding dimension")
    ap.add_argument("--tau", type=float, default=0.3078, help="distance threshold (not squared)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    tau_sq = args.tau ** 2
    l_bits = sc.comparison_bit_length()

    print("== setup (trusted side)")
    t0 = time.perf_counter()
    ckks = create_ckks_context(poly_degree=16384, scale_bits=40, security_level=128,
                               embedding_dim=args.dim)
    print(f"   CKKS N=16384, 128-bit, depth 2      keygen {1000 * (time.perf_counter() - t0):7.0f} ms")
    t0 = time.perf_counter()
    full = sc.generate_keyholder_schemes(l_bits=l_bits)
    pub = sc.derive_initiator_schemes(*full)
    print(f"   Paillier-2048 + DGK-1024            keygen {1000 * (time.perf_counter() - t0):7.0f} ms")
    print(f"   blind server holds a secret key? {not sc.initiator_has_no_secret_key(pub[0])}")

    template = unit(rng.standard_normal(args.dim))
    ct_template = ckks.encrypt(template)  # what the blind server stores
    print(f"\n== enroll: template stored on the blind server as a CKKS ciphertext")
    print(f"   threshold tau^2 = {tau_sq:.5f}\n")

    probes = [
        ("genuine", unit(template + 0.025 * rng.standard_normal(args.dim))),
        ("genuine", unit(template + 0.030 * rng.standard_normal(args.dim))),
        ("impostor", unit(rng.standard_normal(args.dim))),
        ("impostor", unit(template + 0.060 * rng.standard_normal(args.dim))),
    ]

    header = f"{'probe':<9} {'Dist^2 (reference)':>18} {'share d seen by enclave':>24} {'verdict':>8} {'2PC ms':>7}"
    print(header)
    print("-" * len(header))
    for i, (kind, probe) in enumerate(probes, start=1):
        ref = float(np.sum((template - probe) ** 2))  # computed in the clear only for this printout

        ct_probe = ckks.encrypt(probe)
        # Blind server: homomorphic distance, then encrypted-domain blinding.
        ct_dist = encrypted_distance_squared(ckks.crypto_context, ct_template, ct_probe,
                                             vector_dim=args.dim, compress_to=2)
        ct_blinded, r = sc.blind_distance_ct(ckks.crypto_context, ct_dist)
        y = sc.quantize(tau_sq) + r  # stays on the blind server

        # Trusted side: decrypts only the blinded share.
        d = sc.recover_share(ckks.decrypt(ct_blinded)[0])

        t0 = time.perf_counter()
        enclave = RelaySession(lambda comm, d=d, i=i: sc.keyholder_compare(
            comm, l_bits=l_bits, d_share=d, scheme_paillier=full[0], scheme_dgk=full[1],
            other_party="server", session_id=i))
        server = RelaySession(lambda comm, y=y, i=i: sc.initiator_compare(
            comm, l_bits=l_bits, y_value=y, scheme_paillier=pub[0], scheme_dgk=pub[1],
            other_party="enclave", session_id=i))
        verdict = int(drive_local(enclave, server))
        ms = 1000 * (time.perf_counter() - t0)

        word = "ACCEPT" if verdict else "REJECT"
        print(f"{kind:<9} {ref:>18.5f} {d:>24d} {word:>8} {ms:>7.0f}")
        expected = ref <= tau_sq
        if bool(verdict) != expected:
            print(f"   note: reference says {'accept' if expected else 'reject'}; "
                  f"probe is within CKKS error of the threshold")

    print("\nThe enclave only ever saw d (Dist^2 * 2^16 plus a 48-bit random mask) and one bit.")


if __name__ == "__main__":
    main()
