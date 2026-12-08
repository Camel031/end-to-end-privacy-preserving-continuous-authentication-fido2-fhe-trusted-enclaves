"""
Local verification of the Solution 2 (C1 fix) secure-comparison core, exercising
the ACTUAL deployment code path in ``src/fhe/secure_compare.py`` (amortized keygen
+ the enclave/server key split), not an inline copy.

Design (closes C1: the enclave never decrypts the bare margin):
  1. server has Enc_CKKS(Dist^2). It additively blinds in the ENCRYPTED domain:
     ct_b = Enc(Dist^2 + r/2^k), r a fresh integer mask in [0, 2^MASK_BITS)
     (``secure_compare.blind_distance_ct``).
  2. enclave decrypts ONLY the blinded share d = round((Dist^2)*2^k) + r
     (``secure_compare.recover_share``). The enclave never holds the bare margin;
     a side channel reading enclave memory sees d, which hides Dist^2_q to
     ~ (MASK_BITS - value_bits) bits.
  3. server forms y = tau_q + r (it knows tau and r). The verdict is
     [Dist^2 <= tau] = [Dist^2_q <= tau_q] = [d - r <= tau_q] = [d <= y].
  4. a 2-party Veugen/DGK secure comparison computes [d <= y] revealing ONLY the
     bit. Role split: enclave = KeyHolder (full schemes incl. secret keys, from
     ``generate_keyholder_schemes``); server = Initiator (public-only schemes,
     from ``derive_initiator_schemes``). Keygen happens ONCE here, as it must at
     enclave boot in deployment.

Usage:
  python scripts/verify_secure_compare.py            # fast: Paillier-1024 / DGK-512
  python scripts/verify_secure_compare.py --deploy   # deploy: Paillier-2048 / DGK-1024

The --deploy run is the pre-deploy gate (DEPLOY_PLAN Section 2 gate 3): it
validates the EXACT parameters that ship and reports the one-time keygen time and
the per-comparison compute at those sizes.
"""
import asyncio
import os
import sys
import time

import numpy as np

# repo imports
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
try:
    from src.fhe.ckks_context import create_ckks_context
    from src.fhe import secure_compare as sc
except Exception:
    from fhe.ckks_context import create_ckks_context
    from fhe import secure_compare as sc

from tno.mpc.communication import Serialization

K = sc.DEFAULT_K           # quantization bits: resolution 2^-16 ~= 1.53e-5 < 2.1e-5
TAU = 0.30                 # deployed squared-distance threshold (configs/deploy.yaml)
MASK_BITS = sc.DEFAULT_MASK_BITS
L = sc.comparison_bit_length(MASK_BITS)
SCALE = 1 << K

_DEPLOY = "--deploy" in sys.argv[1:]
if _DEPLOY:
    PARAMS = dict(key_length_paillier=sc.DEPLOY_KEY_LENGTH_PAILLIER,
                  v_bits_dgk=sc.DEPLOY_V_BITS_DGK, n_bits_dgk=sc.DEPLOY_N_BITS_DGK)
    PARAM_LABEL = (f"DEPLOY (Paillier-{sc.DEPLOY_KEY_LENGTH_PAILLIER} / "
                   f"DGK n_bits={sc.DEPLOY_N_BITS_DGK})")
else:
    PARAMS = dict(key_length_paillier=1024, v_bits_dgk=160, n_bits_dgk=512)
    PARAM_LABEL = "FAST (Paillier-1024 / DGK n_bits=512)"


class DictComm:
    """In-process async communicator (mirrors the library's test harness)."""

    def __init__(self, d):
        self.dict = d

    async def send(self, party_id, message, msg_id):
        self.dict[msg_id] = Serialization.pack(message, msg_id=msg_id, use_pickle=False)

    async def recv(self, party_id, msg_id):
        for _ in range(500_000):
            if msg_id in self.dict:
                break
            await asyncio.sleep(0.0002)
        return Serialization.unpack(self.dict.pop(msg_id))[1]


# Keygen ONCE (the expensive part), exactly as the enclave does at boot.
print(f"params: k={K} tau={TAU} mask_bits={MASK_BITS} L={L}")
print(f"generating schemes [{PARAM_LABEL}] ...", flush=True)
_t_keygen = time.time()
FULL = sc.generate_keyholder_schemes(l_bits=L, **PARAMS)   # enclave KeyHolder (secret keys)
PUB = sc.derive_initiator_schemes(*FULL)                   # server Initiator (public only)
KEYGEN_S = time.time() - _t_keygen
assert sc.initiator_has_no_secret_key(PUB[0]), "server must hold no Paillier secret key"
print(f"schemes ready in {KEYGEN_S:.1f} s (one-time, amortized at enclave boot)", flush=True)


async def _secure_le(d: int, y: int) -> int:
    """Secure 2-party [d <= y] over the amortized key-split API; returns the bit."""
    comm = DictComm({})
    bit, _ = await asyncio.gather(
        sc.keyholder_compare(comm, l_bits=L, d_share=d,
                            scheme_paillier=FULL[0], scheme_dgk=FULL[1],
                            other_party="server", session_id=1),
        sc.initiator_compare(comm, l_bits=L, y_value=y,
                            scheme_paillier=PUB[0], scheme_dgk=PUB[1],
                            other_party="enclave", session_id=1),
    )
    return int(bit)


def run_cycle(cc, dist2: float):
    """One protected verdict; returns (verdict_bit, d, r, share_exact)."""
    ct = cc.encrypt(np.array([float(dist2)]))
    ct_b, r = sc.blind_distance_ct(cc.crypto_context, ct, k=K, mask_bits=MASK_BITS)
    d = sc.recover_share(cc.decrypt(ct_b)[0], k=K)     # enclave's ONLY plaintext
    tau_q = sc.quantize(TAU, k=K)
    y = tau_q + r                                      # server-side value
    share_exact = (d - r) == sc.quantize(dist2, k=K)
    bit = asyncio.run(_secure_le(d, y))                # [d <= y] = [dist2 <= tau]
    return bit, d, r, share_exact


def main():
    cc = create_ckks_context()
    # operating-range grid + the paper-critical near-threshold cases
    grid = [0.0, 0.05, 0.15, 0.25, 0.29, 0.31, 0.5, 1.0, 2.0, 3.7, 4.0]
    near = [TAU - 2.1e-5, TAU + 2.1e-5, TAU - 1e-6, TAU + 1e-6, TAU - 1e-4, TAU + 1e-4]
    cases = grid + near

    step = 1.0 / SCALE  # quantization resolution (2^-16 ~= 1.5e-5)
    tau_q = round(TAU * SCALE)
    flips = 0           # protocol vs the decision the system can deliver (quantized)
    res_flips = 0       # quantized vs true decision, only counted when resolvable
    share_fail = 0
    t0 = time.time()
    n = 0
    for dist2 in cases:
        bit, d, r, share_exact = run_cycle(cc, dist2)
        q_expected = 1 if round(dist2 * SCALE) <= tau_q else 0   # what the protocol implements
        true_expected = 1 if dist2 <= TAU else 0
        ok = bit == q_expected                                   # protocol correctness
        flips += 0 if ok else 1
        share_fail += 0 if share_exact else 1
        resolvable = abs(dist2 - TAU) >= step
        if resolvable and q_expected != true_expected:
            res_flips += 1
        n += 1
        tag = "OK  " if ok else "FLIP"
        note = "" if resolvable else "  (sub-resolution: |margin| < quant step)"
        print(f"  {tag} dist2={dist2:.6f} margin={dist2-TAU:+.6f} verdict={bit} quant_decision={q_expected} true={true_expected} share_exact={share_exact}{note}")
    dt = time.time() - t0

    value_bits = (round(4.0 * SCALE)).bit_length()      # max |dist2_q|
    hiding = MASK_BITS - value_bits
    print("\n=== SUMMARY ===")
    print(f"params: {PARAM_LABEL}")
    print(f"cases={n}")
    print(f"protocol_flips (vs quantized decision the system delivers): {flips}")
    print(f"share_recovery_failures: {share_fail}")
    print(f"resolution_flips (quantized vs true decision, |margin| >= {1.0/SCALE:.2e}): {res_flips}")
    print(f"quantization step 2^-{K} = {1.0/SCALE:.2e} < paper nearest-decision margin 2.1e-5, so every real operating point is resolved")
    print(f"statistical hiding of the margin in d: ~{hiding} bits (mask {MASK_BITS} - value {value_bits})")
    print(f"one-time keygen (amortized at enclave boot): {KEYGEN_S:.1f} s")
    print(f"avg per-cycle secure-comparison wall time: {dt/n*1000:.0f} ms (compute only, in-process)")
    ok = flips == 0 and share_fail == 0 and res_flips == 0
    print("RESULT:", "PASS (protocol exact, shares exact, all resolvable margins correct)" if ok else "CHECK NEEDED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
