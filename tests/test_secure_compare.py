"""Local verification of the Solution 2 secure-comparison core with the REAL
key split (enclave=KeyHolder holds the secret keys; server=Initiator public-only).

Runs in-process over an async dictionary communicator; uses the project's CKKS
context for the encrypted-domain blind. Confirms:
  * the server (Initiator) never holds a Paillier secret key,
  * the enclave decrypts only the blinded share d (never the bare margin),
  * the joint verdict equals the quantized decision at every resolvable margin,
    including the 2.1e-5 near-threshold case.
"""
from __future__ import annotations

import asyncio
import os
import secrets
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
try:
    from src.fhe.ckks_context import create_ckks_context
    from src.fhe.ckks_ops import encrypted_distance_squared
    from src.fhe import secure_compare as sc
except Exception:  # running with src/ on path
    from fhe.ckks_context import create_ckks_context
    from fhe.ckks_ops import encrypted_distance_squared
    from fhe import secure_compare as sc

from tno.mpc.communication import Serialization
from tno.mpc.protocols.secure_comparison import Initiator, KeyHolder

K = sc.DEFAULT_K
TAU = 0.30
MASK_BITS = sc.DEFAULT_MASK_BITS
L = sc.comparison_bit_length(MASK_BITS)
# fast test-grade crypto params (deployment uses 2048 / 2048)
KW = dict(key_length_paillier=1024, v_bits_dgk=160, n_bits_dgk=512)


class DictComm:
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


async def _exchange_schemes():
    """Run only the scheme handshake; return (keyholder, initiator)."""
    d = {}
    comm = DictComm(d)
    kh = KeyHolder(L, communicator=comm, other_party="server", session_id=1)
    init = Initiator(L, communicator=comm, other_party="enclave", session_id=1)
    await asyncio.gather(
        kh.make_and_send_encryption_schemes(session_id=1, **KW),
        init.receive_encryption_schemes(session_id=1),
    )
    return kh, init


def test_initiator_has_no_secret_key():
    kh, init = asyncio.run(_exchange_schemes())
    assert sc.initiator_has_no_secret_key(init.scheme_paillier), \
        "server (Initiator) must not hold a Paillier secret key"
    assert getattr(kh.scheme_paillier, "secret_key", None) is not None, \
        "enclave (KeyHolder) must hold the Paillier secret key"


async def _verdict(cc, dist2: float) -> tuple[int, bool]:
    # server: blind Enc(Dist^2) in the encrypted domain
    ct = cc.encrypt(np.array([float(dist2)]))
    ct_b, r = sc.blind_distance_ct(cc.crypto_context, ct, k=K, mask_bits=MASK_BITS)
    # enclave: decrypt only the blinded share
    d = sc.recover_share(cc.decrypt(ct_b)[0], k=K)
    share_exact = (d - r) == sc.quantize(dist2, k=K)
    # server: y = tau_q + r ; joint comparison reveals only the bit
    y = sc.quantize(TAU, k=K) + r
    comm = DictComm({})
    bit, _ = await asyncio.gather(
        sc.keyholder_run(comm, l_bits=L, d_share=d, other_party="server", session_id=1, **KW),
        sc.initiator_run(comm, l_bits=L, y_value=y, other_party="enclave", session_id=1),
    )
    return int(bit), share_exact


def test_end_to_end_verdicts():
    cc = create_ckks_context()
    step = 1.0 / (1 << K)
    tau_q = sc.quantize(TAU, k=K)
    cases = [0.0, 0.25, 0.29, 0.31, 0.5, 2.0, 4.0,
             TAU - 2.1e-5, TAU + 2.1e-5, TAU - 1e-4, TAU + 1e-4]
    for dist2 in cases:
        bit, share_exact = asyncio.run(_verdict(cc, dist2))
        q_expected = 1 if round(dist2 * (1 << K)) <= tau_q else 0
        assert share_exact, f"share recovery not exact at dist2={dist2}"
        assert bit == q_expected, f"verdict {bit} != quantized {q_expected} at dist2={dist2}"
        if abs(dist2 - TAU) >= step:
            true_expected = 1 if dist2 <= TAU else 0
            assert q_expected == true_expected, f"resolution flip at dist2={dist2}"


async def _amortized_verdict(full, pub, d: int, y: int) -> int:
    """One comparison using PRE-GENERATED schemes (no keygen in the run)."""
    comm = DictComm({})
    bit, _ = await asyncio.gather(
        sc.keyholder_compare(comm, l_bits=L, d_share=d,
                             scheme_paillier=full[0], scheme_dgk=full[1],
                             other_party="server", session_id=1),
        sc.initiator_compare(comm, l_bits=L, y_value=y,
                             scheme_paillier=pub[0], scheme_dgk=pub[1],
                             other_party="enclave", session_id=1),
    )
    return int(bit)


def test_amortized_keygen_runs_once_across_comparisons(monkeypatch):
    """The deployment path must generate the Paillier/DGK keypairs ONCE and reuse
    them across many comparisons; per-call keygen is the dominant latency cost."""
    counts = {"paillier": 0, "dgk": 0}
    orig_p = sc.Paillier.from_security_parameter
    orig_d = sc.DGK.from_security_parameter

    def counting_p(*a, **k):
        counts["paillier"] += 1
        return orig_p(*a, **k)

    def counting_d(*a, **k):
        counts["dgk"] += 1
        return orig_d(*a, **k)

    monkeypatch.setattr(sc.Paillier, "from_security_parameter", staticmethod(counting_p))
    monkeypatch.setattr(sc.DGK, "from_security_parameter", staticmethod(counting_d))

    # generate ONCE
    full = sc.generate_keyholder_schemes(**KW)
    pub = sc.derive_initiator_schemes(*full)
    assert sc.initiator_has_no_secret_key(pub[0]), "derived Initiator Paillier must be public-only"

    # run several comparisons reusing the same schemes
    assert asyncio.run(_amortized_verdict(full, pub, d=100, y=200)) == 1   # 100 <= 200
    assert asyncio.run(_amortized_verdict(full, pub, d=300, y=200)) == 0   # 300 >  200
    assert asyncio.run(_amortized_verdict(full, pub, d=200, y=200)) == 1   # 200 <= 200

    # keygen happened exactly once total, not once per comparison
    assert counts == {"paillier": 1, "dgk": 1}, f"keygen not amortized: {counts}"


def _post_distance_share(cc, dist2_target: float, compress_to):
    """Blind a ciphertext that went through ``encrypted_distance_squared`` (the
    DEPLOYMENT path), then recover the share. Returns (unblinded_q, recovered)."""
    raw = cc.crypto_context
    rng = np.random.default_rng(7)
    dim = 128
    t = rng.standard_normal(dim); t /= np.linalg.norm(t)
    d = rng.standard_normal(dim); d -= d.dot(t) * t; d /= (np.linalg.norm(d) + 1e-12)
    live = t + np.sqrt(max(dist2_target, 0.0)) * d
    ct_dist = encrypted_distance_squared(
        raw, cc.encrypt(t), cc.encrypt(live), vector_dim=dim, compress_to=compress_to)
    q0 = round(float(cc.decrypt(ct_dist)[0]) * (1 << K))      # unblinded quantized
    ct_b, r = sc.blind_distance_ct(raw, ct_dist, k=K, mask_bits=MASK_BITS)
    rec = sc.recover_share(cc.decrypt(ct_b)[0], k=K) - r
    return q0, rec


def test_post_distance_blind_recovers_exactly():
    """Regression for the deployed precision bug: the encrypted-domain mask must
    be applied to a ciphertext with >= 2 RNS limbs. A single-limb (compress_to=1)
    post-distance ciphertext cannot hold the ~2^mask_bits mask and corrupts the
    recovered share; the earlier verify used a FRESH cc.encrypt(Dist^2) (full
    precision) and so missed this. The secure path now uses compress_to=2."""
    cc = create_ckks_context()
    # the fix: 2 limbs -> exact recovery across the operating range
    for dist2 in (0.0, 0.1, 0.3, 1.0, 3.0):
        q0, rec = _post_distance_share(cc, dist2, compress_to=2)
        assert rec == q0, f"compress_to=2 share corrupted at dist2={dist2}: {rec} != {q0}"
    # the bug it guards against: a single-limb ciphertext corrupts the share
    q0_1, rec_1 = _post_distance_share(cc, 0.3, compress_to=1)
    assert rec_1 != q0_1, (
        "compress_to=1 unexpectedly recovered exactly; the single-limb mask "
        "hazard may have changed -- re-check the secure path's compress level"
    )


def _main():
    print(f"L={L} mask_bits={MASK_BITS} k={K} tau={TAU}")
    print("checking key split (Initiator has no secret key) ...", flush=True)
    test_initiator_has_no_secret_key()
    print("  OK: server holds public schemes only; enclave holds the secret key")
    print("checking end-to-end verdicts (real key split + CKKS blind) ...", flush=True)
    cc = create_ckks_context()
    step = 1.0 / (1 << K)
    tau_q = sc.quantize(TAU, k=K)
    cases = [0.0, 0.25, 0.29, 0.31, 0.5, 2.0, 4.0,
             TAU - 2.1e-5, TAU + 2.1e-5, TAU - 1e-4, TAU + 1e-4]
    flips = 0
    for dist2 in cases:
        bit, share_exact = asyncio.run(_verdict(cc, dist2))
        q_expected = 1 if round(dist2 * (1 << K)) <= tau_q else 0
        ok = (bit == q_expected) and share_exact
        flips += 0 if ok else 1
        print(f"  {'OK ' if ok else 'BAD'} dist2={dist2:.6f} verdict={bit} quant={q_expected} share_exact={share_exact}")
    print("RESULT:", "PASS" if flips == 0 else f"FAIL ({flips})")


if __name__ == "__main__":
    _main()
