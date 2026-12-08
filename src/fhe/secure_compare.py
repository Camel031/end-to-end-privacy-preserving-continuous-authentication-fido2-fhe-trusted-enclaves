"""Solution 2 secure-comparison core: a C1-safe verdict.

Background. The legacy masked path (``worker.py:_handle_decrypt_and_judge_masked``)
has the blind server return ``Enc(Dist^2 + r)`` and ``Enc(tau + r)`` with the
SAME ``r``; the enclave decrypts BOTH, so an in-enclave side channel recovers the
exact margin ``Dist^2 - tau`` (bug C1).

This module replaces that with a 2-party secure comparison so that the enclave
decrypts ONLY a blinded share and the parties jointly learn ONLY the verdict bit:

  1. server blinds in the encrypted domain:  ``ct_b = Enc(Dist^2 + r/2^k)``,
     ``r`` a fresh integer mask in ``[0, 2^mask_bits)``.
  2. enclave decrypts only ``d = round(Dist^2 * 2^k) + r``  (never the bare margin;
     a side channel sees ``d``, which hides ``Dist^2_q`` to ~``mask_bits - value_bits``
     statistical bits).
  3. server holds ``y = tau_q + r`` (it knows ``tau`` and ``r``).
     The verdict is ``[Dist^2 <= tau] = [Dist^2_q <= tau_q] = [d <= y]``.
  4. a Veugen/DGK 2-party comparison computes ``[d <= y]`` revealing only the bit.

Role split in deployment (closes C1):
  * enclave = ``KeyHolder``  -> holds the Paillier (and DGK) secret keys; learns
    only blinded protocol intermediates and the final verdict bit.
  * server  = ``Initiator``  -> holds the public schemes only; never sees a key.

The comparison is driven over an injected ``Communicator`` (async ``send``/``recv``
keyed by ``msg_id``), so the same code runs over the in-process test harness and
over the enclave<->server RPC transport.
"""
from __future__ import annotations

import secrets
from typing import Any, Protocol

from tno.mpc.encryption_schemes.dgk import DGK
from tno.mpc.encryption_schemes.paillier import Paillier
from tno.mpc.encryption_schemes.utils import next_prime
from tno.mpc.protocols.secure_comparison import Initiator, KeyHolder
import tno.mpc.encryption_schemes.templates.randomized_encryption_scheme as _tno_res


# --- No background randomness-generation workers (critical for SGX) ---------
# Every TNO encryption scheme boots `nr_of_threads` daemon `generation_worker`
# threads to PRECOMPUTE encryption randomizers. Each per-comparison scheme object
# (the public copy KeyHolder.make_and_send_encryption_schemes sends, and the
# scheme Initiator.receive_encryption_schemes deserializes) starts its own
# workers, and each worker holds a reference back to its scheme -- a cycle the GC
# can never collect, so the worker (and scheme) lives forever. Result: ~2-4 leaked
# daemon threads PER comparison. On a normal host this only wastes a little RAM,
# but under Gramine-SGX it exhausts the enclave's TCS slots / EPC and the
# per-cycle latency degrades monotonically (measured 5 s -> 35 s over ~12 cycles).
# Forcing zero workers makes randomness synchronous (generated on demand at
# encrypt/serialize time) -- still fresh and semantically secure, no leaked
# threads, and in practice ~10x faster per comparison (no thread-spawn churn).
_tno_orig_boot_generation = _tno_res.Randomness.boot_generation


def _boot_generation_no_workers(self, nr_of_threads=None, path=None, start_generation=True):  # noqa: ANN001
    return _tno_orig_boot_generation(self, 0, path, False)


_tno_res.Randomness.boot_generation = _boot_generation_no_workers
# ----------------------------------------------------------------------------

DEFAULT_K = 16            # quantization bits: resolution 2^-16 ~= 1.53e-5
DEFAULT_MASK_BITS = 48    # encrypted-domain mask width (<= ~50 CKKS exact ceiling)

# Deployment-grade comparison parameters. Soundness rests on the Paillier
# modulus, so Paillier-2048; DGK only hides per-bit values within one comparison,
# so n_bits=1024 is adequate (and avoids the ~140 s keygen of n_bits=2048).
DEPLOY_KEY_LENGTH_PAILLIER = 2048
DEPLOY_V_BITS_DGK = 160
DEPLOY_N_BITS_DGK = 1024

# protocol message ids for the share / result exchange (distinct from the
# library's internal comparison messages)
_MSG_ENC_D = "sol2.enc_d"
_MSG_ENC_BIT = "sol2.enc_bit"


class Communicator(Protocol):
    async def send(self, party_id: str, message: Any, msg_id: str) -> None: ...
    async def recv(self, party_id: str, msg_id: str) -> Any: ...


def comparison_bit_length(mask_bits: int = DEFAULT_MASK_BITS) -> int:
    """Bit length L covering the shares d, y (both < 2^L)."""
    return mask_bits + 4


def quantize(value: float, k: int = DEFAULT_K) -> int:
    return round(value * (1 << k))


def blind_distance_ct(crypto_context: Any, ct_dist: Any,
                      k: int = DEFAULT_K, mask_bits: int = DEFAULT_MASK_BITS) -> tuple[Any, int]:
    """Server side: additively blind Enc(Dist^2) in the encrypted domain.

    Returns (ct_blinded, r) where the enclave will decrypt to
    ``d = round(Dist^2 * 2^k) + r``. ``r`` stays on the server.
    """
    r = secrets.randbelow(1 << mask_bits)
    blind_pt = crypto_context.MakeCKKSPackedPlaintext([r / (1 << k)])
    return crypto_context.EvalAdd(ct_dist, blind_pt), r


def recover_share(decrypted_slot0: float, k: int = DEFAULT_K) -> int:
    """Enclave side: the only plaintext the enclave handles -- the blinded share
    ``d = round(Dist^2 * 2^k) + r``. The bare margin is never materialised."""
    return round(float(decrypted_slot0) * (1 << k))


async def keyholder_run(comm: Communicator, *, l_bits: int, d_share: int,
                        other_party: str = "server", session_id: int = 1,
                        key_length_paillier: int = DEPLOY_KEY_LENGTH_PAILLIER,
                        v_bits_dgk: int = DEPLOY_V_BITS_DGK,
                        n_bits_dgk: int = DEPLOY_N_BITS_DGK) -> int:
    """Enclave (KeyHolder) half, keygen-per-call. Generates the secret keys, runs
    the comparison, and returns the cleartext verdict bit ``[d_share <= y_server]``.

    The server (Initiator) never receives a secret key. NOTE: this convenience
    wrapper regenerates the keypairs on every call; the deployment path uses
    ``generate_keyholder_schemes`` once at boot + ``keyholder_compare`` per cycle
    to amortize the keygen.
    """
    kh = KeyHolder(l_bits, communicator=comm, other_party=other_party, session_id=session_id)
    await kh.make_and_send_encryption_schemes(
        session_id=session_id, key_length_paillier=key_length_paillier,
        v_bits_dgk=v_bits_dgk, n_bits_dgk=n_bits_dgk,
    )
    # send Enc(d) to the server so it can run perform_secure_comparison(Enc(d), Enc(y))
    enc_d = kh.scheme_paillier.encrypt(d_share)
    await comm.send(other_party, enc_d, f"{_MSG_ENC_D}.{session_id}")
    await kh.perform_secure_comparison()
    enc_bit = await comm.recv(other_party, f"{_MSG_ENC_BIT}.{session_id}")
    return int(kh.scheme_paillier.decrypt(enc_bit))


async def initiator_run(comm: Communicator, *, l_bits: int, y_value: int,
                        other_party: str = "enclave", session_id: int = 1) -> None:
    """Server (Initiator) half. Holds only the public schemes; computes the
    encrypted verdict and forwards it to the enclave to decrypt."""
    init = Initiator(l_bits, communicator=comm, other_party=other_party, session_id=session_id)
    await init.receive_encryption_schemes(session_id=session_id)
    enc_d = await comm.recv(other_party, f"{_MSG_ENC_D}.{session_id}")
    enc_y = init.scheme_paillier.encrypt(y_value)
    enc_bit = await init.perform_secure_comparison(enc_d, enc_y)
    await comm.send(other_party, enc_bit, f"{_MSG_ENC_BIT}.{session_id}")


def initiator_has_no_secret_key(scheme: Paillier) -> bool:
    """True iff the given Paillier scheme cannot decrypt (no secret key) --
    the property the server must satisfy after receive_encryption_schemes."""
    sk = getattr(scheme, "secret_key", "missing")
    return sk is None


# ---------------------------------------------------------------------------
# Amortized deployment path: generate the schemes ONCE at enclave boot and reuse
# them across every comparison. ``keyholder_run`` regenerates the keypairs on
# every call (~tens to >100 s of keygen per cycle at deployment parameters); the
# enclave KeyHolder must instead call ``generate_keyholder_schemes`` once at boot,
# ship the public halves to the server once (``derive_initiator_schemes``), and
# then drive each cycle through ``keyholder_compare`` / ``initiator_compare``,
# which inject the cached schemes and skip keygen entirely.
# ---------------------------------------------------------------------------

def generate_keyholder_schemes(*, l_bits: int | None = None,
                               key_length_paillier: int = DEPLOY_KEY_LENGTH_PAILLIER,
                               v_bits_dgk: int = DEPLOY_V_BITS_DGK,
                               n_bits_dgk: int = DEPLOY_N_BITS_DGK) -> tuple[Paillier, DGK]:
    """Enclave (KeyHolder) boot-time keygen. Generate the Paillier + DGK schemes
    (with secret keys) ONCE; reuse the returned pair across every comparison.

    ``l_bits`` sizes the DGK plaintext space ``u`` exactly as the TNO
    ``make_and_send_encryption_schemes`` does (``u = next_prime(2^(l+2))``); it
    defaults to ``comparison_bit_length()`` so it matches the shares ``d``/``y``.
    """
    if l_bits is None:
        l_bits = comparison_bit_length()
    scheme_paillier = Paillier.from_security_parameter(key_length=key_length_paillier)
    scheme_dgk = DGK.from_security_parameter(
        v_bits=v_bits_dgk, n_bits=n_bits_dgk,
        u=next_prime((1 << (l_bits + 2))), full_decryption=False,
    )
    return scheme_paillier, scheme_dgk


def derive_initiator_schemes(scheme_paillier: Paillier,
                             scheme_dgk: DGK) -> tuple[Paillier, DGK]:
    """Strip the secret keys to the public-only schemes the server (Initiator)
    holds. Transferred to the server ONCE at startup; mirrors the public halves
    that ``make_and_send_encryption_schemes`` would send each cycle."""
    return (
        Paillier(public_key=scheme_paillier.public_key, secret_key=None),
        DGK(public_key=scheme_dgk.public_key, secret_key=None),
    )


async def keyholder_compare(comm: Communicator, *, l_bits: int, d_share: int,
                            scheme_paillier: Paillier, scheme_dgk: DGK,
                            other_party: str = "server", session_id: int = 1) -> int:
    """Enclave (KeyHolder) half with PRE-GENERATED schemes (no keygen). Returns the
    cleartext verdict bit ``[d_share <= y_server]``."""
    kh = KeyHolder(l_bits, communicator=comm, other_party=other_party,
                   session_id=session_id,
                   scheme_paillier=scheme_paillier, scheme_dgk=scheme_dgk)
    enc_d = kh.scheme_paillier.encrypt(d_share)
    await comm.send(other_party, enc_d, f"{_MSG_ENC_D}.{session_id}")
    await kh.perform_secure_comparison()
    enc_bit = await comm.recv(other_party, f"{_MSG_ENC_BIT}.{session_id}")
    return int(kh.scheme_paillier.decrypt(enc_bit))


async def initiator_compare(comm: Communicator, *, l_bits: int, y_value: int,
                            scheme_paillier: Paillier, scheme_dgk: DGK,
                            other_party: str = "enclave", session_id: int = 1) -> None:
    """Server (Initiator) half with PRE-RECEIVED public schemes (no handshake).
    Holds only the public schemes; computes the encrypted verdict and forwards it
    to the enclave to decrypt."""
    init = Initiator(l_bits, communicator=comm, other_party=other_party,
                     session_id=session_id,
                     scheme_paillier=scheme_paillier, scheme_dgk=scheme_dgk)
    enc_d = await comm.recv(other_party, f"{_MSG_ENC_D}.{session_id}")
    enc_y = init.scheme_paillier.encrypt(y_value)
    enc_bit = await init.perform_secure_comparison(enc_d, enc_y)
    await comm.send(other_party, enc_bit, f"{_MSG_ENC_BIT}.{session_id}")
