"""ECDSA P-256 credential for FIDO2 two-step signature.

The credential is generated (and persisted) inside the SGX enclave
worker. The public key is published to the RP server during enrollment;
the private key never leaves the enclave.

Wire format for the signature payload (protocol step 3):

    msg = verdict_byte || nonce_32_bytes || sha256(ct_dist_bytes)
           || sha256(user_id)

  verdict_byte: 0x01 if FHE distance² < threshold² else 0x00
  nonce_32_bytes: per-cycle challenge issued by the RP / VM 1 server
  sha256(ct_dist_bytes): binds the signature to this specific
                        ciphertext result, preventing
                        replay-with-substitution attacks
  sha256(user_id): binds the assertion to a specific user so the enclave's
                  shared (per-VM) signing key cannot have one user's
                  pass-assertion replayed into another user's session (S5)
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec


CURVE = ec.SECP256R1()
HASH = hashes.SHA256()


def _build_msg(
    verdict: bool, nonce: bytes, ct_dist_bytes: bytes, *, user_id: str = "",
) -> bytes:
    """Canonical wire format for the assertion message.

    nonce must be exactly 32 bytes; ct_dist_bytes can be any length
    (sha256 normalises it). user_id is bound as sha256(utf-8) so the
    enclave's shared signing key cannot have one user's assertion replayed
    into another user's session (S5). All fields are fixed length, so the
    concatenation is unambiguous.
    """
    if len(nonce) != 32:
        raise ValueError(f"nonce must be 32 bytes, got {len(nonce)}")
    verdict_byte = b"\x01" if verdict else b"\x00"
    ct_hash = hashlib.sha256(ct_dist_bytes).digest()
    uid_hash = hashlib.sha256(user_id.encode("utf-8")).digest()
    return verdict_byte + nonce + ct_hash + uid_hash


class FidoCredential:
    """Self-contained ECDSA P-256 keypair + sign/verify operations."""

    def __init__(self, private_key: ec.EllipticCurvePrivateKey) -> None:
        self._sk = private_key
        self._pk = private_key.public_key()

    # ----- factory methods -----

    @classmethod
    def generate(cls) -> "FidoCredential":
        sk = ec.generate_private_key(CURVE)
        return cls(sk)

    @classmethod
    def from_pem(cls, pem_bytes: bytes) -> "FidoCredential":
        sk = serialization.load_pem_private_key(pem_bytes, password=None)
        if not isinstance(sk, ec.EllipticCurvePrivateKey):
            raise ValueError("loaded key is not an EC private key")
        if not isinstance(sk.curve, type(CURVE)):
            raise ValueError(
                f"expected curve {CURVE.name}, got {sk.curve.name}"
            )
        return cls(sk)

    # ----- serialization -----

    def private_pem(self) -> bytes:
        return self._sk.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )

    def public_pem(self) -> bytes:
        return self._pk.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )

    def public_der(self) -> bytes:
        """X.509 SubjectPublicKeyInfo DER — what RP server stores."""
        return self._pk.public_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )

    # ----- signing -----

    def sign_assertion(
        self, verdict: bool, nonce: bytes, ct_dist_bytes: bytes, *,
        user_id: str = "",
    ) -> bytes:
        """Produce an ECDSA-P256/SHA-256 signature of the assertion msg.

        Returns DER-encoded signature (variable length, typically 70-72
        bytes). RP server verifies via verify_assertion below. Pass user_id
        to bind the assertion to a user (S5); the verifier must pass the same
        value. (Keyword-only with a default so existing call sites keep
        working until the user_id is threaded through the enclave header.)
        """
        msg = _build_msg(verdict, nonce, ct_dist_bytes, user_id=user_id)
        return self._sk.sign(msg, ec.ECDSA(HASH))


def verify_assertion(
    pubkey_der: bytes,
    verdict: bool,
    nonce: bytes,
    ct_dist_bytes: bytes,
    signature_der: bytes,
    *,
    user_id: str = "",
) -> bool:
    """Verify the signature on the same assertion msg construction.

    Used by VM 2 (RP server). Returns True on valid signature, False on
    invalid signature or any input parsing error -- never raises so the
    caller can return a binary verify result without a try/except. The
    user_id must match the one bound at signing time (S5), so a signature
    issued for another user does not verify here.
    """
    try:
        pk = serialization.load_der_public_key(pubkey_der)
        if not isinstance(pk, ec.EllipticCurvePublicKey):
            return False
        msg = _build_msg(verdict, nonce, ct_dist_bytes, user_id=user_id)
        pk.verify(signature_der, msg, ec.ECDSA(HASH))
        return True
    except Exception:  # noqa: BLE001 - any exception = invalid sig
        return False


# ----- persistence helpers (used by key_store.py) -----

PRIV_FILENAME = "fido_priv.pem"
PUB_FILENAME = "fido_pub.pem"


def load_or_create(keys_dir: Path) -> tuple[FidoCredential, bool]:
    """Load FIDO credential from keys_dir, generating one if absent.

    Returns (cred, loaded_from_disk). The pubkey file is always written
    alongside on first generation so other processes can read it
    without spinning up an enclave.
    """
    priv_path = keys_dir / PRIV_FILENAME
    if priv_path.exists():
        cred = FidoCredential.from_pem(priv_path.read_bytes())
        return cred, True

    cred = FidoCredential.generate()
    keys_dir.mkdir(parents=True, exist_ok=True)
    priv_path.write_bytes(cred.private_pem())
    try:
        priv_path.chmod(0o600)
    except OSError:
        pass
    (keys_dir / PUB_FILENAME).write_bytes(cred.public_pem())
    return cred, False
