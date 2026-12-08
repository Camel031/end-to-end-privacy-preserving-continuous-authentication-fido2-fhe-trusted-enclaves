"""ECIES-style key wrapping for M3 Phase-C Trivium key provisioning.

At enrollment the enclave generates a per-user Trivium key and must hand it to
the owning client without the untrusted host (VM 1) seeing it. The client sends
an ephemeral ECDH (P-256) public key up; the enclave derives a one-time
wrapping key (ECDH -> HKDF-SHA256) against its own ephemeral key and
AES-256-GCM-wraps the Trivium key. Only the client holding the matching private
key can unwrap; the host relays ciphertext. The enclave's ephemeral public key
is carried in the same response, and the enclave's identity is vouched for by
the existing DCAP attestation channel, so a host-in-the-middle cannot
substitute its own key without failing attestation.
"""

from __future__ import annotations

import os
from typing import Any

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_INFO = b"fhe-fido-bio/m3/trivium-key-wrap/v1"


def _derive_wrap_key(shared: bytes) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(), length=32, salt=None, info=_INFO
    ).derive(shared)


def generate_client_keypair() -> tuple[Any, bytes]:
    """Client side: a fresh P-256 keypair. Returns (private_key_obj,
    public_key_der). The client keeps the private key and sends the DER public
    key up with its enrollment."""
    priv = ec.generate_private_key(ec.SECP256R1())
    pub_der = priv.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv, pub_der


def wrap_key_for_client(client_pubkey_der: bytes, key: bytes) -> dict[str, bytes]:
    """Enclave side: wrap ``key`` so only the holder of the private key
    matching ``client_pubkey_der`` can recover it. Returns the enclave's
    ephemeral public key, the GCM nonce, and the ciphertext."""
    client_pub = serialization.load_der_public_key(client_pubkey_der)
    if not isinstance(client_pub, ec.EllipticCurvePublicKey):
        raise ValueError("client public key is not an EC key")
    eph = ec.generate_private_key(ec.SECP256R1())
    shared = eph.exchange(ec.ECDH(), client_pub)
    wrap_key = _derive_wrap_key(shared)
    nonce = os.urandom(12)
    ct = AESGCM(wrap_key).encrypt(nonce, key, None)
    eph_pub_der = eph.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return {"enclave_eph_pubkey_der": eph_pub_der, "nonce": nonce, "wrapped": ct}


def unwrap_key(
    client_privkey: Any,
    enclave_eph_pubkey_der: bytes,
    nonce: bytes,
    wrapped: bytes,
) -> bytes:
    """Client side: recover the wrapped key using the client private key and
    the enclave's ephemeral public key."""
    eph_pub = serialization.load_der_public_key(enclave_eph_pubkey_der)
    if not isinstance(eph_pub, ec.EllipticCurvePublicKey):
        raise ValueError("enclave ephemeral public key is not an EC key")
    shared = client_privkey.exchange(ec.ECDH(), eph_pub)
    wrap_key = _derive_wrap_key(shared)
    return AESGCM(wrap_key).decrypt(nonce, wrapped, None)
