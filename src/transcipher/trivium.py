"""Trivium stream cipher (eSTREAM portfolio, ISO/IEC 29192-3).

Reference: De Canniere & Preneel 2008. 80-bit key, 80-bit IV, 288-bit
internal state across three feedback registers of lengths 84, 93, 111.

Output bit per round:
    t1 = z[i-66] XOR z[i-93]
    t2 = u[i-69] XOR u[i-84]
    t3 = v[i-66] XOR v[i-111]
    out = t1 XOR t2 XOR t3
    z[i+1] = t1 XOR (z[i-91] AND z[i-92]) XOR u[i-78]
    u[i+1] = t2 XOR (u[i-82] AND u[i-83]) XOR v[i-87]
    v[i+1] = t3 XOR (v[i-109] AND v[i-110]) XOR z[i-69]

Initialisation: load key into registers 0..79, IV into bits 93..172,
set bits 285..287 to 1, run 4 * 288 = 1152 warm-up rounds discarding
output.

This Python implementation is the reference: deterministic, slow
(~50 KB/s), used only for unit tests + enclave-side decryption of a
single 192-byte payload per cycle (which is microseconds even slow).
"""
from __future__ import annotations


TRIVIUM_KEY_BYTES = 10  # 80 bits
TRIVIUM_IV_BYTES = 10   # 80 bits
_STATE_BITS = 288


def _bytes_to_bits_lsb(data: bytes) -> list[int]:
    """LSB-first bit unpack: byte 0x01 -> [1, 0, 0, 0, 0, 0, 0, 0]."""
    out: list[int] = []
    for b in data:
        for i in range(8):
            out.append((b >> i) & 1)
    return out


def _bits_to_bytes_lsb(bits: list[int]) -> bytes:
    """Inverse of _bytes_to_bits_lsb. len(bits) must be multiple of 8."""
    if len(bits) % 8 != 0:
        raise ValueError(f"bit count {len(bits)} not a multiple of 8")
    out = bytearray(len(bits) // 8)
    for i, b in enumerate(bits):
        out[i // 8] |= (b & 1) << (i % 8)
    return bytes(out)


class Trivium:
    """Streaming Trivium keystream generator.

    Usage:
        c = Trivium(key, iv)
        keystream_bytes = c.keystream(n_bytes)
        # XOR keystream with plaintext / ciphertext

    State is preserved across keystream() calls, so a single Trivium
    instance can generate keystream incrementally (useful for ECB-like
    chunked encryption of long messages, though our payloads are <=
    192 bytes and one call is enough).
    """

    __slots__ = ("_s",)

    def __init__(self, key: bytes, iv: bytes) -> None:
        if len(key) != TRIVIUM_KEY_BYTES:
            raise ValueError(f"key must be {TRIVIUM_KEY_BYTES} bytes")
        if len(iv) != TRIVIUM_IV_BYTES:
            raise ValueError(f"iv must be {TRIVIUM_IV_BYTES} bytes")

        s = [0] * _STATE_BITS
        kb = _bytes_to_bits_lsb(key)   # 80 bits
        ib = _bytes_to_bits_lsb(iv)    # 80 bits

        # Key loaded into s[0..79], IV into s[93..172], top three bits
        # of register C set to 1. eSTREAM reference: s[285] = s[286]
        # = s[287] = 1.
        for i in range(80):
            s[i] = kb[i]
        for i in range(80):
            s[93 + i] = ib[i]
        s[285] = 1
        s[286] = 1
        s[287] = 1

        self._s = s
        # 1152 warm-up rounds discarding output.
        for _ in range(4 * 288):
            self._round()

    def _round(self) -> int:
        s = self._s
        # Register positions are 0-indexed: register A is s[0..92],
        # B is s[93..176], C is s[177..287]. Indices below match the
        # eSTREAM reference paper (Algorithm 1).
        t1 = s[65] ^ s[92]
        t2 = s[161] ^ s[176]
        t3 = s[242] ^ s[287]
        z = t1 ^ t2 ^ t3
        t1 ^= (s[90] & s[91]) ^ s[170]
        t2 ^= (s[174] & s[175]) ^ s[263]
        t3 ^= (s[285] & s[286]) ^ s[68]
        # Shift registers right by 1 (i.e. s[1..] becomes s[0..]).
        # In our 0-indexed slice convention this means:
        #   new s[0]   = t3 (feeds into register A)
        #   new s[93]  = t1 (feeds into register B)
        #   new s[177] = t2 (feeds into register C)
        s[1:93]    = s[0:92]
        s[94:177]  = s[93:176]
        s[178:288] = s[177:287]
        s[0]   = t3
        s[93]  = t1
        s[177] = t2
        return z

    def keystream(self, n_bytes: int) -> bytes:
        """Generate n_bytes of fresh keystream from the current state."""
        bits = [self._round() for _ in range(n_bytes * 8)]
        return _bits_to_bytes_lsb(bits)


def trivium_encrypt(key: bytes, iv: bytes, data: bytes) -> bytes:
    """One-shot Trivium encrypt/decrypt (XOR with fresh keystream).

    The cipher is symmetric: encrypt and decrypt are the same call.
    Use a fresh IV for each message; the (key, iv) tuple must NEVER
    be reused with a different message or a two-time-pad attack
    recovers the plaintext.
    """
    cipher = Trivium(key, iv)
    ks = cipher.keystream(len(data))
    return bytes(d ^ k for d, k in zip(data, ks))
