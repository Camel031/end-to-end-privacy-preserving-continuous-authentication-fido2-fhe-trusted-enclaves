from dataclasses import dataclass
from typing import Any

import numpy as np
import openfhe


@dataclass
class CKKSContext:
    """Wrapper around OpenFHE CKKS crypto context with key management."""

    crypto_context: Any  # openfhe.CryptoContext
    public_key: Any      # openfhe.PublicKey
    secret_key: Any      # openfhe.PrivateKey
    _scale: float = 0.0

    def encrypt(self, values: np.ndarray) -> Any:
        """Encrypt a 1D float array into a CKKS ciphertext."""
        plaintext = self.crypto_context.MakeCKKSPackedPlaintext(values.tolist())
        return self.crypto_context.Encrypt(self.public_key, plaintext)

    def decrypt(self, ciphertext: Any) -> np.ndarray:
        """Decrypt a CKKS ciphertext back to float array."""
        plaintext = self.crypto_context.Decrypt(self.secret_key, ciphertext)
        plaintext.SetLength(self.crypto_context.GetRingDimension() // 2)
        return np.array(plaintext.GetRealPackedValue())


def create_ckks_context(
    poly_degree: int = 16384,
    scale_bits: int = 40,
    security_level: int = 128,
    first_mod_size: int = 60,
    mult_depth: int = 2,
    embedding_dim: int = 128,
) -> CKKSContext:
    """Create a CKKS crypto context with key generation.

    ``embedding_dim`` determines how many rotation keys are generated.
    The distance² rotation-sum folds with shifts ``embedding_dim//2``,
    ``//4`` ... ``1``, so a key must exist for every power of two up to
    ``embedding_dim//2``. The default (128) reproduces the legacy
    ``[1, 2, ... 128]`` key set exactly.
    """
    sec_level_map = {
        128: openfhe.SecurityLevel.HEStd_128_classic,
        192: openfhe.SecurityLevel.HEStd_192_classic,
        256: openfhe.SecurityLevel.HEStd_256_classic,
    }

    parameters = openfhe.CCParamsCKKSRNS()
    parameters.SetSecurityLevel(sec_level_map[security_level])
    parameters.SetRingDim(poly_degree)
    parameters.SetScalingModSize(scale_bits)
    parameters.SetFirstModSize(first_mod_size)
    parameters.SetMultiplicativeDepth(mult_depth)

    cc = openfhe.GenCryptoContext(parameters)
    cc.Enable(openfhe.PKESchemeFeature.PKE)
    cc.Enable(openfhe.PKESchemeFeature.KEYSWITCH)
    cc.Enable(openfhe.PKESchemeFeature.LEVELEDSHE)

    key_pair = cc.KeyGen()
    cc.EvalMultKeyGen(key_pair.secretKey)

    # Powers of two from 1 up to max(128, embedding_dim // 2). The 128
    # floor keeps backward compatibility with contexts/keys serialized
    # before the dimension was configurable.
    max_shift = max(128, embedding_dim // 2)
    rotation_indices: list[int] = []
    shift = 1
    while shift <= max_shift:
        rotation_indices.append(shift)
        shift *= 2
    cc.EvalRotateKeyGen(key_pair.secretKey, rotation_indices)

    return CKKSContext(
        crypto_context=cc,
        public_key=key_pair.publicKey,
        secret_key=key_pair.secretKey,
        _scale=2**scale_bits,
    )
