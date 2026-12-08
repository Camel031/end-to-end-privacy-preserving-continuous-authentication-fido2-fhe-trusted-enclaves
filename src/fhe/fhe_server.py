from typing import Any

import numpy as np

from src.fhe.ckks_context import CKKSContext, create_ckks_context
from src.fhe.ckks_ops import encrypted_distance_squared


class FHEServer:
    """Server-side FHE pipeline: stores encrypted templates, computes distances.

    The server NEVER sees plaintext biometric data.
    """

    def __init__(
        self,
        poly_degree: int = 16384,
        scale_bits: int = 40,
        security_level: int = 128,
        embedding_dim: int = 128,
    ) -> None:
        self.ctx = create_ckks_context(
            poly_degree=poly_degree,
            scale_bits=scale_bits,
            security_level=security_level,
            embedding_dim=embedding_dim,
        )
        self.embedding_dim = embedding_dim
        self.templates: dict[str, Any] = {}

    def enroll_user(self, user_id: str, template_vector: np.ndarray) -> None:
        """Encrypt and store a user's biometric template."""
        ct_template = self.ctx.encrypt(template_vector)
        self.templates[user_id] = ct_template

    def compute_distance(self, user_id: str, ct_live: Any) -> Any:
        """Compute encrypted Dist^2 between stored template and live ciphertext.

        Raises:
            KeyError: if user_id is not enrolled
        """
        if user_id not in self.templates:
            raise KeyError(f"User '{user_id}' is not enrolled")

        return encrypted_distance_squared(
            self.ctx.crypto_context,
            ct_live,
            self.templates[user_id],
            vector_dim=self.embedding_dim,
        )
