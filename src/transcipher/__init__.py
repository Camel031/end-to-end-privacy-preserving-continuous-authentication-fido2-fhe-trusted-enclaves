"""FR-3 Trivium-BTF transcipher: lightweight encrypted transport.

The spec wants client → server bandwidth to drop from ~1 MB / cycle
(direct CKKS upload) to < 1 KB / cycle. We achieve this by having the
client Trivium-encrypt a 12-bit-quantised embedding (~192 bytes
payload) and the enclave decrypt Trivium classically inside SGX
before re-encrypting to CKKS for the existing FHE distance pipeline.

The enclave already holds the CKKS secret key and the FIDO private
key sealed under MRSIGNER -- adding a per-enrollment Trivium key to
that sealed bundle does not enlarge the trust surface. This deviates
from the cited paper's "non-colluding TP" assumption: we collapse TP
into the SGX enclave, exactly as our existing architecture does for
the CKKS secret key. The DCAP attestation chain (commit a147343d)
covers both keys identically.

Why this is the right pragmatic shape for our system:

  - The original FR-3 brief envisioned 2-tier (client + server) where
    the server homomorphically Trivium-decrypts. Public benchmarks
    put that at 30-50 s / cycle on commodity CPU -- a 250x overshoot
    of the NFR-2 200 ms budget. The bandwidth gain comes for free,
    but the latency is fatal.
  - Our actual deployment is 3-tier (browser + VM 1 with enclave +
    VM 2 with the FHE compute). The CKKS-1MB-per-cycle uplink is on
    the VM 1 -> VM 2 leg, which is internal VNet. The bandwidth
    pain that NFR-3 wants to solve is the *client* uplink, where
    raw biometric features (NFR-3 sees them as small KB) leak.
  - Trivium-on-client + classical-decrypt-in-enclave gives the same
    bandwidth and IND-CPA properties at the client uplink at
    microsecond per-cycle overhead inside the enclave.

Modules:
  trivium  -- 80-bit-key 80-bit-IV stream cipher, eSTREAM ref impl
              ported to pure Python and pure JS (for the browser).
  quantise -- linear quantisation of 128-dim float embeddings to
              12-bit unsigned packed into 192-byte fixed-width arrays.
"""

from src.transcipher.quantise import (
    DequantisationStats,
    dequantise_uint12,
    quantise_uint12,
)
from src.transcipher.trivium import (
    TRIVIUM_IV_BYTES,
    TRIVIUM_KEY_BYTES,
    Trivium,
    trivium_encrypt,
)

__all__ = [
    "DequantisationStats",
    "TRIVIUM_IV_BYTES",
    "TRIVIUM_KEY_BYTES",
    "Trivium",
    "dequantise_uint12",
    "quantise_uint12",
    "trivium_encrypt",
]
