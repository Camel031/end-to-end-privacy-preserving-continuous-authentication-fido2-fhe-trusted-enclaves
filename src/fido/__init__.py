"""FIDO2 two-step signature: ECDSA P-256 credential bound to the SGX enclave.

Spec mapping:
  Step 3: Client TEE signs (b ‖ Challenge_n ‖ Timestamp) with PrivK_FIDO
  Then:   Server trusts the signature as proof that b came from a
            legitimate TEE; b itself is not independently verified.
  FR-6    : Step 1 (device proof) + Step 3 (result proof) use ECDSA.

Deployment-specific deviation:

  The spec assumes a mobile platform authenticator (TEE + FIDO module
  both in Secure World) or Windows Hello / Touch ID. In our cloud SGX
  deployment we treat the enclave itself as the FIDO2 authenticator
  for prototype purposes -- the keypair lives in the worker enclave
  alongside the CKKS SK, and signatures are produced inside the
  enclave on the same call that decrypts ct_dist.

  Future mobile work would migrate PrivK_FIDO to the platform
  authenticator and have the enclave bridge through WebAuthn assertion
  rather than signing directly. ECDSA P-256 (secp256r1, COSE alg = -7)
  is FIDO2-mandated so the wire signature format matches what a real
  authenticator would produce.
"""
