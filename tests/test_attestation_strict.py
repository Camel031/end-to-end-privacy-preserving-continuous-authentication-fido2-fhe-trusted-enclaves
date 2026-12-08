"""S7: strict-attestation fail-closed guard on the blind computation server.

Without a configured MRENCLAVE pin, the server-side quote check is only a
byte-offset report_data binding -- a quote forged to match the shape and the
report_data passes, because the Intel DCAP signature chain is verified by the
client / Azure Attestation Service, not by the blind server. Accepting an
init or registration bundle in that state is therefore not a real attestation.

Strict mode (``BBMAS_ATTESTATION_STRICT``) must fail closed: refuse to proceed
unless a pin is configured AND a quote is present. Dev mode (default) stays
permissive for backward compatibility.
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException


def test_dev_mode_is_permissive(monkeypatch):
    from src.fhe_remote import app as srv
    monkeypatch.setattr(srv, "_ATTESTATION_STRICT", False, raising=False)
    monkeypatch.setattr(srv, "_PINNED_MRENCLAVE_HEX", "", raising=False)
    # Neither a missing pin nor a missing quote raises when strict is off.
    srv._enforce_strict_attestation(has_quote=False)
    srv._enforce_strict_attestation(has_quote=True)


def test_strict_without_pin_fails_closed(monkeypatch):
    from src.fhe_remote import app as srv
    monkeypatch.setattr(srv, "_ATTESTATION_STRICT", True, raising=False)
    monkeypatch.setattr(srv, "_PINNED_MRENCLAVE_HEX", "", raising=False)
    with pytest.raises(HTTPException) as ei:
        srv._enforce_strict_attestation(has_quote=True)
    assert ei.value.status_code == 500


def test_strict_with_pin_but_no_quote_rejected(monkeypatch):
    from src.fhe_remote import app as srv
    monkeypatch.setattr(srv, "_ATTESTATION_STRICT", True, raising=False)
    monkeypatch.setattr(srv, "_PINNED_MRENCLAVE_HEX", "deadbeef", raising=False)
    with pytest.raises(HTTPException) as ei:
        srv._enforce_strict_attestation(has_quote=False)
    assert ei.value.status_code == 403


def test_strict_with_pin_and_quote_passes(monkeypatch):
    from src.fhe_remote import app as srv
    monkeypatch.setattr(srv, "_ATTESTATION_STRICT", True, raising=False)
    monkeypatch.setattr(srv, "_PINNED_MRENCLAVE_HEX", "deadbeef", raising=False)
    srv._enforce_strict_attestation(has_quote=True)  # must not raise
