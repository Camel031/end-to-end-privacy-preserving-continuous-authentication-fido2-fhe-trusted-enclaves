"""Enclave side: quote report_data binding (the pure part).

The /dev/attestation quote read is SGX-only and verified on the VM; the
report_data construction is pure and tested here.
"""
from __future__ import annotations

import hashlib


def test_report_data_defaults_to_fido_pubkey():
    from src.enclave.worker import _build_quote_report_data

    rd = _build_quote_report_data(b"", b"fido-der-bytes")
    assert rd == hashlib.sha256(b"fido-der-bytes").digest() + b"\x00" * 32
    assert len(rd) == 64


def test_report_data_binds_supplied_value():
    from src.enclave.worker import _build_quote_report_data

    rd = _build_quote_report_data(b"ckks-public-key", b"fido-der-bytes")
    assert rd[:32] == hashlib.sha256(b"ckks-public-key").digest()
    assert rd[32:] == b"\x00" * 32
    # The FIDO key must NOT be what got bound when a value is supplied.
    assert rd[:32] != hashlib.sha256(b"fido-der-bytes").digest()
