import os

import pytest

pytest.importorskip("c2pa")
from provenance import check_provenance  # noqa: E402

FX = os.path.join(os.path.dirname(__file__), "fixtures")


def test_unsigned_has_no_manifest():
    r = check_provenance(os.path.join(FX, "unsigned.jpg"))
    assert r["has_manifest"] is False
    assert r["signature_valid"] is False
    assert r["signer"] is None


def test_signed_validates_and_declares_ai():
    r = check_provenance(os.path.join(FX, "signed.jpg"))
    assert r["has_manifest"] is True
    assert r["signature_valid"] is True
    assert r["claims_ai_generated"] is True
    assert r["signer"]["common_name"] == "C2PA Signer"
    # The test certificate is on no trust list. A valid signature from an
    # unknown signer is not trusted provenance, and it is never "real".
    assert r["signer_trusted"] is False
    assert "signingCredential.untrusted" in r["validation_errors"]
    assert "real" not in {str(v).lower() for v in r.values()}


def test_tampered_fails_the_data_hash():
    r = check_provenance(os.path.join(FX, "tampered.jpg"))
    assert r["has_manifest"] is True
    assert r["signature_valid"] is False
    assert any("dataHash.mismatch" in e for e in r["validation_errors"])


def test_old_parser_is_gone():
    # It used to raise ValueError on import (a 31-hex-digit UUID constant).
    with pytest.raises(ModuleNotFoundError):
        __import__("c2pa_seal_parser")
