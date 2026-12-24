"""
C2PA provenance check, using the official C2PA library (c2pa-python).

This replaces the hand-written JUMBF parser that used to live in
c2pa_seal_parser.py. Reading and validating a manifest is done by the
reference implementation (c2pa-rs), so this module only maps its
validation report into a few fields.

A valid signature says who signed the file and that it has not changed
since. It does NOT say the content is real: a generator can sign its own
AI images, and they will validate. So this module never returns
"real" / "fake".
"""

from __future__ import annotations

import json
import mimetypes
from typing import Any, Dict, List

import c2pa

# IPTC digital source types that declare generative-AI content.
# https://cv.iptc.org/newscodes/digitalsourcetype/
AI_SOURCE_TYPES = (
    "trainedAlgorithmicMedia",
    "compositeWithTrainedAlgorithmicMedia",
    "algorithmicMedia",
    "compositeSynthetic",
)

# Failure codes that mean the signer could not be checked against a trust
# list. The signature itself can still be valid.
TRUST_CODES = ("signingCredential.untrusted",)


def _mime(path: str) -> str:
    mime, _ = mimetypes.guess_type(path)
    return mime or "application/octet-stream"


def _actions(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for a in manifest.get("assertions", []):
        if a.get("label", "").startswith("c2pa.actions"):
            out.extend(a.get("data", {}).get("actions", []))
    return out


def check_provenance(path: str) -> Dict[str, Any]:
    """
    Returns
      has_manifest         a C2PA manifest is embedded in the file
      signature_valid      the claim signature verifies and every hash the
                           claim covers (assertions and the asset data) matches
      signer_trusted       the signing certificate chains to a trusted root
                           (no trust list is configured, so a test or
                           self-issued certificate is reported as untrusted)
      signer               issuer and common name of the signing certificate
      claims_ai_generated  an action declares a generative-AI source type
      validation_errors    C2PA failure codes, e.g. "assertion.dataHash.mismatch"
    """
    result: Dict[str, Any] = {
        "has_manifest": False,
        "signature_valid": False,
        "signer_trusted": False,
        "signer": None,
        "claims_ai_generated": False,
        "validation_errors": [],
    }
    try:
        with open(path, "rb") as fh:
            report = json.loads(c2pa.Reader(_mime(path), fh).json())
    except c2pa.C2paError.ManifestNotFound:
        return result
    except c2pa.C2paError as e:
        # A manifest store is present but cannot be parsed.
        result["has_manifest"] = True
        result["validation_errors"] = [f"{type(e).__name__}: {e}"]
        return result

    active = report.get("manifests", {}).get(report.get("active_manifest"), {})
    result["has_manifest"] = bool(active)

    status = report.get("validation_results", {}).get("activeManifest", {})
    failures = [f["code"] for f in status.get("failure", [])]
    successes = {s["code"] for s in status.get("success", [])}
    # Older reports carry a flat list instead of validation_results.
    failures += [s["code"] for s in report.get("validation_status", [])
                 if s.get("code") not in failures]

    result["validation_errors"] = failures
    integrity_failures = [c for c in failures if c not in TRUST_CODES]
    result["signature_valid"] = ("claimSignature.validated" in successes
                                 and not integrity_failures)
    result["signer_trusted"] = result["signature_valid"] and not any(
        c in TRUST_CODES for c in failures)

    sig = active.get("signature_info", {})
    if sig:
        result["signer"] = {"issuer": sig.get("issuer"),
                            "common_name": sig.get("common_name")}

    result["claims_ai_generated"] = any(
        str(a.get("digitalSourceType", "")).rsplit("/", 1)[-1] in AI_SOURCE_TYPES
        for a in _actions(active))
    return result


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        print(p, json.dumps(check_provenance(p), indent=2))
