"""
Demo-seal verifier with ML fallback.

The seal is an unsigned SHA-256 hash in metadata, not C2PA (see
provenance.py for real C2PA manifests). An intact seal only means the file
has not changed since it was sealed; it does not show the content is real.

Workflow:
1. Detect lightweight seal (PNG metadata / JPG EXIF)
2. Verify seal integrity using pixel hash
3. If seal intact → SEAL_INTACT
4. If seal tampered → TAMPERED + ML fallback
5. If no seal → ML detection only
"""

from typing import Optional, Dict, Any
from dataclasses import dataclass, field
import os

from PIL import Image
import piexif

from utils import get_pixel_hash, get_c2pa_seal


# ==========================================================
# Result Dataclass
# ==========================================================
@dataclass
class VerificationResult:
    has_seal: bool = False
    is_valid: bool = False
    source_type: str = "UNKNOWN"   # SEAL_INTACT, TAMPERED, LIKELY_REAL, LIKELY_AI
    source_name: Optional[str] = None
    confidence: float = 0.0
    verification_method: str = "unknown"
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self):
        return {
            "has_seal": self.has_seal,
            "is_valid": self.is_valid,
            "source_type": self.source_type,
            "source_name": self.source_name,
            "confidence": self.confidence,
            "verification_method": self.verification_method,
            "details": self.details,
            "error": self.error
        }


# ==========================================================
# Seal Verifier
# ==========================================================
class SealVerifier:
    """Unified verification with seal priority and ML fallback"""

    def __init__(self):
        try:
            from ml_detector_wrapper import detect_ai_likelihood
            self.detect_ai = detect_ai_likelihood
            self.has_ml = True
        except Exception:
            self.has_ml = False

    # ------------------------------------------------------
    def verify_image(self, image_path: str) -> VerificationResult:
        result = VerificationResult()

        # -------------------------------
        # File check
        # -------------------------------
        if not os.path.exists(image_path):
            result.error = "Image file not found"
            return result

        # -------------------------------
        # STEP 1: Seal detection
        # -------------------------------
        seal_hash = get_c2pa_seal(image_path)

        if seal_hash:
            result.has_seal = True

            try:
                current_hash = get_pixel_hash(image_path)
            except Exception as e:
                result.error = str(e)
                return result

            # -------------------------------
            # SEAL VALID
            # -------------------------------
            if seal_hash == current_hash:
                result.is_valid = True
                result.source_type = "SEAL_INTACT"
                result.source_name = "Demo seal (not C2PA)"
                result.confidence = 1.0
                result.verification_method = "DEMO_SEAL"
                return result

            # -------------------------------
            # SEAL TAMPERED → ML FALLBACK
            # -------------------------------
            result.is_valid = False
            result.source_type = "TAMPERED"
            result.verification_method = "DEMO_SEAL"
            result.details["reason"] = "Seal mismatch"

            if self.has_ml:
                try:
                    is_ai, confidence = self.detect_ai(image_path)
                    result.details["ml_verdict"] = "LIKELY_AI" if is_ai else "LIKELY_REAL"
                    result.details["ml_confidence"] = confidence
                except Exception as e:
                    result.details["ml_error"] = str(e)

            return result

        # -------------------------------
        # STEP 2: No seal → ML only
        # -------------------------------
        if self.has_ml:
            try:
                is_ai, confidence = self.detect_ai(image_path)
                result.source_type = "LIKELY_AI" if is_ai else "LIKELY_REAL"
                result.confidence = confidence
                result.verification_method = "ML_DETECTION"
                return result
            except Exception as e:
                result.error = str(e)
                return result

        result.error = "No verification method available"
        return result
