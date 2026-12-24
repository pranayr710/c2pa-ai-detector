"""
Regenerates the C2PA test fixtures in this folder:

  unsigned.jpg   a plain JPEG, no manifest
  signed.jpg     the same JPEG signed with a C2PA manifest whose action
                 declares trainedAlgorithmicMedia (an AI-generated image)
  tampered.jpg   signed.jpg with one byte of image data changed after signing

Signing uses the public ES256 *test* certificate from the c2pa-python
repository, which is not on any trust list. The key is downloaded, used,
and not stored here.

  python tests/fixtures/make_fixtures.py
"""

import io
import json
import os
import urllib.request

import c2pa
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CERTS = "https://raw.githubusercontent.com/contentauth/c2pa-python/v0.39.1/tests/fixtures/"


def fetch(name: str) -> bytes:
    with urllib.request.urlopen(CERTS + name) as r:
        return r.read()


def main() -> None:
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:128, 0:128]
    img = np.stack([x * 2, y * 2, (x + y)], -1).astype(np.uint8)
    img = np.clip(img + rng.integers(0, 8, img.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=90)
    unsigned = buf.getvalue()
    open(os.path.join(HERE, "unsigned.jpg"), "wb").write(unsigned)

    info = c2pa.C2paSignerInfo(c2pa.C2paSigningAlg.ES256,
                               fetch("es256_certs.pem"), fetch("es256_private.key"), None)
    signer = c2pa.Signer.from_info(info)
    manifest = {
        "claim_generator_info": [{"name": "c2pa-ai-detector-fixtures", "version": "1"}],
        "title": "signed.jpg",
        "assertions": [{"label": "c2pa.actions", "data": {"actions": [{
            "action": "c2pa.created",
            "digitalSourceType":
                "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
        }]}}],
    }
    out = io.BytesIO()
    c2pa.Builder(json.dumps(manifest)).sign(signer, "image/jpeg", io.BytesIO(unsigned), out)
    signed = out.getvalue()
    open(os.path.join(HERE, "signed.jpg"), "wb").write(signed)

    # Flip one byte inside the entropy-coded image data (after the last SOS).
    t = bytearray(signed)
    sos = t.rfind(b"\xff\xda")
    t[sos + 40] ^= 0x01
    open(os.path.join(HERE, "tampered.jpg"), "wb").write(bytes(t))


if __name__ == "__main__":
    main()
