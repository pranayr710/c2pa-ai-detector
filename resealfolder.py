import os
from utils import embed_seal

import sys
FOLDER = sys.argv[1] if len(sys.argv) > 1 else "dataset_sealed"

for name in sorted(os.listdir(FOLDER)):
    if name.lower().endswith((".jpg", ".jpeg")):
        path = os.path.join(FOLDER, name)
        embed_seal(path, path)   # overwrite with the demo EXIF seal
        print("Resealed:", name)

print("✅ All JPGs resealed with EXIF")
