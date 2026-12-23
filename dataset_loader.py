import io
import os

from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

from split_manifest import DEFAULT_MANIFEST, SPLITS, load_manifest

# Every image (both classes) is decoded, resized, then re-encoded as JPEG at this
# quality before the tensor transform. In this dataset all AI images are PNG/JPEG
# while real images are JPEG/BMP and never PNG, so without this step a model can
# learn the file format instead of the content. Set to None to disable.
JPEG_QUALITY = 90


def reencode_jpeg(image, quality=JPEG_QUALITY):
    buf = io.BytesIO()
    image.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


class ImageDataset(Dataset):
    """
    Image dataset backed by the persisted split in splits/split_manifest.json.

    Label convention: 0 = REAL, 1 = AI.
    split: 'train' | 'val' | 'test'. Train and evaluation scripts read the same
    manifest, so no image can move between splits across processes.
    """

    def __init__(self, root_dir, split="train", manifest_path=DEFAULT_MANIFEST,
                 jpeg_quality=JPEG_QUALITY):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.jpeg_quality = jpeg_quality
        self.resize = transforms.Resize((224, 224))
        # ImageNet normalization (CRITICAL for EfficientNet)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        manifest = load_manifest(manifest_path)
        self.data = [(os.path.join(root_dir, e['path']), e['label'], e['format'])
                     for e in manifest['entries'] if e['split'] == split]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label, _ = self.data[idx]
        image = self.resize(Image.open(img_path).convert("RGB"))
        if self.jpeg_quality is not None:
            image = reencode_jpeg(image, self.jpeg_quality)
        return self.transform(image), label

    def source_formats(self):
        """Original container format per item (for format-stratified evaluation)."""
        return [f for _, _, f in self.data]
