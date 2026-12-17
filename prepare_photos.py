"""Prepare phone photos for the repository.

Usage:
    python prepare_photos.py RAW_DIR OUT_DIR

RAW_DIR has one subfolder per class (apple, banana, lemon, orange, tomato).
For every photo: fix rotation, resize so the long side is 1024 px,
save as JPEG without EXIF (removes GPS and phone info), rename to class_001.jpg.
Exact duplicates (same pixels) are skipped. Originals stay untouched in RAW_DIR.
"""
import hashlib
import os
import sys

from PIL import Image, ImageOps

try:
    import pillow_heif  # iPhone HEIC support

    pillow_heif.register_heif_opener()
except ImportError:
    pass

CLASSES = ["apple", "banana", "lemon", "orange", "tomato"]
EXTENSIONS = (".jpg", ".jpeg", ".png", ".heic")
MAX_SIDE = 1024


def main(raw_dir, out_dir):
    seen = set()
    for c in CLASSES:
        src = os.path.join(raw_dir, c)
        dst = os.path.join(out_dir, c)
        os.makedirs(dst, exist_ok=True)
        files = sorted(f for f in os.listdir(src) if f.lower().endswith(EXTENSIONS))
        count = 0
        for f in files:
            img = ImageOps.exif_transpose(Image.open(os.path.join(src, f))).convert("RGB")
            digest = hashlib.md5(img.tobytes()).hexdigest()
            if digest in seen:
                print("duplicate skipped:", c, f)
                continue
            seen.add(digest)
            img.thumbnail((MAX_SIDE, MAX_SIDE))
            count += 1
            img.save(os.path.join(dst, f"{c}_{count:03d}.jpg"), "JPEG", quality=90)
        print(f"{c}: {count} photos")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
