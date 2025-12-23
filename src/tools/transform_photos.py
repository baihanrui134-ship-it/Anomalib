import os
from PIL import Image
import pillow_heif

pillow_heif.register_heif_opener()

src_dir = "datasets/b_dataset/train"
dst_dir = "datasets/b_dataset/good"

os.makedirs(dst_dir, exist_ok=True)

for fname in os.listdir(src_dir):
    if fname.lower().endswith(".heic"):
        src_path = os.path.join(src_dir, fname)
        dst_path = os.path.join(dst_dir, fname.replace(".HEIC", ".jpg"))

        img = Image.open(src_path)
        img = img.convert("RGB")
        img.save(dst_path, quality=95)

print("转换完成")
