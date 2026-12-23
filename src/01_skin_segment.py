"""Bước 1 (Vòng 1): tách mặt bằng ngưỡng màu da.

Chạy:  conda activate cv-btl
       python src/01_skin_segment.py data/me/6.jpg 5     # số cuối = kích thước kernel opening
Kết quả lưu ở outputs/01_skin/
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "01_skin"
OUT.mkdir(parents=True, exist_ok=True)


def skin_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Trả về mask nhị phân (uint8, 0 hoặc 255), cùng kích thước ảnh. 255 = da."""
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    return cv2.inRange(ycrcb, lower, upper)


def open_mask(mask: np.ndarray, k: int) -> np.ndarray:
    """Opening = erosion rồi dilation (Chap06_07). Xóa vùng trắng nhỏ hơn kernel k x k."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "me" / "6.jpg"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5  # kích thước kernel opening
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"Không đọc được ảnh: {path}")

    mask_raw = skin_mask(img)
    mask = open_mask(mask_raw, k)
    skin_only = cv2.bitwise_and(img, img, mask=mask)

    stem = path.stem
    cv2.imwrite(str(OUT / f"{stem}_mask_raw.png"), mask_raw)
    cv2.imwrite(str(OUT / f"{stem}_mask_open_k{k}.png"), mask)
    cv2.imwrite(str(OUT / f"{stem}_skin_only_k{k}.png"), skin_only)
    print(f"Đã lưu vào {OUT}")


if __name__ == "__main__":
    main()
