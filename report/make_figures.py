"""Gom ảnh từ outputs/ thành hình cho báo cáo (report/figures/*.jpg).
Chạy sau khi đã chạy các bước 01 -> 08:  python report/make_figures.py"""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
O, F = ROOT / "outputs", ROOT / "report" / "figures"
F.mkdir(parents=True, exist_ok=True)
MAX_W = 2000


def save(name, img):
    if img.shape[1] > MAX_W:
        img = cv2.resize(img, (MAX_W, round(img.shape[0] * MAX_W / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(F / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def row(paths, h=500):
    ims = []
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        ims.append(cv2.resize(im, (round(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_AREA))
    sep = np.full((h, 8, 3), 255, np.uint8)
    out = [ims[0]]
    for im in ims[1:]:
        out += [sep, im]
    return np.hstack(out)


# Vòng 1: mask bằng màu da / GrabCut (ảnh 6 của tác giả)
save("mask_round1", row([O / "02_grabcut/6_input.png", O / "01_skin/6_mask_raw.png",
                         O / "01_skin/6_mask_open_k15.png", O / "02_grabcut/6_mask.png"]))
save("landmarks", row([O / "04_landmarks/mona_lisa.png", O / "04_landmarks/Duy1.png"], h=700))
for name in ("6_mona_lisa_06_compare", "6_mona_lisa_07_erode_compare", "6_mona_lisa_08_detail_zoom",
             "6_mona_lisa_04_compare", "6_mona_lisa_05_pyramid_levels"):
    save(name, cv2.imread(str(O / "03_paste" / f"{name}.png")))
save("mesh_compare", cv2.imread(str(O / "05_warp/Duy1_mona_lisa_05_compare.png")))
for k in ("1_resize", "2_fixes", "3_cover"):
    save(f"steps_{k}", cv2.imread(str(O / f"07_steps/Duy1_mona_lisa_fit_bo_may_le0_{k}.png")))
save("final_steps", cv2.imread(str(O / "08_final/Duy1_mona_lisa_steps.png")))
save("final_steps_hai", cv2.imread(str(O / "08_final/Hai_mona_lisa_steps.png")))
save("gallery", cv2.imread(str(O / "08_final/gallery.png")))
print("đã lưu", F)
