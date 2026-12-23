"""Pipeline CUỐI: ghép mặt vào tranh với cấu hình đã chọn qua các thí nghiệm 01 -> 07.

Các bước (số trong ngoặc = file thí nghiệm đã chọn ra bước đó):
  1. Landmark đặt tay, 31 điểm, cùng thứ tự trên ảnh mặt và tranh                    (04)
  2. Similarity bình phương tối thiểu: xoay + co giãn ĐỀU + dời, giữ nguyên hình mặt   (06)
     - căn theo mắt/mũi/miệng/hàm, BỎ lông mày khi fit (FIT_DROP)
  3. Vùng cho phép = bao lồi landmark tranh, nới lên trán FOREHEAD, thu vào lề MARGIN   (06)
  4. Dịch vị trí ít nhất sao cho không landmark mày/mắt/mũi/miệng nào bị xén (λ = inf) (06)
  5. Inverse warping + nội suy song tuyến                                              (05, 06)
  6. Mask = bao lồi mặt bạn ∩ vùng cho phép                                           (06)
  7. Tầng 0 Laplacian lấy từ tranh (vết nứt sơn), tầng 0 của mặt tính trên ảnh chưa dán (03)
  8. Poisson normal tự cài (src/poisson.py) -> màu da + ánh sáng lấy từ tranh          (03)

Chạy:  conda activate cv-btl
       python src/08_final.py data/me/Duy1.jpg data/paintings/mona_lisa.jpg
       python src/08_final.py --all          (mọi cặp ảnh mặt x tranh đã có landmark)
       python src/08_final.py data/me/7.jpg data/paintings/vangogh.jpg --margin 0.02
Kết quả: outputs/08_final/
  <mặt>_<tranh>.png        kết quả cuối (cả bức tranh)
  <mặt>_<tranh>_steps.png  các bước, đã cắt quanh mặt (để đưa vào báo cáo)
  gallery.png              (khi --all) lưới: mỗi hàng một tranh, cột đầu là tranh gốc
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

from poisson import poisson_blend

ROOT = Path(__file__).resolve().parent.parent
LM_DIR = ROOT / "data" / "landmarks"
OUT = ROOT / "outputs" / "08_final"

# ---- cấu hình đã chọn (xem docs/ky-thuat.md) ----
FIT_DROP = ("may_",)  # bỏ lông mày khi tìm phép biến đổi, mask vẫn giữ lông mày
FOREHEAD = 0.3        # nới vùng cho phép lên trán 30% khoảng cách cằm -> lông mày
MARGIN = 0.0          # lề 0%: lề 4% để lộ khóe mắt Mona Lisa (khóe mắt chỉ cách mép bao lồi ~28 px)
LAMBDA = np.inf       # inf = dịch ít nhất trong các vị trí không xén mày/mắt/mũi/miệng
DETAIL_LEVELS = 1     # chỉ lấy tầng 0 từ tranh; lấy thêm tầng 1 làm mờ nét mặt
CROP_PAD = 0.35       # lề khi cắt ảnh minh họa quanh mặt


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rigid = _load("rigid06", "06_rigid.py")  # fit_similarity, allowed_region, optimize_translation, ...
warp05, paste03 = rigid.warp05, rigid.paste03


def composite(face_path, paint_path, margin=MARGIN, verbose=True):
    """Chạy toàn bộ pipeline cho một cặp ảnh. Trả về dict gồm ảnh kết quả, ảnh trung gian và số liệu."""
    face, painting = cv2.imread(str(face_path)), cv2.imread(str(paint_path))
    if face is None or painting is None:
        raise ValueError(f"không đọc được {face_path} hoặc {paint_path}")
    names, A = warp05.load_landmarks(face_path)
    names_b, B = warp05.load_landmarks(paint_path)
    if names != names_b:
        raise ValueError("hai file landmark dùng danh sách điểm khác nhau")

    rigid.MARGIN = margin
    rigid.set_fit_drop(names, FIT_DROP)
    face_w = B[:, 0].max() - B[:, 0].min()

    # 2. similarity
    M0 = rigid.fit_similarity(*rigid.fit_pts(A, B))
    # 3. vùng cho phép
    allowed = rigid.allowed_region(B, names, painting.shape, FOREHEAD)
    # 4. dịch vị trí
    M, (dx, dy), (cut, eye_d, ok) = rigid.optimize_translation(M0, A, B, names, allowed, face_w, LAMBDA)
    # 5. warp (chỉ tính trong khung quanh mặt cho nhanh)
    box = warp05.crop_box(rigid.extend_forehead(B, names, FOREHEAD), painting.shape, pad_ratio=CROP_PAD)
    warped = rigid.warp_global(face, M, painting.shape, box)
    # 6. mask
    A2 = rigid.apply(M, A)
    hull = rigid.hull_mask(A2, painting.shape)
    mask = hull & allowed
    pasted = painting.copy()
    pasted[mask > 0] = warped[mask > 0]
    # 7. tầng 0 từ tranh, 8. Poisson
    detailed = paste03.transfer_detail(warped, painting, box, DETAIL_LEVELS)
    result = poisson_blend(detailed, painting, mask, "normal", verbose=False)

    scale = np.sqrt(abs(np.linalg.det(M[:, :2])))
    angle = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    rms = np.sqrt(np.mean(np.sum((rigid.apply(M0, A) - B) ** 2, axis=1)))
    stats = dict(scale=scale, angle=angle, rms=100 * rms / face_w, cut=cut,
                 dx=100 * dx / face_w, dy=100 * dy / face_w, ok=ok)
    if verbose:
        print(f"{face_path.stem} -> {paint_path.stem}: x{scale:.2f}, xoay {angle:+.1f}°, "
              f"RMS {stats['rms']:.1f}%, dịch ({stats['dx']:+.1f}%, {stats['dy']:+.1f}%), xén {cut:.1f}% mặt, "
              f"{'giữ đủ mày/mắt/mũi/miệng' if ok else 'CÓ landmark mày/mắt/mũi/miệng bị xén'}")
    return dict(painting=painting, warped=warped, allowed=allowed, hull=hull, mask=mask,
                pasted=pasted, result=result, box=box, stats=stats)


def steps_figure(r):
    """tranh | mặt đã warp | mask (vàng = vùng cho phép, đỏ = phần bị xén) | dán cứng | kết quả."""
    y0, y1, x0, x1 = r["box"]
    th = max(1, r["painting"].shape[0] // 700)
    diag = r["warped"].copy()
    cut = (r["hull"] > 0) & (r["allowed"] == 0)
    diag[cut] = (0.5 * diag[cut] + [0, 0, 127.5]).astype(np.uint8)
    for m, color in ((r["allowed"], (0, 255, 255)), (r["mask"], (0, 255, 0))):
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(diag, cnts, -1, color, 2 * th)
    s = r["stats"]
    panels = [(r["painting"], "1. tranh goc"),
              (r["warped"], f"2. similarity x{s['scale']:.2f}"),
              (diag, f"3. mask, xen {s['cut']:.1f}%"),
              (r["pasted"], "4. dan cung"),
              (r["result"], "5. tang 0 + poisson")]
    return np.hstack([paste03.label_panel(img[y0:y1, x0:x1], t) for img, t in panels])


def landmarked(folder):
    """Các ảnh trong folder đã có file landmark."""
    return sorted(p for p in folder.iterdir()
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png") and (LM_DIR / f"{p.stem}.json").exists())


def gallery(rows, h=360):
    """rows: [(tranh, [kết quả, ...]), ...], mỗi ảnh đã cắt quanh mặt."""
    def fit(img):
        return cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)
    lines = [np.hstack([fit(im) for im in [orig] + outs]) for orig, outs in rows]
    w = max(l.shape[1] for l in lines)
    return np.vstack([np.pad(l, ((0, 0), (0, w - l.shape[1]), (0, 0)), constant_values=255) for l in lines])


def main():
    p = argparse.ArgumentParser(description="Ghép mặt vào tranh (pipeline cuối).")
    p.add_argument("face", nargs="?", help="ảnh mặt, ví dụ data/me/Duy1.jpg")
    p.add_argument("painting", nargs="?", help="tranh, ví dụ data/paintings/mona_lisa.jpg")
    p.add_argument("--all", action="store_true", help="chạy mọi cặp mặt x tranh đã có landmark")
    p.add_argument("--margin", type=float, default=MARGIN, help=f"lề vùng cho phép (mặc định {MARGIN})")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.all:
        faces = landmarked(ROOT / "data" / "me")
        paintings = landmarked(ROOT / "data" / "paintings")
        # thứ tự hàng trong gallery: Mona Lisa, Vermeer, Rembrandt, Van Gogh (tranh khác xếp sau)
        order = ["mona_lisa", "1665_Girl_with_a_Pearl_Earring", "Rembrandt_van_Rijn", "vangogh"]
        paintings.sort(key=lambda q: order.index(q.stem) if q.stem in order else len(order))
    elif args.face and args.painting:
        faces, paintings = [Path(args.face)], [Path(args.painting)]
    else:
        p.error("cần ảnh mặt và tranh, hoặc --all")
    for path in faces + paintings:
        if not (LM_DIR / f"{path.stem}.json").exists():
            sys.exit(f"Chưa có landmark cho {path}. Chạy: python src/04_landmarks.py {path}")

    rows = []
    for paint in paintings:
        outs, orig = [], None
        for face in faces:
            try:
                r = composite(face, paint, args.margin)
            except ValueError as e:
                print(f"Bỏ qua {face.stem} -> {paint.stem}: {e}")
                continue
            name = f"{face.stem}_{paint.stem}"
            cv2.imwrite(str(OUT / f"{name}.png"), r["result"])
            cv2.imwrite(str(OUT / f"{name}_steps.png"), steps_figure(r))
            y0, y1, x0, x1 = r["box"]
            orig = r["painting"][y0:y1, x0:x1]
            outs.append(r["result"][y0:y1, x0:x1])
        if outs:
            rows.append((orig, outs))
    if args.all and rows:
        cv2.imwrite(str(OUT / "gallery.png"), gallery(rows))
    print(f"Đã lưu vào {OUT}")


if __name__ == "__main__":
    main()
