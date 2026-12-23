"""Bước căn chỉnh: warp mặt vào tranh bằng lưới tam giác (Chap04), rồi ghép như 03_paste.

Ý tưởng:
  1. Chia mặt trên TRANH thành tam giác (Delaunay trên landmark của tranh). Cùng bộ chỉ số đỉnh
     cho ra tam giác tương ứng trên ảnh của bạn.
  2. Mỗi tam giác có một phép affine riêng (6 ẩn = 3 cặp điểm) -> khớp ĐÚNG 3 đỉnh.
  3. Inverse warping: với mỗi pixel trên tranh, tính nó ứng với điểm nào trên ảnh của bạn
     rồi lấy màu bằng nội suy bilinear -> không có lỗ như forward warping.
  4. Mask = bao lồi của landmark trên tranh (Chap06_07).
  5. Ghép: Poisson normal (src/poisson.py) + tầng 0 Laplacian lấy từ tranh, như bước 8 của 03_paste.

Đầu vào: data/landmarks/<ảnh>.json và data/landmarks/<tranh>.json (tạo bằng 04_landmarks.py).
Chạy:  conda activate cv-btl
       python src/05_warp.py data/me/7.jpg data/paintings/mona_lisa.jpg
       python src/05_warp.py data/me/7.jpg data/paintings/mona_lisa.jpg --drop may_   (bỏ lông mày)
Kết quả lưu ở outputs/05_warp/
"""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay

from poisson import poisson_blend

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "05_warp"
OUT.mkdir(parents=True, exist_ok=True)

ERODE_SIZES = (0, 21)  # so sánh: không erode / erode 21 px như bước 7 của 03_paste
DETAIL_LEVELS = 1      # tầng 0 lấy từ tranh (đã chọn ở 03_paste)

# Dùng lại vài hàm của 03_paste.py (tên file bắt đầu bằng số nên không import thường được)
_spec = importlib.util.spec_from_file_location("paste03", Path(__file__).parent / "03_paste.py")
paste03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paste03)


def load_landmarks(img_path, drop=()):
    """Đọc landmark. drop: các tiền tố tên điểm cần BỎ QUA (ví dụ ("may_",) = không dùng lông mày)."""
    p = ROOT / "data" / "landmarks" / f"{Path(img_path).stem}.json"
    if not p.exists():
        sys.exit(f"Chưa có landmark: {p}. Chạy 04_landmarks.py trước.")
    d = json.loads(p.read_text(encoding="utf-8"))
    keep = [i for i, n in enumerate(d["names"]) if not n.startswith(tuple(drop))]
    return [d["names"][i] for i in keep], np.array(d["points"], np.float64)[keep]


def pop_drop(argv, flag="--drop"):
    """Lấy tùy chọn '<flag> may_,mui_' ra khỏi danh sách tham số. Trả về (argv còn lại, tuple tiền tố)."""
    if flag not in argv:
        return argv, ()
    i = argv.index(flag)
    return argv[:i] + argv[i + 2:], tuple(argv[i + 1].split(","))


def drop_suffix(drop):
    """Hậu tố tên file khi bỏ nhóm điểm, ví dụ ('may_',) -> '_bo_may'."""
    return "".join(f"_bo_{p.rstrip('_')}" for p in drop)


# ---------------------------------------------------------------------------
# Các khối tự cài
# ---------------------------------------------------------------------------
def affine_from_3_points(src_tri, dst_tri):
    """Tìm M (2x3) sao cho M · [x, y, 1]^T = điểm đích, cho đúng 3 cặp điểm.
    6 ẩn, 6 phương trình -> giải hệ tuyến tính (tương đương cv2.getAffineTransform)."""
    A = np.hstack([src_tri, np.ones((3, 1))])  # 3x3: mỗi hàng [x, y, 1]
    # A · M^T = dst  ->  M^T = A^{-1} · dst
    return np.linalg.solve(A, dst_tri).T        # 2x3


def bilinear_sample(img, x, y):
    """Lấy màu tại tọa độ thực (x, y) bằng nội suy bilinear từ 4 pixel xung quanh (Chap04)."""
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    ax, ay = (x - x0)[:, None], (y - y0)[:, None]
    I = img.astype(np.float32)
    top = I[y0, x0] * (1 - ax) + I[y0, x0 + 1] * ax
    bot = I[y0 + 1, x0] * (1 - ax) + I[y0 + 1, x0 + 1] * ax
    return top * (1 - ay) + bot * ay


def inside_triangle(px, py, tri, eps=1e-9):
    """Kiểm tra điểm nằm trong tam giác bằng tọa độ trọng tâm (barycentric)."""
    (x1, y1), (x2, y2), (x3, y3) = tri
    det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    l1 = ((y2 - y3) * (px - x3) + (x3 - x2) * (py - y3)) / det
    l2 = ((y3 - y1) * (px - x3) + (x1 - x3) * (py - y3)) / det
    l3 = 1 - l1 - l2
    return (l1 >= -eps) & (l2 >= -eps) & (l3 >= -eps)


def warp_triangles(src_img, src_pts, dst_shape, dst_pts, tris):
    """Inverse warping từng tam giác: pixel đích -> affine ngược -> điểm trên ảnh nguồn -> bilinear."""
    H, W = dst_shape[:2]
    out = np.zeros((H, W, 3), np.float32)
    covered = np.zeros((H, W), bool)
    for t in tris:
        d_tri, s_tri = dst_pts[t], src_pts[t]
        M = affine_from_3_points(d_tri, s_tri)          # đích -> nguồn (ngược)
        x0, y0 = np.floor(d_tri.min(0)).astype(int)
        x1, y1 = np.ceil(d_tri.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        ys, xs = np.mgrid[y0:y1, x0:x1]
        xs, ys = xs.ravel(), ys.ravel()
        keep = inside_triangle(xs, ys, d_tri) & ~covered[ys, xs]  # cạnh chung: lấy một lần
        xs, ys = xs[keep], ys[keep]
        sx = M[0, 0] * xs + M[0, 1] * ys + M[0, 2]
        sy = M[1, 0] * xs + M[1, 1] * ys + M[1, 2]
        out[ys, xs] = bilinear_sample(src_img, sx, sy)
        covered[ys, xs] = True
    return np.clip(out, 0, 255).astype(np.uint8), covered


def orientation(tri):
    (x1, y1), (x2, y2), (x3, y3) = tri
    return np.sign((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1))


def draw_mesh(img, pts, tris, thick):
    vis = img.copy()
    for t in tris:
        cv2.polylines(vis, [pts[t].astype(np.int32)], True, (255, 200, 0), thick)
    for x, y in pts.astype(int):
        cv2.circle(vis, (x, y), 2 * thick, (0, 0, 255), -1)
    return vis


def crop_box(pts, shape, pad_ratio=0.25):
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    pad = pad_ratio * max(x1 - x0, y1 - y0)
    return (int(max(0, y0 - pad)), int(min(shape[0], y1 + pad)),
            int(max(0, x0 - pad)), int(min(shape[1], x1 + pad)))


def main():
    argv, drop = pop_drop(sys.argv)
    if len(argv) < 3:
        sys.exit(__doc__)
    face_path, paint_path = Path(argv[1]), Path(argv[2])
    face = cv2.imread(str(face_path))
    painting = cv2.imread(str(paint_path))
    names_a, A = load_landmarks(face_path, drop)
    names_b, B = load_landmarks(paint_path, drop)
    if names_a != names_b:
        sys.exit("Hai file landmark dùng danh sách điểm khác nhau -> không tương ứng được.")
    tag = f"{face_path.stem}_{paint_path.stem}{drop_suffix(drop)}"

    # 1. Lưới tam giác Delaunay trên landmark của TRANH; dùng cùng chỉ số cho ảnh của bạn
    tris = Delaunay(B).simplices
    flips = [i for i, t in enumerate(tris) if orientation(A[t]) != orientation(B[t])]
    print(f"{len(B)} điểm, {len(tris)} tam giác. Tam giác bị LẬT (thứ tự đỉnh ngược chiều): {len(flips)}")

    # 2-3. Warp từng tam giác (inverse warping + bilinear)
    warped, covered = warp_triangles(face, A, painting.shape, B, tris)

    # 4. Mask = bao lồi landmark trên tranh
    mask = np.zeros(painting.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(B.astype(np.int32)), 255)
    mask &= covered.astype(np.uint8) * 255  # chỉ giữ chỗ đã warp được

    pasted = painting.copy()
    pasted[mask > 0] = warped[mask > 0]

    # Ảnh minh họa: lưới tam giác trên hai ảnh
    th_a, th_b = max(1, face.shape[0] // 600), max(1, painting.shape[0] // 600)
    ya0, ya1, xa0, xa1 = crop_box(A, face.shape)
    yb0, yb1, xb0, xb1 = crop_box(B, painting.shape)
    mesh_a = draw_mesh(face, A, tris, th_a)[ya0:ya1, xa0:xa1]
    mesh_b = draw_mesh(painting, B, tris, th_b)[yb0:yb1, xb0:xb1]
    hgt = 700
    fit = lambda im: cv2.resize(im, (int(im.shape[1] * hgt / im.shape[0]), hgt))
    cv2.imwrite(str(OUT / f"{tag}_01_mesh.png"), np.hstack([fit(mesh_a), fit(mesh_b)]))
    cv2.imwrite(str(OUT / f"{tag}_02_warped.png"), warped)
    cv2.imwrite(str(OUT / f"{tag}_03_mask.png"), mask)
    cv2.imwrite(str(OUT / f"{tag}_04_pasted.png"), pasted)

    # 5. Ghép: Poisson normal ± tầng 0 từ tranh, với / không erode
    region = (yb0, yb1, xb0, xb1)
    panels = [paste03.label_panel(pasted[yb0:yb1, xb0:xb1], "warp + dan cung")]
    for k in ERODE_SIZES:
        m_k = mask if k == 0 else cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        for detail in (False, True):
            src = paste03.transfer_detail(pasted, painting, region, DETAIL_LEVELS, mask=mask) if detail else pasted
            out = poisson_blend(src, painting, m_k, "normal")
            name = f"erode{k}_{'tang0' if detail else 'nodetail'}"
            cv2.imwrite(str(OUT / f"{tag}_05_{name}.png"), out)
            text = f"poisson, erode {k}" + (", + tang 0" if detail else "")
            panels.append(paste03.label_panel(out[yb0:yb1, xb0:xb1], text))
    cv2.imwrite(str(OUT / f"{tag}_05_compare.png"), np.hstack(panels))
    print(f"Đã lưu vào {OUT}")


if __name__ == "__main__":
    main()
