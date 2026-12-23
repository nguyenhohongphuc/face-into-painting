"""Đặt mặt vào tranh bằng MỘT phép biến đổi toàn cục, giữ nguyên cấu trúc khuôn mặt.

Landmark chỉ dùng để tìm vị trí / góc xoay / kích thước phù hợp, không ép từng điểm trùng nhau.
Tìm phép biến đổi T sao cho Σ ||T(a_i) − b_i||² nhỏ nhất (bình phương tối thiểu) trên cả 31 cặp điểm:

  similarity (4 ẩn a, b, tx, ty):  x' = a·x − b·y + tx,   y' = b·x + a·y + ty
      = xoay + co giãn ĐỀU + dời -> mọi khoảng cách nhân cùng một hệ số -> cấu trúc mặt giữ nguyên
  affine (6 ẩn):                   x' = m00·x + m01·y + m02,   y' = m10·x + m11·y + m12
      = thêm co giãn lệch + nghiêng -> mặt có thể bị kéo dẹt / kéo dài nhẹ

Cả hai đều tuyến tính theo ẩn -> giải bằng np.linalg.lstsq.
Mask = bao lồi landmark CỦA MẶT BẠN sau khi biến đổi (đúng hình mặt bạn, không phải hình Mona Lisa).
Ghép: Poisson normal (src/poisson.py), erode mask ERODE px.

Vùng cho phép = bao lồi landmark của tranh (nới lên trán --forehead, thu vào lề MARGIN).
Mask cuối = bao lồi mặt bạn ∩ vùng cho phép.

Chạy:  conda activate cv-btl
       python src/06_rigid.py data/me/Duy1.jpg data/paintings/mona_lisa.jpg
       python src/06_rigid.py data/me/Duy1.jpg data/paintings/mona_lisa.jpg --levels 1 --forehead 0,0.15,0.3
Kết quả lưu ở outputs/06_rigid/. Nếu đã chạy 05_warp.py cho cùng ảnh, ảnh so sánh có thêm cột lưới tam giác.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

from poisson import poisson_blend

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "06_rigid"
OUT.mkdir(parents=True, exist_ok=True)
ERODE = 21


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


warp05 = _load("warp05", "05_warp.py")    # load_landmarks, bilinear_sample, crop_box
paste03 = warp05.paste03                  # label_panel


FIT_KEEP = None  # mảng bool: điểm nào được dùng để TÌM phép biến đổi (None = tất cả). Mask vẫn dùng đủ điểm.


def fit_pts(A, B):
    """Chỉ lấy các điểm dùng để fit (bỏ nhóm --fit-drop)."""
    return (A, B) if FIT_KEEP is None else (A[FIT_KEEP], B[FIT_KEEP])


def set_fit_drop(names, fit_drop):
    global FIT_KEEP
    FIT_KEEP = np.array([not n.startswith(fit_drop) for n in names]) if fit_drop else None


def fit_similarity(A, B):
    """Bình phương tối thiểu cho x' = a·x − b·y + tx, y' = b·x + a·y + ty. Trả về M (2x3)."""
    n = len(A)
    X = np.zeros((2 * n, 4))
    X[0::2] = np.column_stack([A[:, 0], -A[:, 1], np.ones(n), np.zeros(n)])  # phương trình cho x'
    X[1::2] = np.column_stack([A[:, 1], A[:, 0], np.zeros(n), np.ones(n)])   # phương trình cho y'
    a, b, tx, ty = np.linalg.lstsq(X, B.reshape(-1), rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]])


def fit_affine(A, B):
    """Bình phương tối thiểu cho affine tổng quát (6 ẩn). Trả về M (2x3)."""
    X = np.column_stack([A, np.ones(len(A))])        # n x 3
    return np.linalg.lstsq(X, B, rcond=None)[0].T    # 2 x 3


def apply(M, P):
    return P @ M[:, :2].T + M[:, 2]


def describe(M):
    """Tách hệ số co giãn theo 2 trục, góc xoay, độ lệch tỉ lệ (1 = co giãn đều)."""
    S = np.linalg.svd(M[:, :2], compute_uv=False)
    angle = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    return f"co giãn {S[0]:.3f} / {S[1]:.3f} (lệch tỉ lệ {S[0] / S[1]:.3f}), xoay {angle:+.1f}°"


MARGIN = 0.04  # fit_inside: thu vùng mặt Mona Lisa vào trong một lề = 4% bề rộng mặt bà
# Mức co giãn để so sánh: 0 = fit_inside (mặt nằm trọn), 1 = similarity (khớp landmark nhất).
# Hai phép có cùng góc xoay -> nội suy tuyến tính ma trận vẫn là similarity (chỉ co giãn + vị trí đổi).
SCALE_LEVELS = (0.0, 0.5, 1.0)  # đổi bằng tham số thứ 3 trên dòng lệnh, ví dụ: 1,1.25,1.5
# (mức > 1 = phóng to hơn cả similarity; cắt-rồi-phóng-rồi-cắt tiếp cũng cho ra đúng kết quả này)


def hull_mask(P, shape):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(P).astype(np.int32)), 255)
    return m


def extend_forehead(B, names, forehead):
    """Đẩy các điểm phía trên của mặt (lông mày) lên thêm `forehead` × (khoảng cách cằm -> lông mày),
    theo TRỤC KHUÔN MẶT (cằm -> giữa lông mày), không theo trục dọc của ảnh -> đúng cả khi đầu nghiêng.
    Dùng cho mọi tranh: điểm lông mày nhận theo tên ('may_*'); nếu danh sách không có lông mày thì
    lấy 25% số điểm nằm cao nhất. Cằm = 'ham_05' nếu có, không thì điểm thấp nhất."""
    B2 = B.astype(np.float64).copy()
    if forehead <= 0:
        return B2
    brow = np.array([n.startswith("may_") for n in names])
    chin = B[names.index("ham_05")] if "ham_05" in names else B[np.argmax(B[:, 1])]
    if not brow.any():
        brow = B[:, 1] <= np.percentile(B[:, 1], 25)
        print("  (không có điểm 'may_*': dùng 25% số điểm cao nhất làm cạnh trên)")
    up = B[brow].mean(0) - chin
    height = np.linalg.norm(up)
    B2[brow] += forehead * height * up / height
    return B2


def allowed_region(B, names, shape, forehead):
    """Vùng cho phép = bao lồi landmark của tranh (đã nới lên trán), thu vào một lề MARGIN."""
    face_w = B[:, 0].max() - B[:, 0].min()
    k = max(3, int(2 * MARGIN * face_w) | 1)
    return cv2.erode(hull_mask(extend_forehead(B, names, forehead), shape),
                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def fit_cover(A, B, shape, target):
    """Ngược với fit_inside: mặt bạn TRÙM KÍN vùng target (mặt Mona Lisa).
    - góc xoay: từ similarity (theo fit_pts)
    - vị trí: tâm bao lồi mặt bạn trùng tâm target
    - kích thước: tìm nhị phân hệ số s NHỎ NHẤT mà bao lồi mặt bạn chứa trọn target."""
    ys, xs = np.nonzero(target)
    c_t = np.array([xs.mean(), ys.mean()])
    Ms = fit_similarity(*fit_pts(A, B))
    R = Ms[:, :2] / np.sqrt(abs(np.linalg.det(Ms[:, :2])))
    hull_a = A[cv2.convexHull(A.astype(np.float32), returnPoints=False).ravel()]
    c_a = hull_a.mean(0)

    def make(s):
        lin = s * R
        return np.hstack([lin, (c_t - lin @ c_a)[:, None]])

    def covers(s):
        return not np.any(target & ~hull_mask(apply(make(s), A), shape))

    face_w = B[:, 0].max() - B[:, 0].min()
    lo, hi = 0.0, 10.0 * face_w / (A[:, 0].max() - A[:, 0].min())
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if covers(mid) else (mid, hi)
    return make(hi)


def fit_inside(A, B, shape, allowed):
    """Giữ nguyên hình mặt (similarity), đặt TRỌN trong vùng cho phép, to nhất có thể.
    - góc xoay: lấy từ similarity bình phương tối thiểu
    - vị trí: tâm bao lồi mặt bạn trùng tâm vùng cho phép
    - kích thước: tìm nhị phân hệ số s lớn nhất mà bao lồi mặt bạn không lấn ra ngoài vùng cho phép
    Trả về M."""
    face_w = B[:, 0].max() - B[:, 0].min()
    ys, xs = np.nonzero(allowed)
    c_allowed = np.array([xs.mean(), ys.mean()])

    Ms = fit_similarity(*fit_pts(A, B))
    R = Ms[:, :2] / np.sqrt(abs(np.linalg.det(Ms[:, :2])))  # chỉ giữ phần xoay (bỏ co giãn)
    hull_a = A[cv2.convexHull(A.astype(np.float32), returnPoints=False).ravel()]
    c_a = hull_a.mean(0)

    def make(s):
        lin = s * R
        return np.hstack([lin, (c_allowed - lin @ c_a)[:, None]])  # tâm mặt bạn -> tâm vùng cho phép

    def fits(s):
        m = hull_mask(apply(make(s), A), shape)
        return not np.any(m & ~allowed)

    lo, hi = 0.0, 10.0 * face_w / (A[:, 0].max() - A[:, 0].min())
    for _ in range(30):  # tìm nhị phân
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return make(lo)


SEARCH_RANGE = 0.15  # tối ưu vị trí: dịch tối đa ±15% bề rộng mặt (trên tranh) theo mỗi chiều


FEATURE_PREFIXES = ("may_", "mat_", "mui_", "mieng_")  # điểm không được xén khi bật ràng buộc


def optimize_translation(M, A, B, names, allowed, face_w, lam, protect=True):
    """Giữ nguyên co giãn + góc xoay của M, chỉ tìm phép dịch (dx, dy).
    Hàm mục tiêu:  J = %diện tích mặt bị xén + lam · (khoảng cách tâm mắt bạn -> tâm mắt tranh, % bề rộng mặt)
      lam = 0   : chỉ quan tâm xén (mặt sẽ trôi lên trán)
      lam = inf : trong các vị trí hợp lệ, chọn vị trí DỊCH ÍT NHẤT so với chỗ similarity đặt
    protect: loại các vị trí làm landmark mày/mắt/mũi/miệng rơi ra ngoài vùng cho phép (ràng buộc cứng).
    Quét lưới thô rồi tinh chỉnh dần (bước giảm một nửa mỗi vòng).
    Trả về (M mới, (dx, dy), thong_tin) với thong_tin = (%xén, %lệch mắt, hợp lệ?)."""
    A2 = apply(M, A)
    hull = cv2.convexHull(np.round(A2).astype(np.int32))
    x, y, w, h = cv2.boundingRect(hull)
    R = int(SEARCH_RANGE * face_w)
    H, W = allowed.shape
    bx0, by0 = max(0, x - R - 2), max(0, y - R - 2)
    bx1, by1 = min(W, x + w + R + 2), min(H, y + h + R + 2)
    outside = allowed[by0:by1, bx0:bx1] == 0
    poly = hull.reshape(-1, 2) - [bx0, by0]
    buf = np.zeros(outside.shape, np.uint8)
    cv2.fillConvexPoly(buf, poly.astype(np.int32), 1)
    area = np.count_nonzero(buf)

    eye = np.array([n.startswith("mat_") for n in names])
    eye_a, eye_b = A2[eye].mean(0), B[eye].mean(0)
    feat = A2[np.array([n.startswith(FEATURE_PREFIXES) for n in names])]

    def info(dx, dy):
        buf[:] = 0
        cv2.fillConvexPoly(buf, (poly + [dx, dy]).astype(np.int32), 1)
        cut = 100 * np.count_nonzero(buf[outside]) / area
        eye_d = 100 * np.linalg.norm(eye_a + [dx, dy] - eye_b) / face_w
        px, py = np.round(feat[:, 0] + dx).astype(int), np.round(feat[:, 1] + dy).astype(int)
        inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        ok = bool(inside.all() and allowed[py, px].all())
        return cut, eye_d, ok

    def cost(dx, dy):
        cut, eye_d, ok = info(dx, dy)
        bad = int(protect and not ok)
        shift2 = dx * dx + dy * dy
        if np.isinf(lam):
            return (bad, shift2, cut)
        return (bad, cut + lam * eye_d, shift2)

    best = (cost(0, 0), 0, 0)
    step = max(1, R // 8)
    centers = [(0, 0)]
    while True:
        cands = {(cx + i * step, cy + j * step) for cx, cy in centers
                 for i in range(-8, 9) for j in range(-8, 9)}
        for dx, dy in cands:
            if abs(dx) <= R and abs(dy) <= R:
                c = cost(dx, dy)
                if c < best[0]:
                    best = (c, dx, dy)
        if step == 1:
            break
        centers, step = [(best[1], best[2])], max(1, step // 2)
    _, dx, dy = best
    M2 = M.copy()
    M2[:, 2] += [dx, dy]
    return M2, (dx, dy), info(dx, dy)


def warp_global(src, M, dst_shape, box):
    """Inverse warping với một phép affine (hoặc similarity) cho cả vùng box trên tranh."""
    y0, y1, x0, x1 = box
    Minv = cv2.invertAffineTransform(M)  # đích -> nguồn
    ys, xs = np.mgrid[y0:y1, x0:x1]
    xs, ys = xs.ravel(), ys.ravel()
    sx = Minv[0, 0] * xs + Minv[0, 1] * ys + Minv[0, 2]
    sy = Minv[1, 0] * xs + Minv[1, 1] * ys + Minv[1, 2]
    out = np.zeros((*dst_shape[:2], 3), np.uint8)
    ok = (sx >= 0) & (sx <= src.shape[1] - 1) & (sy >= 0) & (sy <= src.shape[0] - 1)
    out[ys[ok], xs[ok]] = np.clip(warp05.bilinear_sample(src, sx[ok], sy[ok]), 0, 255).astype(np.uint8)
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Đặt mặt vào tranh bằng một phép similarity (giữ cấu trúc mặt).")
    p.add_argument("face", help="ảnh mặt, ví dụ data/me/Duy1.jpg")
    p.add_argument("painting", help="tranh, ví dụ data/paintings/mona_lisa.jpg")
    p.add_argument("--levels", default=",".join(map(str, SCALE_LEVELS)),
                   help="mức co giãn, 0 = fit_inside, 1 = similarity, >1 = to hơn. Ví dụ: 0,0.5,1")
    p.add_argument("--forehead", default="0",
                   help="nới vùng cho phép lên trán, tính theo khoảng cách cằm->lông mày. Ví dụ: 0,0.15,0.3")
    p.add_argument("--optimize-position", action="store_true",
                   help="thêm các bản đã dịch mặt (giữ co giãn + góc xoay), mỗi giá trị lambda một bản")
    p.add_argument("--lambdas", default="0,0.5,1,inf",
                   help="hệ số phạt lệch tâm mắt, inf = dịch ít nhất trong các vị trí hợp lệ")
    p.add_argument("--no-protect", action="store_true",
                   help="tắt ràng buộc không được xén landmark mày/mắt/mũi/miệng")
    p.add_argument("--detail", action="store_true",
                   help="thêm bản đầy đủ: tầng 0 Laplacian lấy từ tranh (vết nứt sơn) rồi mới Poisson")
    p.add_argument("--margin", type=float, default=None,
                   help="lề thu vùng cho phép vào trong, tính theo bề rộng mặt tranh (mặc định MARGIN = 0.04)")
    p.add_argument("--fit-drop", default="",
                   help="bỏ nhóm điểm khi TÌM phép biến đổi nhưng vẫn giữ trong mask, ví dụ: may_")
    p.add_argument("--drop", default="",
                   help="bỏ qua các nhóm điểm theo tiền tố tên, ví dụ: may_ (không dùng lông mày)")
    return p.parse_args()


def main():
    args = parse_args()
    face_path, paint_path = Path(args.face), Path(args.painting)
    levels = [float(v) for v in args.levels.split(",")]
    foreheads = [float(v) for v in args.forehead.split(",")]
    lambdas = [float(v) for v in args.lambdas.split(",")]
    face, painting = cv2.imread(str(face_path)), cv2.imread(str(paint_path))
    if face is None or painting is None:
        sys.exit("Không đọc được ảnh mặt hoặc tranh.")
    drop = tuple(v for v in args.drop.split(",") if v)
    names_a, A = warp05.load_landmarks(face_path, drop)
    names_b, B = warp05.load_landmarks(paint_path, drop)
    if names_a != names_b:
        sys.exit("Hai file landmark dùng danh sách điểm khác nhau.")
    global MARGIN
    if args.margin is not None:
        MARGIN = args.margin
    fit_drop = tuple(v for v in args.fit_drop.split(",") if v)
    set_fit_drop(names_a, fit_drop)
    tag = f"{face_path.stem}_{paint_path.stem}{warp05.drop_suffix(drop)}" + \
        "".join(f"_fit_bo_{p.rstrip('_')}" for p in fit_drop) + \
        (f"_le{round(MARGIN * 100)}" if args.margin is not None else "")
    box = warp05.crop_box(extend_forehead(B, names_b, max(foreheads)), painting.shape, pad_ratio=0.35)
    y0, y1, x0, x1 = box

    panels = []
    allowed = allowed_region(B, names_b, painting.shape, foreheads[0])
    fitters = (("fit_inside", None), ("similarity", fit_similarity), ("affine", fit_affine))
    for kind, fit in fitters:
        if kind == "fit_inside":
            M = fit_inside(A, B, painting.shape, allowed)
        else:
            M = fit(*fit_pts(A, B))
        A2 = apply(M, A)
        rms = np.sqrt(np.mean(np.sum((A2 - B) ** 2, axis=1)))
        face_w = B[:, 0].max() - B[:, 0].min()
        print(f"[{kind:10s}] {describe(M)} | sai lệch landmark RMS = {rms:.1f} px "
              f"({100 * rms / face_w:.1f}% bề rộng mặt tranh)")

        warped = warp_global(face, M, painting.shape, box)
        mask = np.zeros(painting.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(A2.astype(np.int32)), 255)
        pasted = painting.copy()
        pasted[mask > 0] = warped[mask > 0]
        # fit_inside: viền đã nằm trên da Mona Lisa nhờ lề MARGIN -> không cần erode thêm
        m_e = mask if kind == "fit_inside" else cv2.erode(
            mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE, ERODE)))
        out = poisson_blend(pasted, painting, m_e, "normal")

        # minh họa: điểm Mona Lisa (đỏ) và điểm của bạn sau biến đổi (xanh) -> thấy chỗ hai mặt khác hình
        vis = pasted.copy()
        th = max(1, painting.shape[0] // 700)
        if kind == "fit_inside":  # vẽ vùng cho phép (vàng)
            cnts, _ = cv2.findContours(allowed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, (0, 255, 255), 2 * th)
        for (bx, by), (ax, ay) in zip(B.astype(int), A2.astype(int)):
            cv2.line(vis, (bx, by), (ax, ay), (255, 255, 255), th)
            cv2.circle(vis, (bx, by), 3 * th, (0, 0, 255), -1)
            cv2.circle(vis, (ax, ay), 3 * th, (0, 255, 0), -1)

        cv2.imwrite(str(OUT / f"{tag}_{kind}_pasted.png"), vis)
        cv2.imwrite(str(OUT / f"{tag}_{kind}_poisson.png"), out)
        label = "fit_inside: vang = vung cho phep" if kind == "fit_inside" else f"{kind}: do=ML, xanh=ban"
        panels.append(paste03.label_panel(vis[y0:y1, x0:x1], label))
        panels.append(paste03.label_panel(out[y0:y1, x0:x1], f"{kind} + poisson"))

    # Lưới so sánh: mỗi HÀNG một mức nới trán, mỗi CỘT một mức co giãn.
    # mask = bao lồi mặt bạn ∩ vùng cho phép (mặt to nhưng viền không chạm tóc)
    M1 = fit_similarity(*fit_pts(A, B))
    th = max(1, painting.shape[0] // 700)
    rows = []
    for fh in foreheads:
        allowed = allowed_region(B, names_b, painting.shape, fh)
        M0 = fit_inside(A, B, painting.shape, allowed)
        print(f"Nới trán {int(fh * 100)}%:  mức co giãn | hệ số | mặt bị xén | landmark (ngoài viền hàm) bị xén")
        row = []
        face_w = B[:, 0].max() - B[:, 0].min()
        for t in levels:
          M_t = (1 - t) * M0 + t * M1
          variants = [("", M_t)]
          if args.optimize_position:
              for lam in lambdas:
                  M_opt, (dx, dy), (c, e, ok) = optimize_translation(
                      M_t, A, B, names_a, allowed, face_w, lam, protect=not args.no_protect)
                  tag_l = "inf" if np.isinf(lam) else f"{lam:g}"
                  variants.append((f"_lam{tag_l}", M_opt))
                  lim = " (CHẠM giới hạn tìm kiếm)" if max(abs(dx), abs(dy)) >= int(SEARCH_RANGE * face_w) else ""
                  print(f"      λ={tag_l:4s}: dịch dx={100 * dx / face_w:+5.1f}%, dy={100 * dy / face_w:+5.1f}% | "
                        f"xén {c:4.1f}% | lệch tâm mắt {e:4.1f}% | "
                        f"{'giữ đủ mày/mắt/mũi/miệng' if ok else 'KHÔNG tìm được vị trí giữ đủ mày/mắt/mũi/miệng'}{lim}")
          for suffix, M in variants:
            scale = np.sqrt(abs(np.linalg.det(M[:, :2])))
            A2 = apply(M, A)
            hull = hull_mask(A2, painting.shape)
            mask = hull & allowed
            cut = 100 * (1 - np.count_nonzero(mask) / np.count_nonzero(hull))
            H, W = allowed.shape
            ri = np.round(A2).astype(int)
            lost = [n for n, (px, py) in zip(names_a, ri)
                    if not n.startswith("ham_")
                    and not (0 <= py < H and 0 <= px < W and allowed[py, px])]
            label_v = suffix.replace("_lam", "lambda=") if suffix else "vi tri goc"
            print(f"      {int(t * 100):3d}% {label_v:13s} | x{scale:.3f} | {cut:5.1f}% diện tích mặt | "
                  f"{', '.join(lost) if lost else 'không'}")

            warped = warp_global(face, M, painting.shape, box)
            pasted = painting.copy()
            pasted[mask > 0] = warped[mask > 0]
            out = poisson_blend(pasted, painting, mask, "normal", verbose=False)
            name = f"{tag}_fh{int(fh * 100)}_scale{int(t * 100)}{suffix}"
            cv2.imwrite(str(OUT / f"{name}_poisson.png"), out)
            if args.detail:  # bản đầy đủ: mặt − tầng0(mặt) + tầng0(tranh), rồi Poisson (như 03_paste bước 8)
                # tầng 0 của mặt tính trên ảnh mặt đã warp, CHƯA dán: nếu tính trên `pasted` thì tầng 0
                # bắt cả bước nhảy mặt/tranh ở viền mask -> Poisson lan độ lệch đó vào cả mặt (mặt mất màu vàng)
                src_d = paste03.transfer_detail(warped, painting, box, 1)
                out_d = poisson_blend(src_d, painting, mask, "normal", verbose=False)
                cv2.imwrite(str(OUT / f"{name}_tang0_poisson.png"), out_d)

            # minh họa: đỏ = phần mặt bị xén, xanh = viền mask thật, vàng = vùng cho phép
            vis = out.copy()
            cut_area = (hull > 0) & (allowed == 0)
            vis[cut_area] = (0.5 * vis[cut_area] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
            cnts, _ = cv2.findContours(allowed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, (0, 255, 255), th)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, (0, 255, 0), th)
            cv2.imwrite(str(OUT / f"{name}_vis.png"), vis)
            short = suffix.replace("_lam", " L=") if suffix else ""
            row.append(paste03.label_panel(vis[y0:y1, x0:x1],
                                           f"tran {int(fh * 100)}%, {int(t * 100)}%{short}: xen {cut:.1f}%"))
            row.append(paste03.label_panel(out[y0:y1, x0:x1],
                                           f"tran {int(fh * 100)}%, {int(t * 100)}%{short} + poisson"))
            if args.detail:
                row.append(paste03.label_panel(out_d[y0:y1, x0:x1],
                                               f"tran {int(fh * 100)}%, {int(t * 100)}%{short} + tang 0 + poisson"))
        rows.append(np.hstack(row))
    cv2.imwrite(str(OUT / f"{tag}_scale_compare.png"), np.vstack(rows))

    tri = ROOT / "outputs" / "05_warp" / f"{tag}_05_erode21_nodetail.png"
    if tri.exists():
        panels.append(paste03.label_panel(cv2.imread(str(tri))[y0:y1, x0:x1], "luoi tam giac + poisson"))
    cv2.imwrite(str(OUT / f"{tag}_compare.png"), np.hstack(panels))
    print(f"Đã lưu vào {OUT}")


if __name__ == "__main__":
    main()
