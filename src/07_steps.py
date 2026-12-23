"""Minh họa cho báo cáo: từng cách đặt mặt và từng bước sửa, mỗi ô ghi rõ vấn đề kèm số liệu.

Hình 1 (<ảnh>_1_resize.png): bốn cách đưa mặt về đúng cỡ
  hình chữ nhật (03, nếu có) | affine | lưới tam giác (05) | fit_inside | similarity
Hình 2 (<ảnh>_2_fixes.png): xử lý cái "mất" của similarity
  giao hai mask | + nới trán 30% | + dịch vị trí (λ = inf) | + tầng 0 từ tranh

Mỗi cột: hàng trên = ảnh chẩn đoán (vẽ ký hiệu), hàng dưới = kết quả Poisson sạch.
Ký hiệu: vàng = vùng cho phép (da trong tranh), xanh lá = viền mask, đỏ tô = phần mặt bị xén / tràn ra,
         chấm đỏ = landmark của tranh, chấm xanh = landmark của bạn, vòng đỏ = landmark mày/mắt/mũi/miệng bị xén.

Chạy:  python src/07_steps.py data/me/7.jpg data/paintings/mona_lisa.jpg
       python src/07_steps.py data/me/7.jpg data/paintings/mona_lisa.jpg --drop may_   (bỏ lông mày)
       python src/07_steps.py data/me/7.jpg data/paintings/mona_lisa.jpg --fit-drop may_
              (căn theo mắt mũi miệng hàm, nhưng mask vẫn giữ lông mày)
Kết quả: outputs/07_steps/
"""
import importlib.util
import sys
import textwrap
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial import Delaunay  # noqa: E402

from poisson import poisson_blend  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "07_steps"
OUT.mkdir(parents=True, exist_ok=True)
RECT_03 = (690, 450, 420, 560)  # khung đã chọn tay cho 03_paste
FOREHEAD = 0.3


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r06 = _load("r06", "06_rigid.py")
warp05, paste03 = r06.warp05, r06.paste03


def lost_points(names, P, allowed):
    """Chỉ số các landmark mày/mắt/mũi/miệng nằm ngoài vùng cho phép."""
    H, W = allowed.shape
    out = []
    for i, (n, (x, y)) in enumerate(zip(names, np.round(P).astype(int))):
        if n.startswith(r06.FEATURE_PREFIXES) and not (0 <= y < H and 0 <= x < W and allowed[y, x]):
            out.append(i)
    return out


def overlay(img, th, hull=None, allowed=None, mask=None, lost=None, P=None):
    vis = img.copy()
    if hull is not None and allowed is not None:
        cut = (hull > 0) & (allowed == 0)
        vis[cut] = (0.45 * vis[cut] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    for m, color in ((allowed, (0, 255, 255)), (mask, (0, 255, 0))):
        if m is not None:
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, color, 2 * th)
    if lost and P is not None:
        for i in lost:
            cv2.circle(vis, tuple(np.round(P[i]).astype(int)), 9 * th, (0, 0, 255), 2 * th)
    return vis


def draw_pairs(img, A2, B, th):
    vis = img.copy()
    for (bx, by), (ax, ay) in zip(B.astype(int), A2.astype(int)):
        cv2.line(vis, (bx, by), (ax, ay), (255, 255, 255), th)
        cv2.circle(vis, (bx, by), 3 * th, (0, 0, 255), -1)
        cv2.circle(vis, (ax, ay), 3 * th, (0, 255, 0), -1)
    return vis


def place(face, painting, M, mask, box, detail=False):
    """Warp toàn cục, dán theo mask, (tầng 0), Poisson normal. Trả về (ảnh dán cứng, kết quả)."""
    warped = r06.warp_global(face, M, painting.shape, box)
    pasted = painting.copy()
    pasted[mask > 0] = warped[mask > 0]
    src = paste03.transfer_detail(pasted, painting, box, 1, mask=mask) if detail else pasted
    return pasted, poisson_blend(src, painting, mask, "normal", verbose=False)


def figure(cols, path, crop, suptitle):
    y0, y1, x0, x1 = crop
    n = len(cols)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 2 * 3.6 * (y1 - y0) / (x1 - x0) + 1.6))
    axes = np.array(axes).reshape(2, n)
    for j, (title, problem, top, bottom) in enumerate(cols):
        for i, im in enumerate((top, bottom)):
            ax = axes[i, j]
            ax.imshow(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
            ax.set_xticks([]), ax.set_yticks([])
        axes[0, j].set_title(title, fontsize=11, fontweight="bold")
        axes[1, j].set_xlabel("\n".join(textwrap.wrap(problem, 34)), fontsize=9, color="#b00000")
    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    argv, fit_drop = warp05.pop_drop(sys.argv, "--fit-drop")
    argv, drop = warp05.pop_drop(argv)
    argv, margin = warp05.pop_drop(argv, "--margin")   # lề thu vùng cho phép, ví dụ --margin 0.02
    if margin:
        r06.MARGIN = float(margin[0])
    if len(argv) < 3:
        sys.exit(__doc__)
    face_path, paint_path = Path(argv[1]), Path(argv[2])
    face, painting = cv2.imread(str(face_path)), cv2.imread(str(paint_path))
    names, A = warp05.load_landmarks(face_path, drop)
    names_b, B = warp05.load_landmarks(paint_path, drop)
    if names != names_b:
        sys.exit("Hai file landmark dùng danh sách điểm khác nhau.")
    r06.set_fit_drop(names, fit_drop)
    stem = f"{face_path.stem}_{paint_path.stem}" + warp05.drop_suffix(drop) + "".join(f"_fit_bo_{p.rstrip('_')}" for p in fit_drop)
    if margin:
        stem += f"_le{round(r06.MARGIN * 100)}"
    shape = painting.shape
    th = max(1, shape[0] // 700)
    face_w = B[:, 0].max() - B[:, 0].min()
    box = warp05.crop_box(r06.extend_forehead(B, names, FOREHEAD), shape, pad_ratio=0.35)
    crop = warp05.crop_box(B, shape, pad_ratio=0.3)
    allowed0 = r06.allowed_region(B, names, shape, 0)
    allowed30 = r06.allowed_region(B, names, shape, FOREHEAD)
    rms = lambda P: 100 * np.sqrt(np.mean(np.sum((P - B) ** 2, axis=1))) / face_w

    # ---------------- Hình 1: các cách đưa mặt về đúng cỡ ----------------
    cols = []
    p03 = ROOT / "outputs" / "03_paste" / f"{stem}_{paint_path.stem}_06_poisson_normal_color.png"
    if p03.exists():
        res = cv2.imread(str(p03))
        x, y, w, h = RECT_03
        top = res.copy()
        cv2.rectangle(top, (x, y), (x + w, y + h), (0, 255, 255), 2 * th)
        cols.append(("Hình chữ nhật (03)", "Khung ước lượng bằng mắt, kéo giãn ngang/dọc riêng: sai tỉ lệ, "
                     "mắt miệng không rơi đúng chỗ", top, res))

    M_aff = r06.fit_affine(*r06.fit_pts(A, B))
    S = np.linalg.svd(M_aff[:, :2], compute_uv=False)
    A_aff = r06.apply(M_aff, A)
    hull = r06.hull_mask(A_aff, shape)
    pasted, res = place(face, painting, M_aff, hull, box)
    cols.append(("Affine", f"Lệch tỉ lệ {S[0] / S[1]:.2f} giữa hai trục: mặt bị kéo dẹt; "
                 f"landmark vẫn lệch (RMS {rms(A_aff):.1f}% bề rộng mặt)", draw_pairs(pasted, A_aff, B, th), res))

    tris = Delaunay(B).simplices
    M_sim = r06.fit_similarity(*r06.fit_pts(A, B))
    s2 = abs(np.linalg.det(M_sim[:, :2]))
    def area(P):  # diện tích tam giác (công thức tích chéo)
        return abs((P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[1, 1] - P[0, 1]) * (P[2, 0] - P[0, 0])) / 2

    ratios = np.array([area(B[t]) / max(area(A[t]) * s2, 1e-9) for t in tris])
    warped, covered = warp05.warp_triangles(face, A, shape, B, tris)
    mask_t = r06.hull_mask(B, shape) & (covered.astype(np.uint8) * 255)
    pasted = painting.copy()
    pasted[mask_t > 0] = warped[mask_t > 0]
    res = poisson_blend(pasted, painting, mask_t, "normal", verbose=False)
    cols.append(("Lưới tam giác (05)", f"Khít 100% nhưng mỗi tam giác giãn khác nhau: diện tích x{ratios.min():.2f} "
                 f"đến x{ratios.max():.2f} → mặt méo", warp05.draw_mesh(pasted, B, tris, th), res))

    M_fit = r06.fit_inside(A, B, shape, allowed0)
    A_fit = r06.apply(M_fit, A)
    hull = r06.hull_mask(A_fit, shape)
    pasted, res = place(face, painting, M_fit, hull, box)
    shrink = 100 * (1 - np.sqrt(abs(np.linalg.det(M_fit[:, :2])) / s2))
    cols.append(("fit_inside", f"Không tràn ra tóc, nhưng mặt nhỏ hơn similarity {shrink:.0f}%: "
                 "mắt nhỏ, lộ cằm nhân vật trong tranh", overlay(pasted, th, allowed=allowed0, mask=hull), res))

    A_sim = r06.apply(M_sim, A)
    hull_sim = r06.hull_mask(A_sim, shape)
    pasted, res = place(face, painting, M_sim, hull_sim, box)
    over = 100 * np.count_nonzero(hull_sim & ~allowed0) / np.count_nonzero(hull_sim)
    cols.append(("Similarity", f"Giữ tỉ lệ, cỡ tự nhiên (RMS {rms(A_sim):.1f}%), nhưng {over:.1f}% mặt tràn "
                 "ra ngoài da trong tranh (đỏ) → Poisson kéo màu tóc/râu vào má",
                 overlay(pasted, th, hull=hull_sim, allowed=allowed0, mask=hull_sim), res))
    figure(cols, OUT / f"{stem}_1_resize.png", crop,
           f"{stem}: các cách đưa mặt về đúng cỡ (hàng trên: chẩn đoán, hàng dưới: Poisson)")

    # ---------------- Hình 2: xử lý cái "mất" của similarity ----------------
    def cut_pct(hull, allowed):
        return 100 * np.count_nonzero(hull & ~allowed) / np.count_nonzero(hull)

    def lost_text(lost):
        return "mất " + ", ".join(names[i] for i in lost) if lost else "không mất điểm mày/mắt/mũi/miệng"

    cols = []
    mask = hull_sim & allowed0
    lost = lost_points(names, A_sim, allowed0)
    pasted, res = place(face, painting, M_sim, mask, box)
    cols.append(("1. Giao hai mask", f"Hết nâu ở má, xén {cut_pct(hull_sim, allowed0):.1f}% mặt; "
                 f"phần mặt ngoài vùng da bị cắt → {lost_text(lost)}",
                 overlay(pasted, th, hull_sim, allowed0, mask, lost, A_sim), res))

    mask = hull_sim & allowed30
    lost = lost_points(names, A_sim, allowed30)
    pasted, res = place(face, painting, M_sim, mask, box)
    cols.append((f"2. + Nới trán {int(FOREHEAD * 100)}%", f"{lost_text(lost).capitalize()}; nhưng vẫn xén "
                 f"{cut_pct(hull_sim, allowed30):.1f}% vì phần tràn nằm ở hai bên má",
                 overlay(pasted, th, hull_sim, allowed30, mask, lost, A_sim), res))

    M_opt, (dx, dy), (c, e, ok) = r06.optimize_translation(M_sim, A, B, names, allowed30, face_w, np.inf)
    A_opt = r06.apply(M_opt, A)
    hull = r06.hull_mask(A_opt, shape)
    mask = hull & allowed30
    lost = lost_points(names, A_opt, allowed30)
    pasted, res_opt = place(face, painting, M_opt, mask, box)
    top = overlay(pasted, th, hull, allowed30, mask, lost, A_opt)
    eye = np.array([n.startswith("mat_") for n in names])
    if dx or dy:
        p0 = tuple(np.round(A_sim[eye].mean(0)).astype(int))
        cv2.arrowedLine(top, p0, (p0[0] + dx, p0[1] + dy), (255, 0, 255), 2 * th, tipLength=0.3)
    move = (f"dịch {100 * dx / face_w:+.1f}% / {100 * dy / face_w:+.1f}% bề rộng mặt" if dx or dy
            else "không cần dịch (vị trí gốc đã hợp lệ)")
    cols.append(("3. + Dịch vị trí (λ = inf)", f"{move}; {lost_text(lost)}, xén {c:.1f}%. "
                 "Còn lại: mặt mịn như ảnh chụp, tranh có vết nứt → vẫn thấy ranh giới", top, res_opt))

    _, res_d = place(face, painting, M_opt, mask, box, detail=True)
    # hàng trên: phóng to vùng mắt + mũi (một nửa khung cắt) cho thấy vết nứt và nét lạ của Mona Lisa
    y0, y1, x0, x1 = crop
    ch, cw = (y1 - y0) // 2, (x1 - x0) // 2
    cx, cy = np.round(A_opt[[n.startswith(("mat_", "mui_")) for n in names]].mean(0)).astype(int)
    zy0, zx0 = max(0, cy - ch // 2), max(0, cx - cw // 2)
    zoom = res_d.copy()
    zoom[y0:y1, x0:x1] = cv2.resize(res_d[zy0:zy0 + ch, zx0:zx0 + cw], (x1 - x0, y1 - y0),
                                    interpolation=cv2.INTER_NEAREST)
    cols.append(("4. + Tầng 0 từ tranh (kết quả)", "Có vết nứt sơn trên mặt, ranh giới mờ hơn. Còn mở: nét mắt/mũi "
                 "tranh lẫn trong tầng 0 (hàng trên: phóng to x2 vùng mắt mũi), đường ngang trên mày", zoom, res_d))
    figure(cols, OUT / f"{stem}_2_fixes.png", crop,
           f"{stem}: xử lý phần 'mất' của similarity (hàng trên: chẩn đoán, hàng dưới: Poisson)")
    # ---------------- Hình 3: đảo vai, mặt bạn trùm kín mặt Mona Lisa ----------------
    skin = r06.hull_mask(B, shape)                      # mặt Mona Lisa (bao lồi landmark, chưa thu lề)
    M_cov = r06.fit_cover(A, B, shape, skin)
    A_cov = r06.apply(M_cov, A)
    hull_cov = r06.hull_mask(A_cov, shape)
    scale_cov = np.sqrt(abs(np.linalg.det(M_cov[:, :2])))
    over = 100 * np.count_nonzero(hull_cov & ~skin) / np.count_nonzero(hull_cov)
    pasted, res_c = place(face, painting, M_cov, hull_cov, box)
    _, res_cd = place(face, painting, M_cov, hull_cov, box, detail=True)
    top = overlay(pasted, th, hull=hull_cov, allowed=skin, mask=hull_cov)
    cnts, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(top, cnts, -1, (0, 255, 255), 2 * th)
    cols = [("Giao (kết quả hình 2)", "Mặt bạn nằm trong mặt tranh: phần ngoài mask vẫn là mặt nhân vật",
             overlay(res_d, th, mask=mask), res_d),
            ("Trùm kín (fit_cover)", f"Co giãn x{scale_cov:.2f} (similarity x{np.sqrt(s2):.2f}); "
             f"{over:.1f}% mặt bạn nằm NGOÀI mặt tranh (đỏ)", top, res_c),
            ("Trùm kín + tầng 0", "Như cột trước, thêm vết nứt sơn từ tranh", res_cd, res_cd)]
    figure(cols, OUT / f"{stem}_3_cover.png", crop,
           f"{stem}: mặt bạn trong mặt tranh / mặt tranh trong mặt bạn (vàng = mặt tranh, xanh = mask)")
    print(f"Đã lưu {OUT / f'{stem}_1_resize.png'}, {OUT / f'{stem}_2_fixes.png'}, {OUT / f'{stem}_3_cover.png'}")


if __name__ == "__main__":
    main()
