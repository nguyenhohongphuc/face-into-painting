"""Bước 2-5: cắt mặt theo hình chữ nhật bao, resize, dán vào tranh,
chỉnh màu (3 phiên bản), rồi xóa ranh giới bằng pyramid blending.

Đầu vào: ảnh của bạn + mask đã lưu từ 02_grabcut.py (outputs/02_grabcut/<tên>_mask.png).

Chạy:  conda activate cv-btl
       python src/03_paste.py data/me/6.jpg data/paintings/mona_lisa.jpg                 # kéo khung vùng mặt trong tranh
       python src/03_paste.py data/me/6.jpg data/paintings/mona_lisa.jpg 690 450 420 560 # hoặc đưa khung x y w h
Kết quả lưu ở outputs/03_paste/
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "03_paste"
OUT.mkdir(parents=True, exist_ok=True)
MAX_VIEW_H = 900


def crop_by_mask(img, mask):
    """Cắt ảnh và mask theo hình chữ nhật bao của vùng trắng trong mask."""
    x, y, w, h = cv2.boundingRect(mask)
    return img[y:y + h, x:x + w], mask[y:y + h, x:x + w]


def paste(painting, face, face_mask, rect):
    """Resize mặt + mask cho bằng khung rect của tranh, rồi thay pixel trong mask."""
    x, y, w, h = rect
    face_r = cv2.resize(face, (w, h), interpolation=cv2.INTER_LINEAR)
    mask_r = cv2.resize(face_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    out = painting.copy()
    roi = out[y:y + h, x:x + w]
    roi[mask_r > 0] = face_r[mask_r > 0]
    return out, face_r, mask_r


# ---------------------------------------------------------------------------
# Bước 5: xóa ranh giới bằng pyramid blending (Chap05, Burt & Adelson 1983)
# ---------------------------------------------------------------------------
LEVELS = 5                   # số tầng pyramid dùng cho ảnh 05_final
LEVELS_COMPARE = (2, 4, 6)   # các số tầng để so sánh trong 05_compare


def gaussian_pyramid(img, n):
    """G[0] = ảnh gốc, G[i+1] = pyrDown(G[i]) (Gaussian blur rồi lấy mẫu 1/2)."""
    G = [img]
    for _ in range(n):
        G.append(cv2.pyrDown(G[-1]))
    return G


def laplacian_pyramid(img, n):
    """L[i] = G[i] - pyrUp(G[i+1]): phần chi tiết (tần số cao) của tầng i.
    Tầng cuối L[n] = G[n]: phần tần số thấp nhất."""
    G = gaussian_pyramid(img, n)
    L = []
    for i in range(n):
        h, w = G[i].shape[:2]
        L.append(G[i] - cv2.pyrUp(G[i + 1], dstsize=(w, h)))
    L.append(G[n])
    return L


def collapse(L):
    """Ghép ngược pyramid Laplacian thành ảnh: đi từ tầng thô nhất lên."""
    out = L[-1]
    for lap in reversed(L[:-1]):
        h, w = lap.shape[:2]
        out = cv2.pyrUp(out, dstsize=(w, h)) + lap
    return out


def pyramid_blend(A, B, mask, n):
    """Trộn A (có mặt) và B (tranh gốc) theo mask, riêng cho từng dải tần số.

    Mỗi tầng i:  LS[i] = GM[i] * LA[i] + (1 - GM[i]) * LB[i]
      GM[i] = mask đã làm mờ dần theo tầng -> tầng càng thô, vùng chuyển tiếp càng rộng.
    Trả về (ảnh đã trộn uint8, GM, LS) để lưu hình minh họa.
    """
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    M = cv2.merge([mask.astype(np.float32) / 255.0] * 3)
    LA, LB, GM = laplacian_pyramid(A, n), laplacian_pyramid(B, n), gaussian_pyramid(M, n)
    LS = [gm * la + (1 - gm) * lb for la, lb, gm in zip(LA, LB, GM)]
    out = np.clip(collapse(LS), 0, 255).astype(np.uint8)
    return out, GM, LS


def blend_region(colored, painting, full_mask, rect, n):
    """Chỉ chạy pyramid trên vùng quanh khung mặt (nhanh hơn chạy cả bức tranh 1920x2861)."""
    x, y, w, h = rect
    pad = 2 ** (n + 1)  # đủ rộng để vùng chuyển tiếp ở tầng thô nhất không chạm mép vùng cắt
    y0, y1 = max(0, y - pad), min(painting.shape[0], y + h + pad)
    x0, x1 = max(0, x - pad), min(painting.shape[1], x + w + pad)
    blended, GM, LS = pyramid_blend(colored[y0:y1, x0:x1], painting[y0:y1, x0:x1],
                                    full_mask[y0:y1, x0:x1], n)
    out = painting.copy()
    out[y0:y1, x0:x1] = blended
    return out, GM, LS


# ---------------------------------------------------------------------------
# Bước 6: Poisson blending (Chap05, Pérez et al. 2003) để so sánh với pyramid
# ---------------------------------------------------------------------------
# Dùng bản TỰ CÀI trong src/poisson.py (để hiểu thuật toán). Lưu ý: cv2.seamlessClone của
# OpenCV 5.1.0 GHI ĐÈ lên mask đầu vào; gọi lại với cùng mask thì gần như trả về nguyên tranh.
# Nếu dùng hàm này thì truyền mask.copy() (đã kiểm tra ngày 23/12).
from poisson import poisson_blend

ERODE_SIZES = (0, 21, 41, 61)  # kích thước kernel erosion (pixel, trên tranh) cho bước 7
FINAL_ERODE = 21               # erosion đã chọn, dùng cho bước 8
DETAIL_LEVELS = (1, 2)         # bước 8: số tầng chi tiết lấy từ tranh (1 = tầng 0, 2 = tầng 0+1)


def highpass(img, n):
    """Tổng các tầng Laplacian 0..n-1 = ảnh − (tầng Gaussian thứ n phóng ngược về kích thước gốc).
    n = 1: chỉ chi tiết mảnh nhất (vết nứt sơn). n = 2: thêm chi tiết cỡ vừa."""
    img = img.astype(np.float32)
    G = gaussian_pyramid(img, n)
    low = G[n]
    for i in range(n - 1, -1, -1):
        h, w = G[i].shape[:2]
        low = cv2.pyrUp(low, dstsize=(w, h))
    return img - low


def highpass_masked(img, mask, n):
    """Như highpass, nhưng phần tần số thấp chỉ tính từ các pixel TRONG mask (normalized convolution):
    low = up(down(ảnh·m)) / up(down(m)). Pixel ngoài mask (tranh, nền đen của GrabCut) không lọt vào,
    nên tầng 0 của mặt không chứa bước nhảy mặt/tranh ở viền."""
    img = img.astype(np.float32)
    m = (mask > 0).astype(np.float32)
    num, den = [img * m[..., None]], [m]
    for _ in range(n):
        num.append(cv2.pyrDown(num[-1]))
        den.append(cv2.pyrDown(den[-1]))
    lo_num, lo_den = num[n], den[n]
    for i in range(n - 1, -1, -1):
        h, w = num[i].shape[:2]
        lo_num, lo_den = cv2.pyrUp(lo_num, dstsize=(w, h)), cv2.pyrUp(lo_den, dstsize=(w, h))
    low = lo_num / np.maximum(lo_den, 1e-6)[..., None]
    low[lo_den < 1e-3] = img[lo_den < 1e-3]
    return img - low


def transfer_detail(face_img, painting, region, n, mask=None):
    """mặt − chi_tiết(mặt) + chi_tiết(tranh), chỉ tính trong vùng region = (y0, y1, x0, x1).
    mask: vùng có mặt thật. Nếu có, chi tiết của mặt chỉ tính từ pixel trong mask (xem highpass_masked).
    Không có mask mà face_img là ảnh đã dán cứng -> tầng 0 bắt cả bước nhảy ở viền, Poisson lan
    độ lệch đó vào cả mặt (mặt mất màu vàng). Trả về float32 (không cắt về 0..255)."""
    y0, y1, x0, x1 = region
    out = face_img.astype(np.float32)
    f, p = face_img[y0:y1, x0:x1], painting[y0:y1, x0:x1]
    hf = highpass(f, n) if mask is None else highpass_masked(f, mask[y0:y1, x0:x1], n)
    out[y0:y1, x0:x1] = f.astype(np.float32) - hf + highpass(p, n)
    return out


def pyramid_figure(GM, LS, panel_h=260):
    """Hàng trên: mask Gaussian từng tầng. Hàng dưới: Laplacian đã trộn từng tầng
    (chi tiết hiển thị quanh mức xám 128, phóng đại x3 cho dễ thấy; tầng cuối là ảnh thô)."""
    def fit(im):
        s = panel_h / im.shape[0]
        return cv2.resize(im, (max(1, int(im.shape[1] * s)), panel_h), interpolation=cv2.INTER_NEAREST)

    top = [fit((g * 255).astype(np.uint8)) for g in GM]
    bottom = [fit(np.clip(l * 3 + 128, 0, 255).astype(np.uint8)) for l in LS[:-1]]
    bottom.append(fit(np.clip(LS[-1], 0, 255).astype(np.uint8)))
    return np.vstack([np.hstack(top), np.hstack(bottom)])


# Ba phiên bản chỉnh màu, cùng làm trong Lab để mỗi bước chỉ khác đúng MỘT yếu tố:
#   mean_L   : chỉ khớp trung bình kênh L (độ sáng)                     -> giống bản Y trước đó
#   mean_lab : khớp trung bình cả L, a, b (thêm sắc màu)
#   reinhard : khớp trung bình + độ lệch chuẩn cả L, a, b (thêm độ tương phản), Reinhard et al. 2001
COLOR_MODES = ("mean_L", "mean_lab", "reinhard")
FINAL_MODE = "mean_lab"  # phiên bản dùng tiếp cho bước 5 (mean_lab ~ reinhard trên ảnh 6, chọn bản đơn giản hơn)


def to_lab(bgr):
    """uint8 BGR -> float32 Lab (L: 0..100, a, b: khoảng -127..127), không làm tròn số."""
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def from_lab(lab):
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return np.clip(bgr * 255.0, 0, 255).astype(np.uint8)  # tránh tràn ngoài [0, 255]


def match_color(face_r, painting, mask_r, rect, mode=FINAL_MODE):
    """Bước 4: chỉnh màu mặt cho hợp tranh (Chap02, point processing).

    So sánh hai vùng có cùng hình dạng (mask_r):
      - mặt của bạn (face_r)
      - vùng tranh sắp bị thay (cùng khung rect, cùng mask) = phần mặt Mona Lisa bị che
    Mỗi kênh:  mới = (cũ - mean_mặt) * k + mean_tranh,   k = std_tranh / std_mặt  (reinhard)
                                                         k = 1                   (mean_*)
    Trả về face_r đã chỉnh; main() sẽ dán lại bằng mặt này.
    """
    x, y, w, h = rect
    face_lab = to_lab(face_r)
    paint_lab = to_lab(painting[y:y + h, x:x + w])

    channels = [0] if mode == "mean_L" else [0, 1, 2]
    for c in channels:
        m_f, s_f = (v.item() for v in cv2.meanStdDev(face_lab[..., c], mask=mask_r))   # chỉ pixel trong mask
        m_p, s_p = (v.item() for v in cv2.meanStdDev(paint_lab[..., c], mask=mask_r))
        k = s_p / max(s_f, 1e-6) if mode == "reinhard" else 1.0
        face_lab[..., c] = (face_lab[..., c] - m_f) * k + m_p
        print(f"  [{mode:8s}] kênh {'Lab'[c]}: mặt mean={m_f:6.1f} std={s_f:5.1f} | "
              f"tranh mean={m_p:6.1f} std={s_p:5.1f} | k={k:.2f}")
    return from_lab(face_lab)


def label_panel(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return out


def select_rect(painting):
    scale = min(1.0, MAX_VIEW_H / painting.shape[0])
    small = cv2.resize(painting, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    r = cv2.selectROI("Chon vung mat trong tranh (Enter de xac nhan)", small, showCrosshair=False)
    cv2.destroyAllWindows()
    if r[2] == 0 or r[3] == 0:
        sys.exit("Chưa chọn khung.")
    return tuple(int(round(v / scale)) for v in r)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    face_path, paint_path = Path(sys.argv[1]), Path(sys.argv[2])
    mask_path = ROOT / "outputs" / "02_grabcut" / f"{face_path.stem}_mask.png"

    img = cv2.imread(str(face_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    painting = cv2.imread(str(paint_path))
    for name, v in [(face_path, img), (mask_path, mask), (paint_path, painting)]:
        if v is None:
            sys.exit(f"Không đọc được: {name}")

    rect = tuple(int(v) for v in sys.argv[3:7]) if len(sys.argv) >= 7 else select_rect(painting)
    print("rect trong tranh (x, y, w, h) =", rect)

    face, face_mask = crop_by_mask(img, mask)
    pasted, face_r, mask_r = paste(painting, face, face_mask, rect)

    tag = f"{face_path.stem}_{paint_path.stem}"
    cv2.imwrite(str(OUT / f"{tag}_01_face_crop.png"), face)
    cv2.imwrite(str(OUT / f"{tag}_02_mask_crop.png"), face_mask)
    cv2.imwrite(str(OUT / f"{tag}_03_pasted.png"), pasted)

    # Bước 4: chạy cả ba phiên bản chỉnh màu, lưu riêng + một ảnh so sánh cạnh nhau
    x, y, w, h = rect
    pad = int(0.15 * max(w, h))  # cắt rộng hơn khung một chút để thấy cả viền
    y0, y1 = max(0, y - pad), min(painting.shape[0], y + h + pad)
    x0, x1 = max(0, x - pad), min(painting.shape[1], x + w + pad)
    panels = [label_panel(pasted[y0:y1, x0:x1], "03 dan thang")]
    results = {}
    for mode in COLOR_MODES:
        face_c = match_color(face_r, painting, mask_r, rect, mode)
        colored, _, _ = paste(painting, face_c, mask_r, rect)
        results[mode] = colored
        cv2.imwrite(str(OUT / f"{tag}_04_color_{mode}.png"), colored)
        panels.append(label_panel(colored[y0:y1, x0:x1], f"04 {mode}"))
    cv2.imwrite(str(OUT / f"{tag}_04_compare.png"), np.hstack(panels))

    # Bước 5: pyramid blending. Mask đặt vào đúng vị trí khung trong tranh.
    full_mask = np.zeros(painting.shape[:2], np.uint8)
    full_mask[y:y + h, x:x + w] = mask_r
    colored = results[FINAL_MODE]

    panels = [label_panel(colored[y0:y1, x0:x1], f"dan cung ({FINAL_MODE})")]
    for n in LEVELS_COMPARE:
        out, _, _ = blend_region(colored, painting, full_mask, rect, n)
        panels.append(label_panel(out[y0:y1, x0:x1], f"pyramid {n} tang"))
    cv2.imwrite(str(OUT / f"{tag}_05_compare.png"), np.hstack(panels))

    final, GM, LS = blend_region(colored, painting, full_mask, rect, LEVELS)
    cv2.imwrite(str(OUT / f"{tag}_05_pyramid_levels.png"), pyramid_figure(GM, LS))
    cv2.imwrite(str(OUT / f"{tag}_05_final.png"), final)

    # Bước 6: Poisson, có / không chỉnh màu trước, và hai chế độ NORMAL / MIXED
    variants = [
        ("poisson normal, ko chinh mau", pasted, "normal", "normal_raw"),
        (f"poisson normal + {FINAL_MODE}", colored, "normal", "normal_color"),
        (f"poisson mixed + {FINAL_MODE}", colored, "mixed", "mixed_color"),
    ]
    panels = [label_panel(final[y0:y1, x0:x1], f"pyramid {LEVELS} tang")]
    for text, src, mode, name in variants:
        out = poisson_blend(src, painting, full_mask, mode)
        cv2.imwrite(str(OUT / f"{tag}_06_poisson_{name}.png"), out)
        panels.append(label_panel(out[y0:y1, x0:x1], text))
    cv2.imwrite(str(OUT / f"{tag}_06_compare.png"), np.hstack(panels))

    # Bước 7: thu mask vào trong bằng erosion (Chap06_07) rồi chạy lại Poisson normal.
    # Giả thuyết: má bị nhuộm nâu vì viền mask chạm tóc Mona Lisa -> thu viền vào trong thì hết.
    panels = []
    for k in ERODE_SIZES:
        m_k = full_mask if k == 0 else cv2.erode(
            full_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        out = poisson_blend(pasted, painting, m_k, "normal")
        vis = out[y0:y1, x0:x1].copy()
        # vẽ viền mask (xanh lá) để thấy viền đang nằm trên phần nào của tranh
        cnts, _ = cv2.findContours(m_k[y0:y1, x0:x1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
        cv2.imwrite(str(OUT / f"{tag}_07_erode_k{k}.png"), out)
        panels.append(label_panel(vis, f"erode {k}px + poisson"))
    cv2.imwrite(str(OUT / f"{tag}_07_erode_compare.png"), np.hstack(panels))

    # Bước 8: lấy chi tiết mảnh (vết nứt sơn) từ tranh, phần còn lại từ mặt mình, rồi Poisson normal
    # với mask đã erode FINAL_ERODE px.
    m_e = cv2.erode(full_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (FINAL_ERODE, FINAL_ERODE)))
    region = (y0, y1, x0, x1)
    variants = [("poisson (ko chi tiet tranh)", pasted, "none")]
    variants += [("+ tang " + "+".join(map(str, range(n))) + " tu tranh",
                  transfer_detail(pasted, painting, region, n, mask=full_mask), f"L{n}")
                 for n in DETAIL_LEVELS]
    panels, zooms = [], []
    zy, zx, zs = y + h // 4, x + w // 4, min(w, h) // 2  # ô phóng to: phần giữa mặt (mắt, mũi)
    for text, src, name in variants:
        out = poisson_blend(src, painting, m_e, "normal")
        cv2.imwrite(str(OUT / f"{tag}_08_detail_{name}.png"), out)
        panels.append(label_panel(out[y0:y1, x0:x1], text))
        zoom = cv2.resize(out[zy:zy + zs, zx:zx + zs], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        zooms.append(label_panel(zoom, f"zoom x2: {text}"))
    cv2.imwrite(str(OUT / f"{tag}_08_detail_compare.png"), np.hstack(panels))
    cv2.imwrite(str(OUT / f"{tag}_08_detail_zoom.png"), np.hstack(zooms))
    print(f"Đã lưu vào {OUT}")


if __name__ == "__main__":
    main()
