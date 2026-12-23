"""Poisson image editing tự cài (Chap05; Pérez, Gangnet & Blake 2003).

Tìm ảnh f trong vùng Ω (mask) sao cho:
  - gradient của f giống "trường hướng dẫn" v càng nhiều càng tốt
  - trên biên ∂Ω, f bằng đúng ảnh đích f* (tranh) -> màu ở viền tự khớp

Rời rạc hóa, với mỗi pixel p trong Ω và 4 láng giềng q:
    4·f_p − Σ_{q ∈ Ω} f_q  =  Σ_{q ∈ ∂Ω} f*_q  +  Σ_q v_pq
  normal: v_pq = g_p − g_q  nếu q ∈ Ω, 0 nếu q nằm ngoài Ω   (gradient của mặt g)
  mixed : v_pq = gradient nào có độ lớn lớn hơn giữa (g_p − g_q) và (f*_p − f*_q)

Đây là hệ phương trình tuyến tính thưa A·f = b (mỗi hàng chỉ có tối đa 5 số khác 0).
A giống nhau cho 3 kênh màu nên chỉ phân rã (LU) một lần rồi giải 3 lần.
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized

# 4 láng giềng: (dy, dx)
NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def poisson_blend(src, dst, mask, mode="normal", verbose=True):
    """src: ảnh có mặt (cùng kích thước, cùng vị trí với dst). dst: tranh. mask: uint8, >0 = Ω.
    Trả về ảnh uint8 cùng kích thước dst."""
    assert src.shape == dst.shape and mask.shape == dst.shape[:2]
    t0 = time.time()

    # Chỉ làm việc trên hộp bao của mask, nới thêm 1 pixel để mọi láng giềng đều tồn tại
    ys, xs = np.nonzero(mask)
    y0, y1 = max(ys.min() - 1, 0), min(ys.max() + 2, dst.shape[0])
    x0, x1 = max(xs.min() - 1, 0), min(xs.max() + 2, dst.shape[1])
    m = mask[y0:y1, x0:x1] > 0
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False  # pixel sát mép vùng cắt coi là biên
    g = src[y0:y1, x0:x1].astype(np.float64)
    f_star = dst[y0:y1, x0:x1].astype(np.float64)
    H, W = m.shape

    # Đánh số các ẩn: idx[y, x] = số thứ tự của pixel trong Ω, -1 nếu ngoài Ω
    idx = -np.ones((H, W), np.int64)
    py, px = np.nonzero(m)
    n = len(py)
    idx[py, px] = np.arange(n)

    rows, cols, vals = [np.arange(n)], [np.arange(n)], [np.full(n, 4.0)]  # đường chéo = 4
    b = np.zeros((n, 3))
    for dy, dx in NEIGHBORS:
        qy, qx = py + dy, px + dx
        q_in = m[qy, qx]

        # Láng giềng nằm trong Ω -> hệ số −1 trong ma trận
        rows.append(np.nonzero(q_in)[0])
        cols.append(idx[qy[q_in], qx[q_in]])
        vals.append(np.full(q_in.sum(), -1.0))

        # Láng giềng nằm trên biên -> giá trị tranh đã biết, chuyển sang vế phải
        b[~q_in] += f_star[qy[~q_in], qx[~q_in]]

        # Trường hướng dẫn v_pq. Chỉ lấy gradient của mặt khi CẢ p và q nằm trong Ω:
        # src là ảnh đã dán sẵn, nên cặp vắt qua viền mang "bước nhảy mặt|tranh" -> phải bỏ.
        v = g[py, px] - g[qy, qx]
        v[~q_in] = 0.0
        if mode == "mixed":
            v_dst = f_star[py, px] - f_star[qy, qx]
            use_dst = np.abs(v_dst) > np.abs(v)  # so từng kênh
            v = np.where(use_dst, v_dst, v)
        b += v

    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    solve = factorized(A)  # phân rã LU một lần
    out = dst.copy()
    region = out[y0:y1, x0:x1]
    for c in range(3):
        f = solve(b[:, c])
        region[py, px, c] = np.clip(f, 0, 255).astype(np.uint8)
    if verbose:
        print(f"  Poisson {mode}: {n} ẩn số, {time.time() - t0:.1f} s")
    return out
