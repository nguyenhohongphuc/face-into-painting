"""Bước 1, phương án B: tách mặt bằng GrabCut (Chap10_11), có chế độ tô nét.

GrabCut cần một hình chữ nhật ban đầu: mọi thứ NGOÀI khung chắc chắn là nền,
bên trong thì "có thể là mặt". Thuật toán học mô hình màu (GMM) cho nền và tiền cảnh,
rồi cắt bằng graph cut, nên có xét quan hệ giữa các pixel lân cận.
Sau lần cắt đầu, người dùng tô thêm nét "chắc chắn nền" / "chắc chắn mặt"
rồi chạy lại với cv2.GC_INIT_WITH_MASK (đúng như bài báo gốc, Rother et al. 2004).

Chạy:  conda activate cv-btl
       python src/02_grabcut.py data/me/6.jpg                 # kéo chuột chọn khung, Enter để xác nhận
       python src/02_grabcut.py data/me/6.jpg 260 380 450 580 # hoặc đưa khung x y w h trực tiếp

Phím trong cửa sổ tô nét:
    b     : tô NỀN (đỏ), ví dụ tô lên tóc
    f     : tô MẶT (xanh lá), ví dụ tô lên chỗ mặt bị mất
    + / - : tăng / giảm cỡ cọ
    r     : chạy lại GrabCut với các nét đã tô
    z     : xóa hết nét, quay về kết quả ban đầu từ khung
    s     : lưu kết quả vào outputs/02_grabcut/
    q/Esc : thoát
Kết quả lưu ở outputs/02_grabcut/
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "02_grabcut"
OUT.mkdir(parents=True, exist_ok=True)

ITERS = 5          # số vòng lặp GrabCut
MAX_VIEW_H = 900   # chiều cao tối đa khi hiển thị (ảnh lớn hơn sẽ được thu nhỏ để vừa màn hình)
WIN = "GrabCut - b: nen, f: mat, r: chay lai, s: luu, q: thoat"

# Lớp nét tô dùng mã RIÊNG, không dùng thẳng nhãn GrabCut:
# cv2.GC_BGD == 0, trùng với "chưa tô" nên sẽ tô đỏ cả ảnh.
STROKE_NONE, STROKE_BG, STROKE_FG = 0, 1, 2
STROKE_TO_GC = {STROKE_BG: cv2.GC_BGD, STROKE_FG: cv2.GC_FGD}
STROKE_COLOR = {STROKE_BG: (0, 0, 255), STROKE_FG: (0, 255, 0)}  # BGR: đỏ = nền, xanh lá = mặt


def run_grabcut(img, gc, bgd, fgd, mode, rect=None):
    """Chạy GrabCut, cập nhật gc / bgd / fgd tại chỗ."""
    cv2.grabCut(img, gc, rect, bgd, fgd, ITERS, mode)


def to_binary(gc: np.ndarray) -> np.ndarray:
    """4 nhãn của GrabCut -> mask nhị phân 0/255 (255 = mặt)."""
    fg = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    return fg.astype(np.uint8) * 255


def init_from_rect(img, rect):
    gc = np.zeros(img.shape[:2], np.uint8)
    bgd = np.zeros((1, 65), np.float64)  # bộ nhớ nội bộ của GMM nền
    fgd = np.zeros((1, 65), np.float64)  # bộ nhớ nội bộ của GMM tiền cảnh
    run_grabcut(img, gc, bgd, fgd, cv2.GC_INIT_WITH_RECT, rect)
    return gc, bgd, fgd


def render(img, mask, strokes, rect, scale, brush, label, msg=""):
    """Ảnh hiển thị: nền bị làm tối, nét tô đè lên, khung xanh dương, dòng trạng thái."""
    vis = img.copy()
    bg = mask == 0
    vis[bg] = (vis[bg] * 0.3).astype(np.uint8)
    for lab, color in STROKE_COLOR.items():
        vis[strokes == lab] = color
    x, y, w, h = rect
    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 2)
    vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    name = "NEN" if label == STROKE_BG else "MAT"
    cv2.putText(vis, f"to: {name} | co: {brush}px", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, STROKE_COLOR[label], 2)
    if msg:  # thông báo tạm thời (đã lưu, đang chạy...) hiện ngay trong cửa sổ
        cv2.putText(vis, msg, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return vis


def save(stem, img, mask, strokes, rect):
    x, y, w, h = rect
    vis = img.copy()
    for lab, color in STROKE_COLOR.items():
        vis[strokes == lab] = color
    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 3)
    cv2.imwrite(str(OUT / f"{stem}_input.png"), vis)          # khung + nét đã tô
    cv2.imwrite(str(OUT / f"{stem}_mask.png"), mask)
    cv2.imwrite(str(OUT / f"{stem}_fg_only.png"), cv2.bitwise_and(img, img, mask=mask))
    print(f"Đã lưu vào {OUT}  (rect = {rect})")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "me" / "6.jpg"
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"Không đọc được ảnh: {path}")
    scale = min(1.0, MAX_VIEW_H / img.shape[0])

    # 1. Khung ban đầu
    if len(sys.argv) >= 6:
        rect = tuple(int(v) for v in sys.argv[2:6])
    else:
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        r = cv2.selectROI("Chon khung quanh mat (Enter de xac nhan)", small, showCrosshair=False)
        cv2.destroyAllWindows()
        if r[2] == 0 or r[3] == 0:
            sys.exit("Chưa chọn khung.")
        rect = tuple(int(round(v / scale)) for v in r)
    print("rect (x, y, w, h) =", rect)

    # 2. Cắt lần đầu từ khung
    print("Đang chạy GrabCut từ khung...")
    gc, bgd, fgd = init_from_rect(img, rect)
    strokes = np.full(img.shape[:2], STROKE_NONE, np.uint8)  # STROKE_NONE / STROKE_BG / STROKE_FG
    state = {"label": STROKE_BG, "brush": 10, "drawing": False}

    # 3. Tô nét bằng chuột (tọa độ trên ảnh hiển thị -> chia scale để về ảnh gốc)
    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            state["drawing"] = False
        if state["drawing"] and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
            p = (int(x / scale), int(y / scale))
            r = max(1, int(state["brush"] / scale))
            cv2.circle(strokes, p, r, int(state["label"]), -1)                 # mã nét (để hiển thị)
            cv2.circle(gc, p, r, int(STROKE_TO_GC[state["label"]]), -1)       # nhãn GrabCut

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    cv2.setMouseCallback(WIN, on_mouse)

    msg, msg_until = "", 0.0

    def flash(text, seconds=2.0):
        nonlocal msg, msg_until
        msg, msg_until = text, time.time() + seconds

    while True:
        mask = to_binary(gc)
        shown = msg if time.time() < msg_until else ""
        cv2.imshow(WIN, render(img, mask, strokes, rect, scale, state["brush"], state["label"], shown))
        key = cv2.waitKey(20) & 0xFF
        if key == ord("b"):
            state["label"] = STROKE_BG
        elif key == ord("f"):
            state["label"] = STROKE_FG
        elif key in (ord("+"), ord("=")):
            state["brush"] = min(60, state["brush"] + 2)
        elif key == ord("-"):
            state["brush"] = max(2, state["brush"] - 2)
        elif key == ord("r"):
            print("Đang chạy lại GrabCut với nét đã tô...")
            run_grabcut(img, gc, bgd, fgd, cv2.GC_INIT_WITH_MASK)
            flash("Da chay lai GrabCut")
        elif key == ord("z"):
            print("Xóa nét, chạy lại từ khung...")
            gc, bgd, fgd = init_from_rect(img, rect)
            strokes[:] = STROKE_NONE
            flash("Da xoa net")
        elif key == ord("s"):
            save(path.stem, img, to_binary(gc), strokes, rect)
            flash(f"DA LUU -> outputs/02_grabcut/{path.stem}_*.png ({time.strftime('%H:%M:%S')})", 3.0)
        elif key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:  # bấm nút X
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
