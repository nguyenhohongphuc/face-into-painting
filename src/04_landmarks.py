"""Công cụ đặt landmark bằng tay (Chap04: điểm tương ứng do người dùng cung cấp).

Click lần lượt các điểm theo danh sách trong data/landmarks/points.txt.
Điểm thứ i trên mọi ảnh phải là CÙNG MỘT bộ phận -> dùng chung một danh sách cho mọi ảnh.

Chạy:  conda activate cv-btl
       python src/04_landmarks.py data/me/7.jpg
       python src/04_landmarks.py data/paintings/mona_lisa.jpg
Nếu đã có file điểm của ảnh đó, công cụ mở lại để sửa tiếp.

Chuột trái:
    click chỗ trống     : đặt điểm tiếp theo trong danh sách
    kéo một điểm đã đặt : di chuyển điểm đó
Phím:
    u     : xóa điểm vừa đặt (undo)
    h     : bật / tắt bao lồi của các điểm (xem trước mask)
    n     : bật / tắt số thứ tự cạnh điểm
    s     : lưu
    q/Esc : thoát (nhắc nếu chưa lưu)
Góc trên phải có KÍNH LÚP phóng to quanh con trỏ để đặt điểm chính xác.

Lưu:  data/landmarks/<tên ảnh>.json        (tọa độ trên ảnh GỐC, không phải ảnh hiển thị)
      outputs/04_landmarks/<tên ảnh>.png    (ảnh minh họa có điểm, để đưa vào báo cáo)
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LM_DIR = ROOT / "data" / "landmarks"
OUT = ROOT / "outputs" / "04_landmarks"
NAMES_FILE = LM_DIR / "points.txt"

MAX_VIEW_H = 900     # ảnh lớn hơn sẽ được thu nhỏ khi hiển thị
GRAB_RADIUS = 10     # bán kính (px trên màn hình) để "bắt" một điểm đã đặt khi kéo
LOUPE_SRC = 40       # kính lúp: lấy vùng (2*LOUPE_SRC) px trên ảnh GỐC quanh con trỏ
LOUPE_SIZE = 240     # ... và phóng lên thành ô vuông cỡ này trên màn hình
WIN = "Landmark - click: dat diem, keo: sua, u: undo, h: bao loi, s: luu, q: thoat"


def load_names():
    lines = NAMES_FILE.read_text(encoding="utf-8").splitlines()
    names = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    if len(set(names)) != len(names):
        sys.exit(f"Có tên điểm bị trùng trong {NAMES_FILE}")
    return names


# Kiểm tra thứ tự: (a, b, trục) nghĩa là a phải nằm bên TRÁI b (trục x) hoặc PHÍA TRÊN b (trục y).
# Bắt lỗi click nhầm thứ tự (ví dụ đảo khóe miệng trái/phải). Tên không có trong points.txt thì bỏ qua.
ORDER_RULES = [
    ("may_trai_ngoai", "may_trai_giua", "x"), ("may_trai_giua", "may_trai_trong", "x"),
    ("may_trai_trong", "may_phai_trong", "x"), ("may_phai_trong", "may_phai_giua", "x"),
    ("may_phai_giua", "may_phai_ngoai", "x"),
    ("mat_trai_ngoai", "mat_trai_trong", "x"), ("mat_trai_tren", "mat_trai_duoi", "y"),
    ("mat_trai_trong", "mat_phai_trong", "x"), ("mat_phai_trong", "mat_phai_ngoai", "x"),
    ("mat_phai_tren", "mat_phai_duoi", "y"),
    ("mat_trai_trong", "mui_song", "x"), ("mui_song", "mat_phai_trong", "x"), ("mui_song", "mui_dau", "y"),
    ("mui_canh_trai", "mui_canh_phai", "x"),
    ("mieng_trai", "mieng_tren", "x"), ("mieng_tren", "mieng_phai", "x"),
    ("mieng_trai", "mieng_phai", "x"), ("mieng_tren", "mieng_duoi", "y"),
    ("mui_dau", "mieng_tren", "y"), ("mieng_duoi", "ham_05", "y"),
]


def check_order(pts, names):
    """Trả về danh sách lỗi thứ tự (chuỗi), rỗng nếu ổn."""
    P = dict(zip(names, pts))
    errs = []
    for a, b, ax in ORDER_RULES:
        if a in P and b in P:
            i = 0 if ax == "x" else 1
            if not P[a][i] < P[b][i]:
                rel = "TRAI" if ax == "x" else "TREN"
                errs.append(f"#{names.index(a) + 1} {a} phai o {rel} #{names.index(b) + 1} {b}")
    return errs


def json_path(img_path):
    return LM_DIR / f"{Path(img_path).stem}.json"


def load_points(img_path, names):
    p = json_path(img_path)
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    if data["names"] != names[:len(data["names"])]:
        print(f"CẢNH BÁO: danh sách điểm trong {p.name} khác points.txt hiện tại. Bắt đầu lại từ đầu.")
        return []
    return [list(map(float, pt)) for pt in data["points"]]


def draw_points(img, pts, names, scale, show_hull, show_num, thick=1):
    """Vẽ điểm (+ bao lồi) lên ảnh đã thu nhỏ theo scale. Điểm là tọa độ ảnh gốc."""
    sp = [(int(round(x * scale)), int(round(y * scale))) for x, y in pts]
    if show_hull and len(sp) >= 3:
        hull = cv2.convexHull(np.array(sp, np.int32))
        cv2.polylines(img, [hull], True, (255, 200, 0), thick)
    for i, (x, y) in enumerate(sp):
        cv2.circle(img, (x, y), 3 + thick, (0, 0, 255), -1)
        cv2.circle(img, (x, y), 3 + thick, (255, 255, 255), 1)
        if show_num:
            cv2.putText(img, str(i + 1), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4 * thick, (0, 255, 255), thick)
    return img


def render(base_small, img, pts, names, scale, cursor, show_hull, show_num, msg):
    vis = draw_points(base_small.copy(), pts, names, scale, show_hull, show_num)
    H, W = vis.shape[:2]

    # dòng trạng thái: điểm tiếp theo cần click
    if len(pts) < len(names):
        status = f"[{len(pts) + 1}/{len(names)}] tiep theo: {names[len(pts)]}"
        color = (0, 255, 255)
    else:
        status = f"Du {len(names)} diem. Keo de sua, s de luu."
        color = (0, 255, 0)
    cv2.rectangle(vis, (0, 0), (W, 30), (0, 0, 0), -1)
    cv2.putText(vis, status, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if msg:
        cv2.rectangle(vis, (0, 30), (W, 56), (0, 0, 0), -1)
        cv2.putText(vis, msg, (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    # kính lúp: cắt quanh con trỏ trên ảnh GỐC (độ phân giải đầy đủ) rồi phóng to
    if cursor is not None:
        cx, cy = int(cursor[0] / scale), int(cursor[1] / scale)
        r = LOUPE_SRC
        pad = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        crop = pad[cy:cy + 2 * r, cx:cx + 2 * r].copy()
        z = LOUPE_SIZE / (2 * r)
        loupe = cv2.resize(crop, (LOUPE_SIZE, LOUPE_SIZE), interpolation=cv2.INTER_NEAREST)
        for x, y in pts:  # điểm đã đặt nằm trong vùng kính lúp
            lx, ly = int((x - cx + r) * z), int((y - cy + r) * z)
            if 0 <= lx < LOUPE_SIZE and 0 <= ly < LOUPE_SIZE:
                cv2.circle(loupe, (lx, ly), 5, (0, 0, 255), 2)
        c = LOUPE_SIZE // 2
        cv2.line(loupe, (c, 0), (c, LOUPE_SIZE), (0, 255, 0), 1)
        cv2.line(loupe, (0, c), (LOUPE_SIZE, c), (0, 255, 0), 1)
        cv2.rectangle(loupe, (0, 0), (LOUPE_SIZE - 1, LOUPE_SIZE - 1), (255, 255, 255), 1)
        if LOUPE_SIZE + 60 < H and LOUPE_SIZE < W:
            vis[60:60 + LOUPE_SIZE, W - LOUPE_SIZE:W] = loupe
    return vis


def save(img_path, img, pts, names):
    LM_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"image": Path(img_path).as_posix(), "size": [img.shape[1], img.shape[0]],
            "names": names[:len(pts)], "points": [[round(x, 1), round(y, 1)] for x, y in pts]}
    json_path(img_path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    thick = max(1, img.shape[0] // 600)  # ảnh minh họa ở độ phân giải gốc: nét to theo cỡ ảnh
    fig = draw_points(img.copy(), pts, names, 1.0, True, True, thick)
    cv2.imwrite(str(OUT / f"{Path(img_path).stem}.png"), fig)
    print(f"Đã lưu {len(pts)}/{len(names)} điểm -> {json_path(img_path)}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    img_path = Path(sys.argv[1])
    img = cv2.imread(str(img_path))
    if img is None:
        sys.exit(f"Không đọc được ảnh: {img_path}")
    names = load_names()
    pts = load_points(img_path, names)
    print(f"{len(names)} điểm trong danh sách, đã có {len(pts)} điểm.")

    scale = min(1.0, MAX_VIEW_H / img.shape[0])
    base_small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    st = {"cursor": None, "drag": None, "hull": True, "num": True, "dirty": False,
          "msg": "", "msg_until": 0.0}

    def flash(text, sec=2.5):
        st["msg"], st["msg_until"] = text, time.time() + sec

    def on_mouse(event, x, y, flags, _):
        st["cursor"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            # gần một điểm đã đặt -> bắt đầu kéo điểm đó; không thì đặt điểm mới
            d = [np.hypot(px * scale - x, py * scale - y) for px, py in pts]
            if d and min(d) <= GRAB_RADIUS:
                st["drag"] = int(np.argmin(d))
            elif len(pts) < len(names):
                pts.append([x / scale, y / scale])
                st["dirty"] = True
            else:
                flash("Da du diem. Keo diem cu de sua, hoac them ten vao points.txt")
        elif event == cv2.EVENT_MOUSEMOVE and st["drag"] is not None:
            pts[st["drag"]] = [x / scale, y / scale]
            st["dirty"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            st["drag"] = None

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        msg = st["msg"] if time.time() < st["msg_until"] else ""
        cv2.imshow(WIN, render(base_small, img, pts, names, scale, st["cursor"], st["hull"], st["num"], msg))
        key = cv2.waitKey(20) & 0xFF
        if key == ord("u") and pts:
            pts.pop()
            st["dirty"] = True
        elif key == ord("h"):
            st["hull"] = not st["hull"]
        elif key == ord("n"):
            st["num"] = not st["num"]
        elif key == ord("s"):
            save(img_path, img, pts, names)
            st["dirty"] = False
            errs = check_order(pts, names)
            if errs:
                print("CẢNH BÁO thứ tự điểm (đã lưu, nhưng nên sửa):")
                for e in errs:
                    print("   ", e)
                flash(f"DA LUU nhung {len(errs)} loi thu tu: {errs[0]}", 6)
            else:
                flash(f"DA LUU {len(pts)}/{len(names)} diem, thu tu OK ({time.strftime('%H:%M:%S')})")
        elif key in (ord("q"), 27):
            if st["dirty"]:
                flash("Chua luu! Bam s de luu, hoac q lan nua de thoat khong luu", 3)
                st["dirty"] = False  # bấm q lần nữa sẽ thoát
                continue
            break
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
