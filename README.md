# Ghép khuôn mặt vào tranh chân dung nổi tiếng (CO3057, HK261)

Pipeline thị giác máy tính cổ điển, tự cài từng bước, không dùng deep learning:
landmark đặt tay → similarity bình phương tối thiểu → mask = bao lồi mặt ∩ vùng da của tranh →
tối ưu vị trí → chuyển tầng 0 Laplacian từ tranh → Poisson normal (tự cài).

Báo cáo: `report/main.pdf`. Nhật ký kỹ thuật: `docs/ky-thuat.md`.

## Cài đặt
```
conda create -n cv-btl python=3.12
conda activate cv-btl
pip install -r requirements.txt
```
Trên Windows PowerShell nên đặt `$env:PYTHONIOENCODING='utf-8'` để in được tiếng Việt.

## Chạy
```
# đặt landmark (31 điểm, danh sách trong data/landmarks/points.txt)
python src/04_landmarks.py data/paintings/mona_lisa.jpg

# pipeline cuối
python src/08_final.py data/me/Duy1.jpg data/paintings/mona_lisa.jpg
python src/08_final.py --all            # mọi cặp đã có landmark -> outputs/08_final/

# hình cho báo cáo + biên dịch
python src/07_steps.py data/me/Duy1.jpg data/paintings/mona_lisa.jpg --fit-drop may_ --margin 0
python report/make_figures.py
cd report && xelatex main.tex && xelatex main.tex
```

## Cấu trúc
| File | Nội dung |
|---|---|
| `src/01_skin_segment.py`, `src/02_grabcut.py` | Vòng 1: mask bằng màu da / GrabCut (đã loại) |
| `src/03_paste.py` | Dán, chỉnh màu, pyramid blending, Poisson, erosion, tầng 0 |
| `src/04_landmarks.py` | Công cụ đặt landmark bằng tay |
| `src/05_warp.py` | Lưới tam giác Delaunay + affine từng tam giác |
| `src/06_rigid.py` | Similarity / affine / fit_inside, vùng cho phép, tối ưu vị trí (thí nghiệm) |
| `src/07_steps.py` | Hình từng bước cho báo cáo |
| `src/08_final.py` | **Pipeline cuối** với cấu hình đã chọn |
| `src/poisson.py` | Poisson image editing tự cài (để hiểu thuật toán; `cv2.seamlessClone` của OpenCV 5.1.0 ghi đè mask đầu vào, nếu dùng phải truyền `mask.copy()`) |

Tranh lấy từ Wikimedia Commons (phạm vi công cộng). Ảnh mặt trong `data/me/` là ảnh cá nhân: không phát tán khi chưa có sự đồng ý của người trong ảnh.
