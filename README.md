# CV_ASS

## Tải dữ liệu Aquarium cho M0

Dùng **Aquarium Combined**, định dạng **YOLOv8 Object Detection**, giữ đủ 7 lớp và ba split `train`, `valid`, `test`. Tải cùng version với cả nhóm để dùng chung dữ liệu gốc.

### Cách 1 — Roboflow CLI

Mở CMD hoặc PowerShell tại thư mục gốc của repo và chạy:

```text
python -m pip install --upgrade roboflow
roboflow login
roboflow download "duc-nguyen-n8cso/aquarium-vfyie/1" -f yolov8 -l ".\data\aquarium"
```

- Ở bước `login`, mở [trang đăng nhập CLI](https://app.roboflow.com/auth-cli) mà lệnh in ra, lấy **authentication token**, dán vào terminal rồi nhấn Enter. Giữ token riêng và đợi dòng `Logged in` trước khi chạy lệnh tải.
- Lệnh trên dùng version **1** của project Aquarium trong workspace `duc-nguyen-n8cso`. Tài khoản cần có quyền truy cập project để dùng lệnh này. Nếu dùng project khác, lấy `workspace/project/version` trong mục **Versions** và báo cho nhóm biết bản đã dùng.
- `-f yolov8` chọn định dạng nhãn và `-l` chọn thư mục giải nén. CLI tự tải và giải nén vào `data/aquarium/`.

### Cách 2 — Tải ZIP bằng trình duyệt

Mở **Versions** trong project của nhóm, chọn version **1**, rồi chọn **Download Dataset** hoặc **Export Dataset**. Chọn **YOLOv8 → Download ZIP** và giải nén vào `data/aquarium/`. Nếu chưa có quyền vào project nhóm, có thể tìm bản nguồn trên [Aquarium Combined trên Roboflow Universe](https://universe.roboflow.com/brad-dwyer/aquarium-combined).

Mục **Tags** có thể bỏ qua. Giữ cả nhãn `puffin`, `starfish` và `stingray` trong bản tải để M0 còn dùng được nhãn gốc.

### Kiểm tra sau khi tải

```text
dir data\aquarium
type data\aquarium\data.yaml
```

Bản version 1 đã kiểm tra có `data.yaml` và **638 ảnh**. Mỗi split có thư mục `images/` và `labels/`, với **448** ảnh train, **127** ảnh valid và **63** ảnh test.

Đọc `names` trong `data.yaml` để lấy ID nguồn. Bản này có `3 = puffin`, `5 = starfish` và `6 = stingray`. Khi viết `data_prep.py`, dùng nhãn gốc để xác định `clean_base_imgs` trước khi lọc nhãn novel, rồi remap ID theo đặc tả cho đầu ra M0.

Khi chuyển sang Colab, có thể đặt nguyên thư mục `aquarium/` trên Google Drive và trỏ script tới thư mục đã mount. Giữ một bản dữ liệu gốc để chạy lại M0.
