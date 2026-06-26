"""
config.py — Tập trung toàn bộ hằng số và cấu hình cho project.

Thay đổi đường dẫn, tham số detection, màu sắc, ... tại đây.
Các module khác chỉ cần `from config import *` hoặc import riêng từng biến.
"""

import torch

# ═══════════════════════════════════════════════════════════════════════════════
# ĐƯỜNG DẪN VIDEO & MODEL
# ═══════════════════════════════════════════════════════════════════════════════

# Video đầu vào (Kaggle path)
VIDEO_PATH = (
    "/kaggle/input/datasets/quannguyenanh2806/football-match/"
    "Full Match Tactical Cam UCL UEFA Champions League  24_25  "
    "2nd Leg - Liverpool vs PSG (11 Mar 2025) (1) (1).mp4"
)

# Video đầu ra
OUTPUT_PATH = "/kaggle/working/output.mp4"

# Model weights
MODEL_PLAYER_PATH = "/kaggle/input/models/quannguyenanh2806/model/other/default/1/player (1).pt"
MODEL_BALL_PATH   = "/kaggle/input/models/quannguyenanh2806/model/other/default/1/ball.pt"
MODEL_FIELD_PATH  = "/kaggle/input/models/quannguyenanh2806/model/other/default/1/field.pt"


# ═══════════════════════════════════════════════════════════════════════════════
# THAM SỐ XỬ LÝ VIDEO
# ═══════════════════════════════════════════════════════════════════════════════

START_MINUTE    = 0       # Phút bắt đầu xử lý trong video
PROCESS_MINUTES = 1       # Số phút cần xử lý
VIDEO_FPS       = 25      # FPS mặc định (dùng khi không đọc được từ video)


# ═══════════════════════════════════════════════════════════════════════════════
# THAM SỐ DETECTION (YOLO)
# ═══════════════════════════════════════════════════════════════════════════════

IMG_SIZE   = 1280         # Kích thước ảnh đầu vào cho YOLO
MODEL_CONF = 0.5          # Confidence threshold — cao hơn = ít false positive
MODEL_IOU  = 0.50         # IoU threshold cho NMS — thấp hơn = loại duplicate tốt hơn


# ═══════════════════════════════════════════════════════════════════════════════
# HIỂN THỊ & MINIMAP
# ═══════════════════════════════════════════════════════════════════════════════

PREVIEW_EVERY = 50        # Hiển thị preview mỗi N frame (dùng trong Kaggle notebook)
MINIMAP_SCALE = 0.07      # Tỉ lệ thu nhỏ sân bóng → minimap (cm → pixel)

# Màu BGR cho từng loại đối tượng
COLORS = {
    "player":     (0, 200, 100),    # Xanh lá
    "goalkeeper":  (0, 165, 255),    # Cam
    "referee":    (0, 255, 255),    # Vàng
    "ball":       (0, 0, 0),        # Đen
    "key_point":  (0, 0, 255),      # Đỏ
}

# Màu BGR cho 2 đội (sau khi phân loại team)
TEAM_COLORS = {
    0: (255, 50,  50),   # Đỏ  — team 0
    1: (50,  50, 255),   # Xanh — team 1
}


# ═══════════════════════════════════════════════════════════════════════════════
# PHÂN LOẠI ĐỐI TƯỢNG
# ═══════════════════════════════════════════════════════════════════════════════

# Các class YOLO được coi là "cầu thủ" (dùng cho tracking + team classification)
PLAYER_CLASSES = {"player", "goalkeeper"}


# ═══════════════════════════════════════════════════════════════════════════════
# DEVICE (GPU / CPU)
# ═══════════════════════════════════════════════════════════════════════════════

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
