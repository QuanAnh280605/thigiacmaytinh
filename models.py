"""
models.py — Load các YOLO model và hàm detect bóng.

Chứa:
  - model_player : detect cầu thủ, thủ môn, trọng tài
  - model_ball   : detect bóng
  - model_field  : detect keypoints sân bóng
  - detect_ball(): chạy model_ball trên 1 frame, trả về bbox + conf
"""

import numpy as np
from ultralytics import YOLO

from config import (
    MODEL_PLAYER_PATH, MODEL_BALL_PATH, MODEL_FIELD_PATH,
    DEVICE, IMG_SIZE, MODEL_IOU,
)


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD MODELS
# ═══════════════════════════════════════════════════════════════════════════════

# Model detect cầu thủ / thủ môn / trọng tài
model_player = YOLO(MODEL_PLAYER_PATH)
model_player.to(DEVICE)

# Model detect bóng (riêng vì cần conf thấp hơn — bóng rất nhỏ)
model_ball = YOLO(MODEL_BALL_PATH)
model_ball.to(DEVICE)

# Model detect keypoints sân bóng (dùng để tính homography)
model_field = YOLO(MODEL_FIELD_PATH)
model_field.to(DEVICE)

print(f"✅ Device={DEVICE} | 3 models loaded")


# ═══════════════════════════════════════════════════════════════════════════════
# DETECT BÓNG
# ═══════════════════════════════════════════════════════════════════════════════

def detect_ball(frame: np.ndarray) -> dict | None:
    """
    Chạy model_ball trên frame, chọn detection có confidence cao nhất.

    Args:
        frame: ảnh BGR (numpy array)

    Returns:
        {"bbox": (x1, y1, x2, y2), "conf": float}  hoặc  None nếu không thấy bóng
    """
    raw = model_ball(
        frame,
        verbose=False,
        imgsz=IMG_SIZE,
        conf=0.15,        # Threshold thấp vì bóng rất nhỏ trong tactical cam
        iou=MODEL_IOU,
        device=DEVICE,
    )[0]

    # Không có detection nào
    if raw.boxes is None or len(raw.boxes) == 0:
        return None

    names   = raw.names
    boxes   = raw.boxes.xyxy.cpu().numpy()
    confs   = raw.boxes.conf.cpu().numpy()
    cls_ids = raw.boxes.cls.cpu().numpy().astype(int)

    # Tìm bóng có conf cao nhất
    best_ball = None
    best_conf = 0.0

    for box, conf, cid in zip(boxes, confs, cls_ids):
        if names[cid] != "ball":
            continue
        if conf > best_conf:
            best_conf = conf
            best_ball = box.astype(int)

    if best_ball is None:
        return None

    x1, y1, x2, y2 = best_ball
    return {"bbox": (x1, y1, x2, y2), "conf": float(best_conf)}
