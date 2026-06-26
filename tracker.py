"""
tracker.py — BotSort tracker wrapper cho việc theo dõi cầu thủ.

Luồng hoạt động:
  1. YOLO detect ra bounding boxes trên frame
  2. Tách player/goalkeeper (đưa vào BotSort) và referee (giữ nguyên, không track)
  3. BotSort gán track_id ổn định cho mỗi cầu thủ qua các frame

Kết quả trả về:
  - tracks   : list[Track] — cầu thủ có track_id
  - referees : list[Track] — trọng tài (track_id = -1, không track)
"""

import numpy as np
from pathlib import Path
from dataclasses import dataclass

from boxmot.trackers import BotSort

from config import DEVICE, IMG_SIZE, MODEL_CONF, MODEL_IOU
from models import model_player


# ═══════════════════════════════════════════════════════════════════════════════
# TRACK DATACLASS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Track:
    """Thông tin 1 đối tượng đã được track."""
    track_id:   int       # ID theo dõi (do BotSort gán), -1 nếu chưa track
    bbox:       tuple     # Bounding box (x1, y1, x2, y2)
    class_name: str       # Tên class: 'player', 'goalkeeper', 'referee'
    conf:       float     # Confidence score từ YOLO


# ═══════════════════════════════════════════════════════════════════════════════
# TRACKER (BOTSORT WRAPPER)
# ═══════════════════════════════════════════════════════════════════════════════

class Tracker:
    """
    Bọc BotSort để theo dõi cầu thủ qua các frame.

    - Chỉ track player + goalkeeper (cần giữ ID ổn định)
    - Referee trả về riêng, không track (vì không cần theo dõi ID)
    """

    def __init__(self):
        self.bt = self._create_botsort()
        self.names = None  # Class names từ YOLO (được set sau lần detect đầu)

    def _create_botsort(self) -> BotSort:
        """Tạo instance BotSort mới."""
        return BotSort(
            reid_weights=Path("osnet_x0_25_msmt17.pt"),
            device=DEVICE,
            half=False,
            with_reid=False,
            track_buffer=120,  # Giữ lost tracks ~5s ở 25fps (mặc định=30)
        )

    def reset(self):
        """Reset tracker — dùng khi bắt đầu xử lý video mới."""
        self.bt = self._create_botsort()

    def update(self, frame: np.ndarray) -> tuple[list[Track], list[Track]]:
        """
        Chạy YOLO detect + BotSort tracking trên 1 frame.

        Args:
            frame: ảnh BGR (numpy array)

        Returns:
            (tracks, referees):
              - tracks   : list[Track] — cầu thủ đã được gán track_id
              - referees : list[Track] — trọng tài (track_id=-1)
        """
        # Bước 1: Chạy YOLO detect
        raw = model_player(
            frame, verbose=False,
            imgsz=IMG_SIZE, conf=MODEL_CONF,
            iou=MODEL_IOU, device=DEVICE,
        )[0]

        self.names = raw.names

        if raw.boxes is None or len(raw.boxes) == 0:
            return [], []

        boxes   = raw.boxes.xyxy.cpu().numpy()
        confs   = raw.boxes.conf.cpu().numpy()
        cls_ids = raw.boxes.cls.cpu().numpy().astype(int)

        # Bước 2: Tách referee ra (không đưa vào BotSort)
        TRACK_CLASSES = {"player", "goalkeeper"}
        mask_track = np.array([self.names[c] in TRACK_CLASSES for c in cls_ids])
        mask_ref   = ~mask_track

        referees = [
            Track(
                track_id=-1,
                bbox=tuple(box.astype(int)),
                class_name=self.names[int(cid)],
                conf=float(conf),
            )
            for box, conf, cid in zip(
                boxes[mask_ref], confs[mask_ref], cls_ids[mask_ref]
            )
        ]

        # Không có cầu thủ nào → chỉ trả referee
        if mask_track.sum() == 0:
            return [], referees

        # Bước 3: Đưa detections vào BotSort
        # Format: [x1, y1, x2, y2, conf, class_id]
        dets = np.column_stack([
            boxes[mask_track], confs[mask_track], cls_ids[mask_track]
        ]).astype(np.float32)

        tracked = self.bt.update(dets, frame)

        if tracked is None or len(tracked) == 0:
            return [], referees

        # Bước 4: Chuyển kết quả BotSort → list[Track]
        # BotSort output format: [x1, y1, x2, y2, track_id, conf, class_id]
        tracks = [
            Track(
                track_id=int(t[4]),
                bbox=(int(t[0]), int(t[1]), int(t[2]), int(t[3])),
                class_name=self.names[int(t[6])],
                conf=float(t[5]),
            )
            for t in tracked
        ]

        return tracks, referees


# Tạo sẵn global instance
tracker = Tracker()
print("✅ BotSort tracker ready!")
