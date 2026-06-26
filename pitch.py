"""
pitch.py — Cấu hình sân bóng, homography, và projection.

Chứa:
  - SoccerPitchConfiguration : kích thước sân chuẩn (đơn vị cm)
  - PITCH_EDGES              : các cạnh cần vẽ trên minimap
  - FIELD_2D_KPS             : tọa độ 32 keypoints trên sân thật
  - compute_homography()     : tính ma trận H từ keypoints detected → sân thật
  - project_point()          : chiếu 1 điểm pixel → tọa độ minimap
  - build_detections()       : tạo danh sách detections với tọa độ 2D cho minimap
"""

import numpy as np
import cv2
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

from config import MINIMAP_SCALE, PLAYER_CLASSES


# ═══════════════════════════════════════════════════════════════════════════════
# CẤU HÌNH SÂN BÓNG (kích thước chuẩn FIFA, đơn vị: cm)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SoccerPitchConfiguration:
    """
    Kích thước sân bóng chuẩn FIFA.

    Tất cả đơn vị tính bằng cm (centimeters).
    Hệ tọa độ: gốc (0,0) ở góc trên-trái, x chạy theo chiều dài sân.
    """
    width:  int = 7000      # Chiều rộng sân (70m)
    length: int = 12000     # Chiều dài sân (120m)

    penalty_box_width:  int = 4100   # Chiều rộng vùng phạt
    penalty_box_length: int = 2015   # Chiều dài vùng phạt
    goal_box_width:     int = 1832   # Chiều rộng vùng 5m50
    goal_box_length:    int = 550    # Chiều dài vùng 5m50

    centre_circle_radius:  int = 915   # Bán kính vòng tròn giữa sân
    penalty_spot_distance: int = 1100  # Khoảng cách chấm penalty đến vạch cầu môn

    @property
    def vertices(self) -> List[Tuple[int, int]]:
        """32 keypoints của sân bóng (tọa độ x, y tính bằng cm)."""
        return [
            # Cầu môn trái (6 điểm)
            (0, 0),
            (0, (self.width - self.penalty_box_width) / 2),
            (0, (self.width - self.goal_box_width) / 2),
            (0, (self.width + self.goal_box_width) / 2),
            (0, (self.width + self.penalty_box_width) / 2),
            (0, self.width),
            # Vùng 5m50 trái
            (self.goal_box_length, (self.width - self.goal_box_width) / 2),
            (self.goal_box_length, (self.width + self.goal_box_width) / 2),
            # Chấm penalty trái
            (self.penalty_spot_distance, self.width / 2),
            # Vùng phạt trái
            (self.penalty_box_length, (self.width - self.penalty_box_width) / 2),
            (self.penalty_box_length, (self.width - self.goal_box_width) / 2),
            (self.penalty_box_length, (self.width + self.goal_box_width) / 2),
            (self.penalty_box_length, (self.width + self.penalty_box_width) / 2),
            # Đường giữa sân
            (self.length / 2, 0),
            (self.length / 2, self.width / 2 - self.centre_circle_radius),
            (self.length / 2, self.width / 2 + self.centre_circle_radius),
            (self.length / 2, self.width),
            # Vùng phạt phải
            (self.length - self.penalty_box_length, (self.width - self.penalty_box_width) / 2),
            (self.length - self.penalty_box_length, (self.width - self.goal_box_width) / 2),
            (self.length - self.penalty_box_length, (self.width + self.goal_box_width) / 2),
            (self.length - self.penalty_box_length, (self.width + self.penalty_box_width) / 2),
            # Chấm penalty phải
            (self.length - self.penalty_spot_distance, self.width / 2),
            # Vùng 5m50 phải
            (self.length - self.goal_box_length, (self.width - self.goal_box_width) / 2),
            (self.length - self.goal_box_length, (self.width + self.goal_box_width) / 2),
            # Cầu môn phải (6 điểm)
            (self.length, 0),
            (self.length, (self.width - self.penalty_box_width) / 2),
            (self.length, (self.width - self.goal_box_width) / 2),
            (self.length, (self.width + self.goal_box_width) / 2),
            (self.length, (self.width + self.penalty_box_width) / 2),
            (self.length, self.width),
            # Vòng tròn giữa sân (2 điểm trái/phải)
            (self.length / 2 - self.centre_circle_radius, self.width / 2),
            (self.length / 2 + self.centre_circle_radius, self.width / 2),
        ]

    # Label cho từng keypoint (dùng khi debug)
    labels: List[str] = field(default_factory=lambda: [
        "01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
        "11", "12", "13", "15", "16", "17", "18", "20", "21", "22",
        "23", "24", "25", "26", "27", "28", "29", "30", "31", "32",
        "14", "19",
    ])


# Các cạnh cần vẽ trên minimap (index 1-based theo vertices)
PITCH_EDGES = [
    # Vạch dọc trái
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8),
    # Vùng phạt trái
    (10, 11), (11, 12), (12, 13),
    # Đường giữa sân
    (14, 15), (15, 16), (16, 17),
    # Vùng phạt phải
    (18, 19), (19, 20), (20, 21), (23, 24),
    # Vạch dọc phải
    (25, 26), (26, 27), (27, 28), (28, 29), (29, 30),
    # Vạch ngang
    (1, 14), (2, 10), (3, 7), (4, 8), (5, 13), (6, 17),
    (14, 25), (18, 26), (23, 27), (24, 28), (21, 29), (17, 30),
]

# Singleton instances
pitch_cfg    = SoccerPitchConfiguration()
FIELD_2D_KPS = np.array(pitch_cfg.vertices, dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# HOMOGRAPHY
# ═══════════════════════════════════════════════════════════════════════════════

def compute_homography(kps_xy: np.ndarray, kps_conf: np.ndarray,
                       conf_threshold: float = 0.5) -> Optional[np.ndarray]:
    """
    Tính ma trận homography H: pixel trên frame → tọa độ minimap.

    Args:
        kps_xy:         Tọa độ (x,y) pixel của từng keypoint, shape (N, 2)
        kps_conf:       Confidence score, shape (N,)
        conf_threshold: Chỉ dùng keypoint có conf >= ngưỡng này

    Returns:
        Ma trận H (3×3) hoặc None nếu không đủ điểm (cần >= 4)
    """
    pts_src, pts_dst = [], []

    for i, (x, y) in enumerate(kps_xy):
        # Bỏ qua keypoint confidence thấp hoặc vị trí (0,0) = không detect được
        if kps_conf is not None and kps_conf[i] < conf_threshold:
            continue
        if x == 0 and y == 0:
            continue

        pts_src.append([x, y])
        pts_dst.append(FIELD_2D_KPS[i])

    # Cần tối thiểu 4 cặp điểm để tính homography
    if len(pts_src) < 4:
        return None

    src = np.array(pts_src, dtype=np.float32)
    dst = np.array(pts_dst, dtype=np.float32) * MINIMAP_SCALE
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return H


def project_point(pt_pixel: tuple, H: Optional[np.ndarray]) -> Optional[tuple]:
    """
    Chiếu 1 điểm từ tọa độ pixel trên frame → tọa độ (x, y) trên minimap.

    Args:
        pt_pixel: (x, y) pixel trên frame gốc
        H:        Ma trận homography (hoặc None)

    Returns:
        (x, y) int trên minimap, hoặc None nếu H is None
    """
    if H is None:
        return None

    p  = np.array([[[pt_pixel[0], pt_pixel[1]]]], dtype=np.float32)
    tp = cv2.perspectiveTransform(p, H)[0][0]
    return int(round(tp[0])), int(round(tp[1]))


# ═══════════════════════════════════════════════════════════════════════════════
# BUILD DETECTIONS (tạo dữ liệu cho minimap)
# ═══════════════════════════════════════════════════════════════════════════════

def build_detections(tracks, referees, ball,
                     H: Optional[np.ndarray],
                     team_assignments: dict = {},
                     team_clf_ready: bool = False) -> list[dict]:
    """
    Tạo danh sách detections với tọa độ 2D (trên minimap) cho mỗi đối tượng.

    Mỗi detection là dict:
      {"class", "track_id", "conf", "pos_2d", "team"}

    Args:
        tracks:           list[Track] — cầu thủ đã track
        referees:         list[Track] — trọng tài
        ball:             dict {"bbox", "conf"} hoặc None
        H:                Ma trận homography
        team_assignments: {track_id: {"team": 0|1, "conf": ...}}
        team_clf_ready:   True nếu TeamClassifier đã fit xong
    """
    detections = []

    # Cầu thủ: chiếu điểm chân (bottom-center) → minimap
    for t in tracks:
        x1, y1, x2, y2 = t.bbox
        foot    = ((x1 + x2) // 2, y2)       # Điểm giữa cạnh dưới bbox
        team_id = (
            team_assignments.get(t.track_id, {}).get("team")
            if team_clf_ready else None
        )
        detections.append({
            "class":    t.class_name,
            "track_id": t.track_id,
            "conf":     t.conf,
            "pos_2d":   project_point(foot, H),
            "team":     team_id,
        })

    # Trọng tài
    for r in referees:
        x1, y1, x2, y2 = r.bbox
        foot = ((x1 + x2) // 2, y2)
        detections.append({
            "class":    "referee",
            "track_id": getattr(r, "track_id", -1),
            "conf":     r.conf,
            "pos_2d":   project_point(foot, H),
            "team":     None,
        })

    # Bóng: chiếu tâm bbox → minimap
    if ball is not None:
        x1, y1, x2, y2 = ball["bbox"]
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        detections.append({
            "class":    "ball",
            "track_id": -1,
            "conf":     ball["conf"],
            "pos_2d":   project_point(center, H),
            "team":     None,
        })

    return detections
