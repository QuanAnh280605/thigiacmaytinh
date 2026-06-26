"""
drawing.py — Tất cả hàm vẽ lên frame và minimap.

Chứa:
  - draw()                 : vẽ bounding box + tên cầu thủ lên frame
  - draw_field_keypoints() : vẽ keypoints sân bóng lên frame
  - draw_minimap()         : vẽ minimap 2D (sân bóng + vị trí cầu thủ)
  - overlay_minimap()      : ghép minimap vào góc dưới-phải frame
  - get_color()            : chọn màu theo class/team cho 1 detection
"""

import cv2
import numpy as np
from typing import List

from config import COLORS, TEAM_COLORS, PLAYER_CLASSES, MINIMAP_SCALE
from pitch import pitch_cfg, PITCH_EDGES


# ═══════════════════════════════════════════════════════════════════════════════
# VẼ BOUNDING BOX LÊN FRAME
# ═══════════════════════════════════════════════════════════════════════════════

def draw(frame: np.ndarray, tracks, referees, ball,
         team_assignments: dict = {}, team_clf_ready: bool = False,
         name_registry=None) -> np.ndarray:
    """
    Vẽ bounding box, tên, và confidence cho mỗi đối tượng lên frame.

    - Cầu thủ: ellipse ở chân + label (ID + tên + conf)
    - Trọng tài: ellipse vàng + label "REF"
    - Bóng: vòng tròn đen + label "ball"

    Args:
        frame:            ảnh BGR gốc (sẽ copy, không sửa in-place)
        tracks:           list[Track] — cầu thủ
        referees:         list[Track] — trọng tài
        ball:             dict {"bbox", "conf"} hoặc None
        team_assignments: {track_id: {"team": 0|1}}
        team_clf_ready:   True nếu đã phân loại team
        name_registry:    PlayerNameRegistry instance (hoặc None)

    Returns:
        ảnh BGR đã vẽ
    """
    out = frame.copy()

    # ── Vẽ cầu thủ ───────────────────────────────────────────────────────────
    for t in tracks:
        x1, y1, x2, y2 = t.bbox
        cx = (x1 + x2) // 2

        # Chọn màu: theo team nếu đã phân loại, ngược lại theo class
        if team_clf_ready and t.track_id in team_assignments:
            team_id = team_assignments[t.track_id]["team"]
            color = TEAM_COLORS.get(team_id, (180, 180, 180))
        else:
            color = COLORS.get(t.class_name, (180, 180, 180))

        # Lấy tên cầu thủ (nếu có)
        name = name_registry.get(t.track_id) if name_registry else None
        label = f"#{t.track_id} {name} {t.conf:.2f}" if name else f"#{t.track_id} {t.conf:.2f}"

        # Vẽ ellipse ở chân + label phía trên
        cv2.ellipse(out, (cx, y2), ((x2 - x1) // 2, 5), 0, 0, 220, color, 2, cv2.LINE_AA)
        cv2.putText(out, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    # ── Vẽ trọng tài ─────────────────────────────────────────────────────────
    for r in referees:
        x1, y1, x2, y2 = r.bbox
        cx    = (x1 + x2) // 2
        color = COLORS["referee"]

        name  = name_registry.get(r.track_id) if name_registry else None
        label = f"{name} {r.conf:.2f}" if name else f"REF {r.conf:.2f}"

        cv2.ellipse(out, (cx, y2), ((x2 - x1) // 2, 5), 0, 0, 220, color, 2, cv2.LINE_AA)
        cv2.putText(out, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    # ── Vẽ bóng ──────────────────────────────────────────────────────────────
    if ball is not None:
        x1, y1, x2, y2 = ball["bbox"]
        color = COLORS["ball"]
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        r  = max(4, (x2 - x1) // 2)

        # 2 vòng tròn: viền đen bên ngoài + màu bên trong
        cv2.circle(out, (cx, cy), r + 1, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), r,     color,     2, cv2.LINE_AA)
        cv2.putText(out, f"ball {ball['conf']:.2f}", (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    return out


# ═══════════════════════════════════════════════════════════════════════════════
# VẼ KEYPOINTS SÂN BÓNG
# ═══════════════════════════════════════════════════════════════════════════════

def draw_field_keypoints(frame: np.ndarray,
                         keypoints_xy: np.ndarray,
                         keypoints_conf: np.ndarray = None,
                         conf_threshold: float = 0.5,
                         radius: int = 6) -> np.ndarray:
    """
    Vẽ các keypoint sân bóng (từ model_field) lên frame.

    Mỗi keypoint là 1 vòng tròn đỏ với viền trắng.
    Chỉ vẽ keypoint có confidence >= ngưỡng.

    Args:
        frame:          ảnh BGR gốc
        keypoints_xy:   tọa độ (x, y) pixel, shape (N, 2)
        keypoints_conf: confidence score, shape (N,) — None = vẽ hết
        conf_threshold: ngưỡng confidence
        radius:         bán kính vòng tròn

    Returns:
        ảnh BGR đã vẽ
    """
    out   = frame.copy()
    color = COLORS["key_point"]

    for i, (x, y) in enumerate(keypoints_xy):
        x, y = int(round(x)), int(round(y))

        # Bỏ qua keypoint không detect được (vị trí = 0,0)
        if x == 0 and y == 0:
            continue
        # Bỏ qua keypoint confidence thấp
        if keypoints_conf is not None and keypoints_conf[i] < conf_threshold:
            continue

        # Vòng tròn viền trắng + tâm đỏ
        cv2.circle(out, (x, y), radius + 1, (255, 255, 255), -1)
        cv2.circle(out, (x, y), radius,     color,           -1)

    return out


# ═══════════════════════════════════════════════════════════════════════════════
# CHỌN MÀU CHO DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def get_color(det: dict, team_clf_ready: bool) -> tuple:
    """
    Chọn màu BGR cho 1 detection dict.

    Ưu tiên: team color (nếu đã phân loại) > class color > mặc định xám.
    """
    cls = det["class"]
    if cls == "ball":
        return COLORS.get("ball", (0, 255, 255))
    if cls == "referee":
        return COLORS.get("referee", (0, 165, 255))
    if team_clf_ready and det.get("team") is not None:
        return TEAM_COLORS.get(det["team"], (180, 180, 180))
    return COLORS.get(cls, (180, 180, 180))


# ═══════════════════════════════════════════════════════════════════════════════
# VẼ MINIMAP 2D
# ═══════════════════════════════════════════════════════════════════════════════

def draw_minimap(detections: List[dict],
                 team_clf_ready: bool,
                 team_assignments: dict = {}) -> np.ndarray:
    """
    Vẽ minimap 2D (nhìn từ trên xuống) với vị trí cầu thủ và bóng.

    Minimap bao gồm:
      - Nền xanh cỏ
      - Vạch sân trắng (từ PITCH_EDGES)
      - Vòng tròn giữa sân
      - Chấm tròn cho mỗi cầu thủ/bóng (màu theo team)

    Args:
        detections:       list detection dict (từ build_detections)
        team_clf_ready:   True nếu đã phân loại team
        team_assignments: {track_id: {"team": 0|1}}

    Returns:
        ảnh BGR minimap
    """
    W    = int(pitch_cfg.length * MINIMAP_SCALE)
    H_mm = int(pitch_cfg.width  * MINIMAP_SCALE)
    mm   = np.zeros((H_mm, W, 3), dtype=np.uint8)

    # ── Nền sân cỏ ───────────────────────────────────────────────────────────
    cv2.rectangle(mm, (0, 0), (W - 1, H_mm - 1), (34, 120, 40), -1)

    # ── Vạch sân ─────────────────────────────────────────────────────────────
    verts = np.array(pitch_cfg.vertices, dtype=np.float32) * MINIMAP_SCALE
    for i, j in PITCH_EDGES:
        p1 = tuple(verts[i - 1].astype(int))
        p2 = tuple(verts[j - 1].astype(int))
        cv2.line(mm, p1, p2, (255, 255, 255), 1, cv2.LINE_AA)

    # ── Vòng tròn giữa sân ───────────────────────────────────────────────────
    cx = int(pitch_cfg.length / 2 * MINIMAP_SCALE)
    cy = int(pitch_cfg.width  / 2 * MINIMAP_SCALE)
    cv2.circle(mm, (cx, cy),
               int(pitch_cfg.centre_circle_radius * MINIMAP_SCALE),
               (255, 255, 255), 1, cv2.LINE_AA)

    # ── Vẽ cầu thủ / bóng ────────────────────────────────────────────────────
    for det in detections:
        if det["pos_2d"] is None:
            continue

        x, y = det["pos_2d"]
        if not (0 <= x < W and 0 <= y < H_mm):
            continue

        cls      = det["class"]
        track_id = det.get("track_id")

        # Chọn màu theo team (nếu có) hoặc theo class
        if cls in PLAYER_CLASSES and team_clf_ready and track_id in team_assignments:
            team_id = team_assignments[track_id]["team"]
            color = TEAM_COLORS.get(team_id, (180, 180, 180))
        else:
            color = COLORS.get(cls, (180, 180, 180))

        # Bóng vẽ to hơn, cầu thủ nhỏ hơn
        r = 10 if cls == "ball" else 7
        cv2.circle(mm, (x, y), r, color,          -1)
        cv2.circle(mm, (x, y), r, (255, 255, 255), 1)

        # Ghi track_id bên cạnh cầu thủ
        if cls in PLAYER_CLASSES:
            cv2.putText(mm, str(track_id), (x + 4, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 255, 255), 1)

    return mm


# ═══════════════════════════════════════════════════════════════════════════════
# GHÉP MINIMAP VÀO FRAME
# ═══════════════════════════════════════════════════════════════════════════════

def overlay_minimap(frame: np.ndarray, minimap: np.ndarray) -> np.ndarray:
    """
    Ghép minimap vào góc dưới-phải của frame (có blend alpha).

    Minimap sẽ được thu nhỏ nếu rộng hơn 3/8 frame width.

    Args:
        frame:   ảnh BGR gốc
        minimap: ảnh BGR minimap

    Returns:
        ảnh BGR đã ghép minimap
    """
    out = frame.copy()
    fH, fW = out.shape[:2]
    mH, mW = minimap.shape[:2]

    # Thu nhỏ minimap nếu quá rộng
    max_w = fW // 8 * 3
    if mW > max_w:
        ratio   = max_w / mW
        minimap = cv2.resize(minimap, (max_w, int(mH * ratio)))
        mH, mW  = minimap.shape[:2]

    # Vị trí góc dưới-phải, padding 10px
    pad = 10
    x1, y1 = fW - mW - pad, fH - mH - pad
    x2, y2 = x1 + mW, y1 + mH

    # Kiểm tra bounds
    if x1 < 0 or y1 < 0 or x2 > fW or y2 > fH:
        return out

    # Blend: 85% minimap + 15% frame background
    out[y1:y2, x1:x2] = cv2.addWeighted(minimap, 0.85, out[y1:y2, x1:x2], 0.15, 0)
    cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1)

    return out
