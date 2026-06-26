"""
main.py — Main processing loop cho phân tích video bóng đá.

Pipeline mỗi frame:
  1. YOLO detect + BotSort tracking → tracks + referees
  2. YOLO detect bóng → ball
  3. Phân loại team (OSNet + KMeans) → team_assignments
  4. Gán tên cầu thủ → name_registry
  5. Detect keypoints sân + tính homography → H
  6. Chiếu tọa độ pixel → minimap 2D
  7. Vẽ output frame + minimap → ghi video
"""

import cv2
import numpy as np

# ── Import các module đã tách ────────────────────────────────────────────────

from config import (
    VIDEO_PATH, OUTPUT_PATH,
    START_MINUTE, PROCESS_MINUTES,
    PREVIEW_EVERY, DEVICE,
)
from models import model_field, detect_ball
from tracker import tracker
from team_classifier import OSNetExtractor, TeamClassifier
from player_registry import PlayerNameRegistry
from pitch import compute_homography, build_detections
from drawing import draw, draw_field_keypoints, draw_minimap, overlay_minimap


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from IPython.display import clear_output

    # ── Khởi tạo các component ────────────────────────────────────────────────

    tracker.reset()

    osnet         = OSNetExtractor(device=DEVICE)
    team_clf      = TeamClassifier(osnet, n_frames_fit=60, smooth_window=15)
    name_registry = PlayerNameRegistry()

    team_assignments = {}   # {track_id: {"team": 0|1, "conf": float}}

    # ── Mở video ──────────────────────────────────────────────────────────────

    cap = cv2.VideoCapture(VIDEO_PATH)
    assert cap.isOpened(), f"❌ Không mở được video: {VIDEO_PATH}"

    fps = cap.get(cv2.CAP_PROP_FPS)
    fw  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Seek đến phút bắt đầu
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(START_MINUTE * 60 * fps))
    max_frames = int(PROCESS_MINUTES * 60 * fps)
    print(f"fps={fps} | size={fw}x{fh} | max_frames={max_frames}")

    # ── Tạo video writer ──────────────────────────────────────────────────────

    writer = cv2.VideoWriter(
        OUTPUT_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (fw, fh),
    )

    # ── Biến homography (smooth qua các frame) ───────────────────────────────

    H        = None     # Ma trận homography hiện tại
    H_smooth = None     # Ma trận đã smooth (EMA)

    # ══════════════════════════════════════════════════════════════════════════
    # PROCESSING LOOP
    # ══════════════════════════════════════════════════════════════════════════

    for i in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            print(f"⚠️ cap.read() False tại frame {i}")
            break

        # Frame index tuyệt đối trong video (để tính timestamp)
        frame_idx = int(START_MINUTE * 60 * fps) + i

        # ── 1. Tracking cầu thủ (YOLO + BotSort) ─────────────────────────────
        tracks, referees = tracker.update(frame)

        # ── 2. Detect bóng ────────────────────────────────────────────────────
        ball = detect_ball(frame)

        # ── 3. Phân loại team ─────────────────────────────────────────────────
        # Giai đoạn warm-up: thu thập embedding
        if not team_clf.ready:
            team_clf.collect(frame, tracks)
            if i == team_clf.n_frames_fit:
                team_clf.fit()
                if team_clf.ready:
                    team_assignments = team_clf.assign_teams(frame, tracks)

        team_clf_ready = team_clf.ready

        # ── 4. Gán tên cầu thủ ───────────────────────────────────────────────
        if team_clf_ready:
            active_ids = {t.track_id for t in tracks}

            # Tìm track mới chưa có tên → phân loại team + gán tên
            new_tracks = [
                t for t in tracks
                if name_registry.get(t.track_id) is None
            ]
            if new_tracks:
                new_assignments = team_clf.assign_teams(frame, new_tracks)
                team_assignments.update(new_assignments)
                name_registry.register_new_tracks(
                    new_assignments, new_tracks, active_ids
                )

            # Gán tên "Referee" cho trọng tài mới
            for r in referees:
                if name_registry.get(r.track_id) is None:
                    name_registry._registry[r.track_id] = {
                        "name": "Referee", "team": -1
                    }

        # ── 5. Homography (keypoints sân → ma trận H) ────────────────────────
        kp       = model_field(frame, verbose=False)[0]
        kps_xy   = kp.keypoints.xy[0].cpu().numpy()
        kps_conf = kp.keypoints.conf[0].cpu().numpy()

        H_new = compute_homography(kps_xy, kps_conf)
        if H_new is not None:
            # Smooth homography bằng EMA (70% cũ + 30% mới) → giảm jitter
            if H_smooth is None:
                H_smooth = H_new.copy()
            else:
                H_smooth = 0.7 * H_smooth + 0.3 * H_new
        H = H_smooth

        # ── 6. Build detections (tọa độ 2D cho minimap) ──────────────────────
        detections = build_detections(
            tracks, referees, ball, H,
            team_assignments, team_clf_ready,
        )

        # ── 7. Vẽ output frame ────────────────────────────────────────────────
        out = draw(frame, tracks, referees, ball,
                   team_assignments, team_clf_ready, name_registry)
        out = draw_field_keypoints(out, kps_xy, kps_conf)

        minimap = draw_minimap(detections, team_clf_ready, team_assignments)
        out = overlay_minimap(out, minimap)

        writer.write(out)

        # ── 8. Preview (hiển thị trong Kaggle notebook) ───────────────────────
        if i % PREVIEW_EVERY == 0:
            print(
                f"Frame {i}/{max_frames} | "
                f"tracks={len(tracks)} refs={len(referees)} "
                f"ball={'✓' if ball else '✗'} | "
                f"team_clf={'ready' if team_clf_ready else 'warming'}"
            )

            try:
                clear_output(wait=True)
                fig, axes = plt.subplots(1, 2, figsize=(18, 6))

                axes[0].imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
                axes[0].set_title(f"Frame {i}")
                axes[0].axis("off")

                axes[1].imshow(cv2.cvtColor(minimap, cv2.COLOR_BGR2RGB))
                axes[1].set_title("Minimap")
                axes[1].axis("off")

                plt.tight_layout()
                plt.show()
            except Exception:
                pass  # Không có display (chạy headless)

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    writer.release()
    print(f"\n✅ Output saved to: {OUTPUT_PATH}")
