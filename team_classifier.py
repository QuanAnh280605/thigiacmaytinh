"""
team_classifier.py — Phân loại cầu thủ thuộc đội nào bằng OSNet + KMeans.

Luồng hoạt động (2 giai đoạn):

  1. WARM-UP (thu thập dữ liệu):
     - Trong ~60 frame đầu, crop ảnh cầu thủ → extract embedding bằng OSNet
     - Khi đủ mẫu → fit KMeans (2 clusters = 2 đội)

  2. INFERENCE (phân loại):
     - Với mỗi track mới, extract embedding → predict cluster → gán team_id
     - Kết quả được cache (chỉ chạy OSNet 1 lần cho mỗi track_id)
"""

import torch
import torchreid
import torchvision.transforms as T
import numpy as np
import cv2
from PIL import Image
from sklearn.cluster import KMeans

from config import DEVICE, PLAYER_CLASSES


# ═══════════════════════════════════════════════════════════════════════════════
# OSNET FEATURE EXTRACTOR
# ═══════════════════════════════════════════════════════════════════════════════

class OSNetExtractor:
    """
    Trích xuất feature embedding từ crop ảnh cầu thủ bằng OSNet.

    Đặc điểm:
      - Chỉ crop phần thân (bỏ đầu + chân) để tập trung vào màu áo
      - Output: vector 512 chiều, đã normalize (L2 norm = 1)
    """

    def __init__(self, device: str = "cuda"):
        self.device = device

        # Load OSNet pretrained (re-identification model)
        self.model = torchreid.models.build_model(
            name="osnet_x1_0",
            num_classes=1000,
            pretrained=True,
        )
        self.model.eval()
        self.model.to(device)

        # Transform chuẩn cho ImageNet-based model
        self.transform = T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    @torch.no_grad()
    def extract(self, crops: list[np.ndarray]) -> np.ndarray:
        """
        Extract embedding từ danh sách crop ảnh BGR.

        Args:
            crops: list ảnh BGR (numpy), mỗi ảnh là 1 cầu thủ đã crop

        Returns:
            np.ndarray shape (N, 512) — embedding vectors đã normalize
        """
        if not crops:
            return np.empty((0, 512), dtype=np.float32)

        tensors = []
        for crop in crops:
            if crop.size == 0:
                # Crop rỗng → tensor zero (sẽ cho embedding gần zero)
                tensors.append(torch.zeros(3, 256, 128))
                continue

            # Chỉ lấy phần thân (20%–80% chiều cao) → bỏ đầu và chân
            h, w = crop.shape[:2]
            body = crop[h // 5 : h * 4 // 5, :]
            if body.size == 0:
                body = crop

            # BGR → RGB → PIL → transform
            img = Image.fromarray(cv2.cvtColor(body, cv2.COLOR_BGR2RGB))
            tensors.append(self.transform(img))

        # Batch inference
        batch = torch.stack(tensors).to(self.device)
        feats = self.model(batch)                           # (N, 512)
        feats = torch.nn.functional.normalize(feats, dim=1) # L2 normalize
        return feats.cpu().numpy()


# ═══════════════════════════════════════════════════════════════════════════════
# TEAM CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════════

class TeamClassifier:
    """
    Phân loại cầu thủ thuộc team 0 hay team 1 bằng KMeans clustering.

    Sử dụng:
      1. Giai đoạn warm-up: gọi collect() mỗi frame để thu thập embedding
      2. Khi đủ frame: gọi fit() để train KMeans
      3. Sau khi fit: gọi assign_teams() để phân loại
    """

    def __init__(self, extractor: OSNetExtractor,
                 n_frames_fit: int = 60, smooth_window: int = 15):
        """
        Args:
            extractor:     OSNetExtractor instance
            n_frames_fit:  Số frame cần thu thập trước khi fit KMeans
            smooth_window: (chưa dùng) cửa sổ temporal smoothing
        """
        self.extractor     = extractor
        self.n_frames_fit  = n_frames_fit
        self.smooth_window = smooth_window

        self.km    = KMeans(n_clusters=2, n_init=10, random_state=0)
        self.ready = False              # True sau khi fit thành công

        self._samples = []              # Embedding thu thập trong warm-up
        self._cache   = {}              # track_id → team_id (cache kết quả)
        self._history = {}              # track_id → deque (temporal smoothing)

    def reset(self):
        """Reset toàn bộ — dùng khi xử lý video mới."""
        self.ready    = False
        self._samples = []
        self._cache   = {}
        self._history = {}

    # ─── WARM-UP ──────────────────────────────────────────────────────────────

    def collect(self, frame: np.ndarray, tracks) -> None:
        """
        Thu thập embedding cầu thủ trong giai đoạn warm-up.

        Chỉ collect player/goalkeeper, bỏ qua referee.
        """
        crops = []
        for t in tracks:
            if t.class_name not in PLAYER_CLASSES:
                continue
            x1, y1, x2, y2 = [int(v) for v in t.bbox]
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue
            crops.append(crop)

        if not crops:
            return

        embs = self.extractor.extract(crops)
        self._samples.extend(embs)

    def fit(self) -> None:
        """Fit KMeans trên embedding đã thu thập. Cần tối thiểu 20 mẫu."""
        if len(self._samples) < 20:
            print("⚠️ Không đủ mẫu để fit TeamClassifier")
            return

        X = np.array(self._samples, dtype=np.float32)
        self.km.fit(X)
        self.ready = True
        print(f"✅ TeamClassifier fitted trên {len(X)} embeddings")

    # ─── INFERENCE ────────────────────────────────────────────────────────────

    def _predict_raw(self, frame: np.ndarray, track) -> int:
        """Predict team_id cho 1 track (không cache, không smooth)."""
        x1, y1, x2, y2 = [int(v) for v in track.bbox]
        crop = frame[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0:
            return -1
        emb = self.extractor.extract([crop])  # (1, 512)
        return int(self.km.predict(emb)[0])

    def predict(self, frame: np.ndarray, track) -> int:
        """Predict team_id, cache kết quả (chỉ chạy OSNet 1 lần per track_id)."""
        if track.track_id in self._cache:
            return self._cache[track.track_id]

        raw = self._predict_raw(frame, track)
        self._cache[track.track_id] = raw
        return raw

    def predict_proba(self, frame: np.ndarray, track) -> tuple[int, float]:
        """
        Predict team_id kèm confidence score.

        Confidence dựa trên khoảng cách giữa 2 centroid:
          - conf ≈ 1.0 : nằm rất gần 1 centroid, xa centroid kia
          - conf = 0.5  : nằm giữa 2 centroid (không chắc chắn)
        """
        x1, y1, x2, y2 = [int(v) for v in track.bbox]
        crop = frame[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0:
            return -1, 0.0

        emb   = self.extractor.extract([crop])   # (1, 512)
        dists = self.km.transform(emb)[0]        # [dist_to_c0, dist_to_c1]

        team_id = int(np.argmin(dists))

        # Cache khoảng cách giữa 2 centroid (tính 1 lần)
        if not hasattr(self, "_centroid_gap"):
            self._centroid_gap = float(np.linalg.norm(
                self.km.cluster_centers_[0] - self.km.cluster_centers_[1]
            ))

        # Tính confidence từ margin giữa 2 khoảng cách
        margin = abs(dists[1] - dists[0])
        conf   = 0.5 + margin / (2 * self._centroid_gap)
        conf   = float(np.clip(conf, 0.5, 1.0))

        return team_id, conf

    def assign_teams(self, frame: np.ndarray, tracks) -> dict:
        """
        Phân loại team cho tất cả tracks.

        Goalkeeper: gán team dựa vào vị trí nửa sân (trái/phải).
        Player:     gán team dựa vào KMeans embedding.

        Returns:
            {track_id: {"team": 0|1, "conf": 0.0–1.0}}
        """
        result = {}
        for t in tracks:
            # Thủ môn → gán theo vị trí nửa sân
            if t.class_name == "goalkeeper":
                cx = (t.bbox[0] + t.bbox[2]) / 2
                team_id = 0 if cx < frame.shape[1] / 2 else 1
                result[t.track_id] = {"team": team_id, "conf": 1.0}
                continue

            # Chỉ phân loại player
            if t.class_name not in PLAYER_CLASSES:
                continue

            team_id, conf = self.predict_proba(frame, t)
            result[t.track_id] = {"team": team_id, "conf": conf}

        return result
