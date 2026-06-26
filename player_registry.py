"""
player_registry.py — Gán tên cầu thủ cho mỗi track_id.

Mỗi khi có track_id mới (cầu thủ mới xuất hiện), registry sẽ chọn 1 tên
từ roster của đội tương ứng. Khi roster cạn, tái sử dụng tên từ track đã mất.

Lưu ý: Tên chỉ mang tính demo — không phải nhận diện cầu thủ thật.
"""

import random
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════════
# ROSTER CẦU THỦ (danh sách tên demo)
# ═══════════════════════════════════════════════════════════════════════════════

TEAM_ROSTERS = {
    0: {
        "players": [
            "Carvajal", "Alexander-Arnold", "Militão", "Rüdiger",
            "Fran García", "Valverde", "Tchouaméni", "Bellingham",
            "Vinícius Jr", "Mbappé",
        ],
        "goalkeeper": "Courtois",
    },
    1: {
        "players": [
            "Ben White", "Saliba", "Gabriel", "Timber",
            "Rice", "Ødegaard", "Zubimendi", "Havertz",
            "Saka", "Martinelli",
        ],
        "goalkeeper": "Raya",
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
# PLAYER NAME REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════

class PlayerNameRegistry:
    """
    Quản lý tên cầu thủ gán cho mỗi track_id.

    Cách hoạt động:
      1. Track mới xuất hiện → chọn tên chưa dùng từ roster
      2. Roster hết tên → lấy lại tên từ track đã biến mất (stale)
      3. Tất cả đều active → random lại từ toàn bộ roster
    """

    def __init__(self, rosters: dict = TEAM_ROSTERS):
        self.rosters   = rosters
        self._registry: dict[int, dict] = {}     # track_id → {"name": ..., "team": ...}
        self._used: dict[int, set] = {           # team_id → set tên đã dùng
            tid: set() for tid in rosters
        }

    def reset(self) -> None:
        """Reset registry — dùng khi xử lý video mới."""
        self._registry = {}
        self._used = {tid: set() for tid in self.rosters}

    # ─── Chọn tên ─────────────────────────────────────────────────────────────

    def _pick_name(self, team_id: int, is_goalkeeper: bool = False,
                   active_track_ids: set = None) -> str:
        """
        Chọn 1 tên cầu thủ cho team_id.

        Ưu tiên:
          1. Tên chưa dùng lần nào
          2. Tên của track đã mất (stale)
          3. Random từ toàn bộ roster
        """
        roster = self.rosters[team_id]

        # Thủ môn → luôn trả về tên cố định
        if is_goalkeeper:
            return roster["goalkeeper"]

        # Bước 1: tên chưa dùng
        available = [n for n in roster["players"] if n not in self._used[team_id]]

        # Bước 2: roster cạn → tìm tên từ track đã mất
        if not available and active_track_ids is not None:
            stale_names = [
                v["name"]
                for tid, v in self._registry.items()
                if v["team"] == team_id
                and v["name"] in roster["players"]
                and tid not in active_track_ids   # Track này đã biến mất
            ]
            available = stale_names

        # Bước 3: vẫn không có → random toàn roster
        if not available:
            available = roster["players"]

        name = random.choice(available)
        self._used[team_id].add(name)
        return name

    # ─── Đăng ký track ────────────────────────────────────────────────────────

    def register(self, track_id: int, team_id: int,
                 is_goalkeeper: bool = False,
                 active_track_ids: set = None) -> str:
        """
        Đăng ký tên cho track_id. Nếu đã có → trả về tên cũ.

        Returns:
            Tên cầu thủ đã gán
        """
        if track_id in self._registry:
            return self._registry[track_id]["name"]

        name = self._pick_name(team_id, is_goalkeeper, active_track_ids)
        self._registry[track_id] = {"name": name, "team": team_id}
        return name

    def get(self, track_id: int) -> Optional[str]:
        """Lấy tên theo track_id, None nếu chưa đăng ký."""
        entry = self._registry.get(track_id)
        return entry["name"] if entry else None

    # ─── Batch registration ───────────────────────────────────────────────────

    def assign_from_team_assignments(self, team_assignments: dict,
                                     tracks, referees) -> None:
        """
        Gán tên cho tất cả tracks sau lần fit đầu tiên.
        Gọi 1 lần duy nhất sau khi TeamClassifier.fit() thành công.
        """
        for t in tracks:
            info = team_assignments.get(t.track_id)
            if info is None or info["team"] == -1:
                continue
            self.register(
                track_id=t.track_id,
                team_id=info["team"],
                is_goalkeeper=(t.class_name == "goalkeeper"),
            )

        # Gán tên "Referee" cho trọng tài
        for r in referees:
            if r.track_id not in self._registry:
                self._registry[r.track_id] = {"name": "Referee", "team": -1}

    def register_new_tracks(self, team_assignments: dict,
                            new_tracks, active_track_ids: set) -> None:
        """
        Gán tên cho track mới xuất hiện (gọi mỗi frame).
        Truyền active_track_ids để có thể tái sử dụng tên từ track đã mất.
        """
        for t in new_tracks:
            info = team_assignments.get(t.track_id)
            if info is None or info["team"] == -1:
                continue
            self.register(
                track_id=t.track_id,
                team_id=info["team"],
                is_goalkeeper=(t.class_name == "goalkeeper"),
                active_track_ids=active_track_ids,
            )
