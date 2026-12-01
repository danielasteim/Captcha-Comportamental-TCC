import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


class Features:
    def __init__(self, eps: float = 1e-9):
        self.eps = eps

    MIN_DT = 0.001

    WINDOW_WIDTH = 500
    WINDOW_HEIGHT = 400

    CHECKBOX_CENTER_X = 172.0
    CHECKBOX_CENTER_Y = 204.0
    CHECKBOX_WIDTH = 136.0

    def _compute_diagonal(self, session: dict) -> float:
        window_size = session.get("window_size", {})
        width = window_size.get("width", self.WINDOW_WIDTH)
        height = window_size.get("height", self.WINDOW_HEIGHT)
        diagonal = math.hypot(width, height)
        return diagonal if diagonal > self.eps else self.eps

    def _geometria_alvo(self, session: dict):
        target = session.get("target")
        if target:
            return target["center_x"], target["center_y"], target["width"]
        return self.CHECKBOX_CENTER_X, self.CHECKBOX_CENTER_Y, self.CHECKBOX_WIDTH

    def _cortar_eventos_apos_clique(self, s: dict) -> None:
        instante_clique = s.get("click_data", {}).get("click_timestamp")
        timestamps = s.get("timestamps", [])
        movimentos = s.get("mouse_movements", [])
        if instante_clique is None or len(timestamps) != len(movimentos):
            return
        corte = sum(1 for t in timestamps if t <= instante_clique)
        if corte == len(timestamps):
            return
        s["mouse_movements"] = movimentos[:corte]
        s["timestamps"] = timestamps[:corte]
        pontos = s["mouse_movements"]
        s["distance_traveled"] = sum(
            math.hypot(pontos[i]["x"] - pontos[i - 1]["x"], pontos[i]["y"] - pontos[i - 1]["y"])
            for i in range(1, len(pontos))
        )

    def normalize_session(self, session: dict) -> dict:
        diagonal = self._compute_diagonal(session)
        s = json.loads(json.dumps(session))
        self._cortar_eventos_apos_clique(s)

        for m in s.get("mouse_movements", []):
            m["x"] = m["x"] / diagonal
            m["y"] = m["y"] / diagonal

        s["velocities"] = [v / diagonal for v in s.get("velocities", [])]
        s["accelerations"] = [a / diagonal for a in s.get("accelerations", [])]

        if "distance_traveled" in s:
            s["distance_traveled"] = s["distance_traveled"] / diagonal

        click_data = s.get("click_data", {})
        if "click_position" in click_data:
            cx, cy = click_data["click_position"]
            click_data["click_position"] = [cx / diagonal, cy / diagonal]

        metrics = s.get("metrics", {})
        for key in ("total_distance", "avg_velocity", "max_velocity",
                    "avg_acceleration", "max_acceleration"):
            if key in metrics:
                metrics[key] = metrics[key] / diagonal

        s["_diagonal"] = diagonal
        return s

    def _clean_kinematic_sequence(self, session: dict):
        movements = session.get("mouse_movements", [])
        timestamps = session.get("timestamps", [])
        if not movements or len(movements) != len(timestamps):
            return np.array([]), np.array([]), np.array([])

        xs, ys, ts = [], [], []
        last_t = None
        for m, t in zip(movements, timestamps):
            if last_t is None or (t - last_t) >= self.MIN_DT:
                xs.append(m["x"])
                ys.append(m["y"])
                ts.append(t)
                last_t = t
        return np.array(xs), np.array(ys), np.array(ts)

    def _velocity_series(self, session: dict) -> np.ndarray:
        xs, ys, ts = self._clean_kinematic_sequence(session)
        if xs.size < 2:
            return np.array([])
        dist = np.hypot(np.diff(xs), np.diff(ys))
        dt = np.diff(ts)
        return dist / dt

    def _velocity_times(self, session: dict) -> np.ndarray:
        _, _, ts = self._clean_kinematic_sequence(session)
        return ts[1:] if ts.size >= 2 else np.array([])

    def _acceleration_series(self, session: dict) -> np.ndarray:
        velocity = self._velocity_series(session)
        vel_times = self._velocity_times(session)
        if velocity.size < 2:
            return np.array([])
        return np.diff(velocity) / np.diff(vel_times)

    def _acceleration_times(self, session: dict) -> np.ndarray:
        vel_times = self._velocity_times(session)
        return vel_times[1:] if vel_times.size >= 2 else np.array([])

    def _feature_num_movements(self, session: dict) -> float:
        return float(len(session.get("mouse_movements", [])))

    def _feature_total_time(self, session: dict) -> float:
        return float(session.get("total_time", 0.0))

    def _feature_time_to_click(self, session: dict) -> float:
        return float(session.get("click_data", {}).get("time_to_click", 0.0))

    def _feature_total_distance_norm(self, session: dict) -> float:
        return float(session.get("distance_traveled", 0.0))

    def _feature_ratio(self, session: dict) -> float:
        movements = session.get("mouse_movements", [])
        total_distance_norm = self._feature_total_distance_norm(session)
        if len(movements) < 2:
            return 1.0
        x0, y0 = movements[0]["x"], movements[0]["y"]
        x1, y1 = movements[-1]["x"], movements[-1]["y"]
        straight_dist = math.hypot(x1 - x0, y1 - y0)
        if straight_dist <= self.eps:
            straight_dist = self.eps
        return total_distance_norm / straight_dist

    def _feature_click_center_distance(self, session: dict) -> float:
        click_pos = session.get("click_data", {}).get("click_position")
        if click_pos is None:
            return 0.0
        diagonal = self._compute_diagonal(session)
        center_x, center_y, _ = self._geometria_alvo(session)
        center_x_norm = center_x / diagonal
        center_y_norm = center_y / diagonal
        return math.hypot(click_pos[0] - center_x_norm, click_pos[1] - center_y_norm)

    def _feature_reaction_time_fitts_residual(self, session: dict) -> float:
        movements = session.get("mouse_movements", [])
        time_to_click = self._feature_time_to_click(session)
        if not movements:
            return time_to_click

        diagonal = self._compute_diagonal(session)
        center_x, center_y, width = self._geometria_alvo(session)
        center_x_norm = center_x / diagonal
        center_y_norm = center_y / diagonal
        width_norm = width / diagonal

        x0, y0 = movements[0]["x"], movements[0]["y"]
        d = math.hypot(x0 - center_x_norm, y0 - center_y_norm)

        index_of_difficulty = math.log2(d / width_norm + 1.0)
        return time_to_click - index_of_difficulty

    def _feature_avg_velocity_norm(self, session: dict) -> float:
        velocities = self._velocity_series(session)
        return float(np.mean(velocities)) if velocities.size else 0.0

    def _feature_std_velocity_norm(self, session: dict) -> float:
        velocities = self._velocity_series(session)
        return float(np.std(velocities)) if velocities.size else 0.0

    def _feature_max_velocity_norm(self, session: dict) -> float:
        velocities = self._velocity_series(session)
        return float(np.max(velocities)) if velocities.size else 0.0

    def _feature_avg_acceleration_norm(self, session: dict) -> float:
        accelerations = self._acceleration_series(session)
        return float(np.mean(accelerations)) if accelerations.size else 0.0

    def _feature_std_acceleration_norm(self, session: dict) -> float:
        accelerations = self._acceleration_series(session)
        return float(np.std(accelerations)) if accelerations.size else 0.0

    def _feature_max_acceleration_norm(self, session: dict) -> float:
        accelerations = self._acceleration_series(session)
        return float(np.max(np.abs(accelerations))) if accelerations.size else 0.0

    def _jerk(self, session: dict) -> np.ndarray:
        accelerations = self._acceleration_series(session)
        acc_times = self._acceleration_times(session)
        if accelerations.size < 2:
            return np.array([])
        da = np.diff(accelerations)
        dt = np.diff(acc_times)
        return np.abs(da / dt)

    def _feature_jerk_mean(self, session: dict) -> float:
        jerk = self._jerk(session)
        return float(np.mean(jerk)) if jerk.size else 0.0

    def _feature_jerk_std(self, session: dict) -> float:
        jerk = self._jerk(session)
        return float(np.std(jerk)) if jerk.size else 0.0

    def _feature_click_offset_norm(self, session: dict) -> float:
        movements = session.get("mouse_movements", [])
        click_pos = session.get("click_data", {}).get("click_position")
        if click_pos is None or not movements:
            return 0.0
        last_x, last_y = movements[-1]["x"], movements[-1]["y"]
        return math.hypot(click_pos[0] - last_x, click_pos[1] - last_y)

    def _feature_avg_time_between_movements(self, session: dict) -> float:
        _, _, ts = self._clean_kinematic_sequence(session)
        if ts.size < 2:
            return 0.0
        return float(np.mean(np.diff(ts)))

    def _feature_std_time_between_movements(self, session: dict) -> float:
        _, _, ts = self._clean_kinematic_sequence(session)
        if ts.size < 2:
            return 0.0
        return float(np.std(np.diff(ts)))

    def _shannon_entropy(self, values: np.ndarray, bins: int = 20) -> float:
        values = np.asarray(values, dtype=float)
        if values.size < 2:
            return 0.0
        counts, _ = np.histogram(values, bins=bins)
        total = counts.sum()
        if total == 0:
            return 0.0
        p = counts / total
        p = p[p > 0]
        return float(-np.sum(p * np.log2(p)))

    def _feature_jerk_medio(self, session: dict) -> float:
        jerk = self._jerk(session)
        return float(np.mean(jerk)) if jerk.size else 0.0

    def _feature_jerk_dp(self, session: dict) -> float:
        jerk = self._jerk(session)
        return float(np.std(jerk)) if jerk.size else 0.0

    def _feature_razao_trajetoria(self, session: dict) -> float:
        movements = session.get("mouse_movements", [])
        if len(movements) < 2:
            return 1.0

        total_distance_norm = self._feature_total_distance_norm(session)
        x0, y0 = movements[0]["x"], movements[0]["y"]
        x1, y1 = movements[-1]["x"], movements[-1]["y"]
        straight_dist = math.hypot(x1 - x0, y1 - y0)
        if straight_dist <= self.eps:
            straight_dist = self.eps
        return total_distance_norm / straight_dist

    def _feature_entropia_velocidade(self, session: dict) -> float:
        velocities = self._velocity_series(session)
        return self._shannon_entropy(velocities, bins=20)

    def _curvature_series(self, session: dict) -> np.ndarray:
        movements = session.get("mouse_movements", [])
        if len(movements) < 3:
            return np.array([])

        pts = np.array([[m["x"], m["y"]] for m in movements])
        v1 = pts[1:-1] - pts[:-2]
        v2 = pts[2:] - pts[1:-1]
        norms1 = np.linalg.norm(v1, axis=1)
        norms2 = np.linalg.norm(v2, axis=1)
        valid = (norms1 > self.eps) & (norms2 > self.eps)
        if not np.any(valid):
            return np.array([])

        dot = np.sum(v1[valid] * v2[valid], axis=1)
        cos_theta = np.clip(dot / (norms1[valid] * norms2[valid]), -1.0, 1.0)
        return np.arccos(cos_theta)

    def _feature_curvatura_media(self, session: dict) -> float:
        theta = self._curvature_series(session)
        return float(np.mean(theta)) if theta.size else 0.0

    def _feature_curvatura_dp(self, session: dict) -> float:
        theta = self._curvature_series(session)
        return float(np.std(theta)) if theta.size else 0.0

    def _feature_taxa_retrocesso(self, session: dict) -> float:
        movements = session.get("mouse_movements", [])
        n = len(movements)
        if n < 3:
            return 0.0

        xs = np.array([m["x"] for m in movements])
        ys = np.array([m["y"] for m in movements])
        dx = np.diff(xs)
        dy = np.diff(ys)

        inversion = (dx[1:] * dx[:-1] < 0) | (dy[1:] * dy[:-1] < 0)
        n_retrocessos = int(np.sum(inversion))
        return n_retrocessos / n

    def _feature_tempo_reacao(self, session: dict) -> float:
        timestamps = session.get("timestamps", [])
        click_timestamp = session.get("click_data", {}).get("click_timestamp")
        if not timestamps or click_timestamp is None:
            return 0.0
        return float(click_timestamp - timestamps[0])

    def _feature_dist_clique(self, session: dict) -> float:
        click_pos = session.get("click_data", {}).get("click_position")
        if click_pos is None:
            return 0.0
        diagonal = self._compute_diagonal(session)
        center_x, center_y, _ = self._geometria_alvo(session)
        center_x_norm = center_x / diagonal
        center_y_norm = center_y / diagonal
        return math.hypot(click_pos[0] - center_x_norm, click_pos[1] - center_y_norm)

    def _feature_vel_aproximacao(self, session: dict) -> float:
        velocities = self._velocity_series(session)
        if velocities.size == 0:
            return 0.0
        k = min(5, velocities.size)
        vel_aproximacao_abs = float(np.mean(velocities[-k:]))
        vel_media = float(np.mean(velocities))
        if abs(vel_media) <= self.eps:
            return 0.0
        return vel_aproximacao_abs / vel_media

    def _feature_dp_temporal(self, session: dict) -> float:
        _, _, ts = self._clean_kinematic_sequence(session)
        if ts.size < 2:
            return 0.0
        return float(np.std(np.diff(ts)))

    def _feature_entropia_temporal(self, session: dict) -> float:
        _, _, ts = self._clean_kinematic_sequence(session)
        if ts.size < 2:
            return 0.0
        delta_t = np.diff(ts)
        return self._shannon_entropy(delta_t, bins=20)

    def extract_features(self, normalized_session: dict) -> dict:
        return {
            "num_movements": self._feature_num_movements(normalized_session),
            "total_time": self._feature_total_time(normalized_session),
            "time_to_click": self._feature_time_to_click(normalized_session),
            "reaction_time_fitts_residual": self._feature_reaction_time_fitts_residual(normalized_session),
            "total_distance_norm": self._feature_total_distance_norm(normalized_session),
            "ratio": self._feature_ratio(normalized_session),
            "avg_velocity_norm": self._feature_avg_velocity_norm(normalized_session),
            "std_velocity_norm": self._feature_std_velocity_norm(normalized_session),
            "max_velocity_norm": self._feature_max_velocity_norm(normalized_session),
            "avg_acceleration_norm": self._feature_avg_acceleration_norm(normalized_session),
            "std_acceleration_norm": self._feature_std_acceleration_norm(normalized_session),
            "max_acceleration_norm": self._feature_max_acceleration_norm(normalized_session),
            "jerk_mean": self._feature_jerk_mean(normalized_session),
            "jerk_std": self._feature_jerk_std(normalized_session),
            "click_offset_norm": self._feature_click_offset_norm(normalized_session),
            "click_center_distance": self._feature_click_center_distance(normalized_session),
            "avg_time_between_movements": self._feature_avg_time_between_movements(normalized_session),
            "std_time_between_movements": self._feature_std_time_between_movements(normalized_session),
            "jerk_medio": self._feature_jerk_medio(normalized_session),
            "jerk_dp": self._feature_jerk_dp(normalized_session),
            "razao_trajetoria": self._feature_razao_trajetoria(normalized_session),
            "entropia_velocidade": self._feature_entropia_velocidade(normalized_session),
            "curvatura_media": self._feature_curvatura_media(normalized_session),
            "curvatura_dp": self._feature_curvatura_dp(normalized_session),
            "taxa_retrocesso": self._feature_taxa_retrocesso(normalized_session),
            "tempo_reacao": self._feature_tempo_reacao(normalized_session),
            "dist_clique": self._feature_dist_clique(normalized_session),
            "vel_aproximacao": self._feature_vel_aproximacao(normalized_session),
            "dp_temporal": self._feature_dp_temporal(normalized_session),
            "entropia_temporal": self._feature_entropia_temporal(normalized_session),
        }

    def transform(self, session: dict) -> pd.Series:
        normalized = self.normalize_session(session)
        features = self.extract_features(normalized)
        return pd.Series(features)

    def transform_batch(self, sessions: list) -> pd.DataFrame:
        rows = [self.transform(s) for s in sessions]
        return pd.DataFrame(rows)

    def transform_batch_from_dir(self, directory: str, pattern: str = "*.json") -> pd.DataFrame:
        sessions, session_ids = [], []
        for path in sorted(Path(directory).glob(pattern)):
            with open(path, "r", encoding="utf-8") as f:
                session = json.load(f)
            sessions.append(session)
            session_ids.append(session.get("session_id", path.stem))

        df = self.transform_batch(sessions)
        df.insert(0, "session_id", session_ids)
        return df


class Winsorizador:
    def __init__(self, percentil_inferior: float = 0.005, percentil_superior: float = 0.995):
        self.percentil_inferior = percentil_inferior
        self.percentil_superior = percentil_superior
        self.limites_inferiores_ = None
        self.limites_superiores_ = None
        self.colunas_ = None

    def ajustar(self, X: pd.DataFrame) -> "Winsorizador":
        self.colunas_ = list(X.columns)
        self.limites_inferiores_ = X.quantile(self.percentil_inferior)
        self.limites_superiores_ = X.quantile(self.percentil_superior)
        return self

    def transformar(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.limites_inferiores_ is None or self.limites_superiores_ is None:
            raise RuntimeError("Winsorizador não foi ajustado (chame ajustar() antes).")
        X = X[self.colunas_].copy()
        return X.clip(lower=self.limites_inferiores_, upper=self.limites_superiores_, axis=1)

    def ajustar_transformar(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.ajustar(X).transformar(X)

    def salvar(self, caminho: str) -> None:
        import joblib
        joblib.dump(self, caminho)

    @staticmethod
    def carregar(caminho: str) -> "Winsorizador":
        import joblib
        return joblib.load(caminho)
