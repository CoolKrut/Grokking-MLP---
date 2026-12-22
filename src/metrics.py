from __future__ import annotations

import copy
import math
import numpy as np

from src.model import ModularMLP, OPERATION_COEFFS


# Эта функция приводит угол в радианах к интервалу [-pi, pi)
def wrap_to_pi(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


# Эта функция сворачивает частоту k mod p в диапазон rfft и возвращает знак фазы
def fold_frequency(k: int, p: int) -> tuple[int, int]:
    r = int(k) % int(p)
    return (r, 1) if r <= p // 2 else (p - r, -1)  # свёртка и знак


# Эта функция считает Inverse Participation Ratio (IPR) по строкам матрицы через fft или rfft
def compute_ipr(
    W_rows: np.ndarray,
    mode: str = "fft",
    exclude_dc: bool = False,
    r: int = 2,
) -> np.ndarray:
    arr = np.asarray(W_rows, dtype=np.float64)
    if mode == "fft":
        spec = np.abs(np.fft.fft(arr, axis=-1))  # двустороннее БПФ
    elif mode == "rfft":
        spec = np.abs(np.fft.rfft(arr, axis=-1))  # одностороннее БПФ
    else:
        raise ValueError(f"mode must be 'fft' or 'rfft', got '{mode}'")

    if exclude_dc:
        spec = spec.copy()
        spec[..., 0] = 0.0  # обнуление DC-частоты

    norm = np.sqrt(np.sum(spec ** 2, axis=-1, keepdims=True))
    safe = norm > 1e-12  # защита от нуля
    normalized = np.divide(spec, np.where(safe, norm, 1.0))
    ipr = np.sum(normalized ** (2 * r), axis=-1)
    return np.where(safe.squeeze(-1), ipr, 0.0)


# Эта функция считает средний IPR по матрицам U, V и W.T для fft и rfft
def compute_layer_ipr_summary(U: np.ndarray, V: np.ndarray, W: np.ndarray) -> dict[str, float]:
    Wt = W.T  # транспонируем выходной слой
    out: dict[str, float] = {}
    for mode in ("fft", "rfft"):
        for exclude_dc, suffix in ((False, ""), (True, "_nodc")):
            iu = float(np.mean(compute_ipr(U, mode=mode, exclude_dc=exclude_dc)))
            iv = float(np.mean(compute_ipr(V, mode=mode, exclude_dc=exclude_dc)))
            iw = float(np.mean(compute_ipr(Wt, mode=mode, exclude_dc=exclude_dc)))
            out[f"ipr_{mode}{suffix}_mean"] = (iu + iv + iw) / 3.0
    return out


# Эта функция выделяет маску сильных нейронов по инвариантной энергии их весов
def strong_neuron_mask(U: np.ndarray, V: np.ndarray, W: np.ndarray, rel_threshold: float = 0.10) -> np.ndarray:
    u_sq = np.sum(np.asarray(U, dtype=np.float64) ** 2, axis=1)
    v_sq = np.sum(np.asarray(V, dtype=np.float64) ** 2, axis=1)
    w_norm = np.linalg.norm(np.asarray(W, dtype=np.float64), axis=0)
    energy = w_norm * (u_sq + v_sq)  # энергия нейрона
    max_e = float(np.max(energy)) if energy.size > 0 else 0.0
    return (energy >= rel_threshold * max_e) if max_e > 1e-12 else np.zeros(U.shape[0], dtype=bool)


# Эта функция находит главные частоты нейронов и проверяет фазовое условие Delta_phi
def compute_phase_alignment(
    U: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
    operation: str = "add",
    threshold_rad: float = 0.3,
) -> dict:
    if operation not in OPERATION_COEFFS:
        raise ValueError(f"Unsupported operation '{operation}'.")
    _, c = OPERATION_COEFFS[operation]

    U = np.asarray(U, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    N, p = U.shape
    if math.gcd(abs(c), p) != 1:
        raise ValueError(f"Frequency mapping requires gcd(|c|, p) == 1, got c={c}, p={p}.")

    fft_u, fft_v, fft_w = np.fft.rfft(U, axis=1), np.fft.rfft(V, axis=1), np.fft.rfft(W.T, axis=1)
    abs_u, abs_v, abs_w = np.abs(fft_u), np.abs(fft_v), np.abs(fft_w)

    omega_u = 1 + np.argmax(abs_u[:, 1:], axis=1)  # главные ненулевые частоты
    omega_v = 1 + np.argmax(abs_v[:, 1:], axis=1)
    omega_w = 1 + np.argmax(abs_w[:, 1:], axis=1)

    idx = np.arange(N)
    has_energy = (abs_u[idx, omega_u] > 1e-10) & (abs_v[idx, omega_v] > 1e-10) & (abs_w[idx, omega_w] > 1e-10)  # отсев нулевых

    expected_v = np.empty(N, dtype=np.int64)
    sign_v = np.empty(N, dtype=np.int64)
    for k in range(N):
        expected_v[k], sign_v[k] = fold_frequency(c * int(omega_u[k]), p)  # ожидаемая частота V

    delta_phi = wrap_to_pi(np.angle(fft_u[idx, omega_u]) + sign_v * np.angle(fft_v[idx, omega_v]) - np.angle(fft_w[idx, omega_w]))  # фазовая невязка
    uv_match = (omega_v == expected_v) & has_energy
    freq_match = (omega_w == omega_u) & uv_match
    phase_ok = freq_match & (np.abs(delta_phi) < threshold_rad)  # проверка порога фаз

    return {
        "n_total": int(N),
        "threshold_rad": float(threshold_rad),
        "clean_frac_lt_thresh_all": float(np.mean(phase_ok)) if N > 0 else 0.0,
        "freq_match_frac_all": float(np.mean(freq_match)) if N > 0 else 0.0,
        "lin13_triple_match_frac_all": float(np.mean(uv_match)) if N > 0 else 0.0,
        "delta_phi_clean": delta_phi,
        "omega_u": omega_u,
        "omega_v": omega_v,
        "omega_w": omega_w,
        "expected_v": expected_v,
        "freq_match_mask": freq_match,
    }


# Эта функция оставляет в каждой строке матрицы только одну главную гармонику
def _keep_top1_harmonic_rows(mat: np.ndarray, keep_dc: bool = False) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    N, p = arr.shape
    spec = np.fft.rfft(arr, axis=1)
    pruned = np.zeros_like(spec)
    top_idx = 1 + np.argmax(np.abs(spec[:, 1:]), axis=1)  # главная частота
    rows = np.arange(N)
    pruned[rows, top_idx] = spec[rows, top_idx]  # оставляем 1 гармонику
    if keep_dc:
        pruned[:, 0] = spec[:, 0]
    return np.fft.irfft(pruned, n=p, axis=1).astype(np.float32)  # обратное БПФ (n=p)


# Эта функция возвращает копию модели, сжатую до одной гармоники на нейрон
def prune_to_top1_harmonic(model: ModularMLP, keep_dc: bool = False) -> ModularMLP:
    pruned = copy.deepcopy(model)
    U, V, W = pruned.get_uvw_numpy()
    U_p = _keep_top1_harmonic_rows(U, keep_dc=keep_dc)
    V_p = U_p.copy() if pruned.tie_uv else _keep_top1_harmonic_rows(V, keep_dc=keep_dc)
    W_p = _keep_top1_harmonic_rows(W.T, keep_dc=keep_dc).T
    pruned.set_uvw_from_numpy(U_p, V_p, W_p)
    return pruned


# Эта функция проверяет попадание момента t_grok в окно 10-90% роста IPR
def check_ipr_window_overlap(epochs: np.ndarray, ipr_series: np.ndarray, t_grok: int | None) -> dict:
    ep = np.asarray(epochs, dtype=np.int64)
    vals = np.asarray(ipr_series, dtype=np.float64)
    ipr_min, ipr_max = float(np.min(vals)), float(np.max(vals))
    gain = ipr_max - ipr_min
    if gain <= 1e-9:
        return {"ipr_min": ipr_min, "ipr_max": ipr_max, "t_ipr_10": None, "t_ipr_90": None, "in_10_90_window": False}
    t_10 = int(ep[int(np.argmax(vals >= ipr_min + 0.10 * gain))])  # порог 10% роста
    t_90 = int(ep[int(np.argmax(vals >= ipr_min + 0.90 * gain))])  # порог 90% роста
    return {
        "ipr_min": ipr_min,
        "ipr_max": ipr_max,
        "t_ipr_10": t_10,
        "t_ipr_90": t_90,
        "in_10_90_window": bool(t_grok is not None and t_10 <= t_grok <= t_90),
    }
