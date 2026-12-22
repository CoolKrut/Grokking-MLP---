from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.metrics import (
    check_ipr_window_overlap,
    compute_layer_ipr_summary,
    compute_phase_alignment,
    prune_to_top1_harmonic,
)
from src.model import ModularDataset, ModularMLP, build_analytic_model, make_modular_dataset


# Это структура конфигурации со всеми гиперпараметрами одного запуска
@dataclass
class RunConfig:
    experiment_name: str
    variant_name: str
    p: int = 97
    alpha: float = 0.30
    width: int = 512
    operation: str = "add"
    parametrization: str = "code"
    tie_uv: bool = False
    symmetrize_split: bool = False
    init_scale: float = 1.0
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1.0
    epochs: int = 5000
    eval_every: int = 10
    seed: int = 0
    split_seed: int = 1000
    init_seed: int = 0
    device: str = "auto"
    save_weights: bool = False
    analytic_phase_draws: int = 10

    # Эта функция формирует уникальный идентификатор запуска по варианту и сиду
    @property
    def run_id(self) -> str:
        return f"{self.variant_name}_seed{self.seed}"


# Эта функция выбирает доступное устройство для расчётов (cuda, mps или cpu)
def select_device(requested: str = "auto") -> torch.device:
    req = requested.lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req in ("cpu", "mps", "cuda"):
        return torch.device(req)
    raise ValueError(f"Unsupported device '{requested}'. Expected auto|cpu|mps|cuda.")


# Эта функция оценивает точность на train, полном test, строгом test и MSE на test
@torch.no_grad()
def _evaluate(model: ModularMLP, ds: ModularDataset, y_test_oh: torch.Tensor) -> tuple[float, float, float, float]:
    model.eval()
    train_acc = float((model(ds.X_train).argmax(dim=1) == ds.Y_train).float().mean().item())
    logits_te = model(ds.X_test)
    correct_te = logits_te.argmax(dim=1) == ds.Y_test
    test_acc = float(correct_te.float().mean().item())
    test_acc_strict = float(correct_te[ds.strict_test_mask].float().mean().item()) if ds.strict_test_mask.any() else float("nan")  # точность без зеркал
    test_loss = float(F.mse_loss(logits_te, y_test_oh).item())
    return train_acc, test_acc, test_acc_strict, test_loss


# Эта функция записывает параметры и итоговые метрики запуска в локальный MLflow
def log_result_to_mlflow(result: dict[str, Any], mlflow_dir: Path) -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow  # ленивый импорт

    mlflow_dir.mkdir(parents=True, exist_ok=True)
    db_path = (mlflow_dir / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")  # база SQLite
    mlflow.set_experiment(result["config"]["experiment_name"])

    scalar_keys = [
        "elapsed_sec", "final_train_loss", "final_test_loss",
        "final_train_acc", "final_test_acc", "final_test_acc_strict",
        "final_ipr_fft_mean", "final_ipr_rfft_mean", "final_ipr_fft_nodc_mean",
        "t_mem", "t_grok", "grok_mem_ratio", "ipr_fft_at_grok",
        "pruned_test_acc_no_dc", "phase_clean_frac_all", "phase_lin13_triple_all",
    ]
    with mlflow.start_run(run_name=result["run_id"]):
        mlflow.log_params({k: str(v) for k, v in result["config"].items()})
        metrics = {
            k: float(result[k])
            for k in scalar_keys
            if isinstance(result.get(k), (int, float)) and np.isfinite(result[k])
        }
        if metrics:
            mlflow.log_metrics(metrics)
        mlflow.set_tag("status", result["status"])
        mlflow.set_tag("device_used", result.get("device_used", "cpu"))


# Эта функция заменяет NaN и Inf на None перед сохранением в JSON
def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


# Эта функция оценивает аналитическое решение, усредняя по случайным фазам
def _run_analytic_eval(cfg: RunConfig, ds: ModularDataset, dev: torch.device) -> dict[str, Any]:
    t0 = time.perf_counter()
    y_train_oh = F.one_hot(ds.Y_train, num_classes=cfg.p).to(device=dev, dtype=torch.float32)
    y_test_oh = F.one_hot(ds.Y_test, num_classes=cfg.p).to(device=dev, dtype=torch.float32)
    tr_accs, te_accs, st_accs, tr_losses, te_losses = [], [], [], [], []
    ipr_f, ipr_r, ipr_nd = [], [], []
    stride = max(100, int(cfg.analytic_phase_draws))  # разводка сидов фаз

    for draw in range(cfg.analytic_phase_draws):
        model = build_analytic_model(
            p=cfg.p, width=cfg.width, operation=cfg.operation,
            parametrization=cfg.parametrization, phase_seed=cfg.init_seed * stride + draw,
        ).to(dev)
        tr_a, te_a, st_a, te_l = _evaluate(model, ds, y_test_oh)
        with torch.no_grad():
            tr_l = float(F.mse_loss(model(ds.X_train), y_train_oh).item())
        tr_accs.append(tr_a); te_accs.append(te_a); st_accs.append(st_a)
        tr_losses.append(tr_l); te_losses.append(te_l)
        ipr_s = compute_layer_ipr_summary(*model.get_uvw_numpy())
        ipr_f.append(ipr_s["ipr_fft_mean"]); ipr_r.append(ipr_s["ipr_rfft_mean"]); ipr_nd.append(ipr_s["ipr_fft_nodc_mean"])

    return {
        "run_id": cfg.run_id, "status": "ok", "device_used": str(dev),
        "elapsed_sec": time.perf_counter() - t0, "config": asdict(cfg),
        "final_train_loss": float(np.mean(tr_losses)), "final_test_loss": float(np.mean(te_losses)),
        "final_train_acc": float(np.mean(tr_accs)), "final_test_acc": float(np.mean(te_accs)),
        "final_test_acc_strict": float(np.mean(st_accs)),
        "final_ipr_fft_mean": float(np.mean(ipr_f)), "final_ipr_rfft_mean": float(np.mean(ipr_r)),
        "final_ipr_fft_nodc_mean": float(np.mean(ipr_nd)),
        "t_mem": None, "t_grok": None, "grok_mem_ratio": None, "ipr_fft_at_grok": None, "history": {},
    }


# Эта функция выполняет один полный запуск обучения, пост-анализ и сохранение логов
def train_single_run(
    cfg: RunConfig,
    output_dir: Path,
    mlflow_dir: Path | None = None,
    save_weights: bool | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    do_save_weights = cfg.save_weights if save_weights is None else save_weights

    dev = select_device(cfg.device)
    torch.manual_seed(cfg.init_seed)  # фиксация сидов
    np.random.seed(cfg.init_seed)

    ds = make_modular_dataset(
        p=cfg.p, alpha=cfg.alpha, operation=cfg.operation,
        split_seed=cfg.split_seed, symmetrize_split=cfg.symmetrize_split, device=dev,
    )

    if cfg.optimizer.lower() == "analytic":
        result = _run_analytic_eval(cfg, ds, dev)  # ветка аналитики
        (output_dir / f"{cfg.run_id}.json").write_text(json.dumps(_sanitize_json(result), indent=2), encoding="utf-8")
        if mlflow_dir is not None:
            log_result_to_mlflow(result, mlflow_dir)
        return result

    model = ModularMLP(
        p=cfg.p, width=cfg.width, parametrization=cfg.parametrization,
        tie_uv=cfg.tie_uv, init_scale=cfg.init_scale, init_seed=cfg.init_seed,
    ).to(dev)

    opt_name = cfg.optimizer.lower()
    if opt_name == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.98), eps=1e-8  # канонический AdamW
        )
    elif opt_name == "gd":
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, momentum=0.0)  # чистый GD
    else:
        raise ValueError(f"Unsupported optimizer '{cfg.optimizer}'.")

    criterion = nn.MSELoss()
    y_train_oh = F.one_hot(ds.Y_train, num_classes=cfg.p).to(device=dev, dtype=torch.float32)
    y_test_oh = F.one_hot(ds.Y_test, num_classes=cfg.p).to(device=dev, dtype=torch.float32)

    history: dict[str, list[float | int]] = {
        k: []
        for k in (
            "epoch", "train_loss", "test_loss", "train_acc", "test_acc", "test_acc_strict",
            "w1_rms", "w2_rms", "grad1_norm", "ipr_fft_mean", "ipr_rfft_mean", "ipr_fft_nodc_mean",
        )
    }

    t_mem: int | None = None
    t_grok: int | None = None
    ipr_fft_at_grok: float | None = None
    status = "ok"
    diverged_epoch: int | None = None
    t0 = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(ds.X_train), y_train_oh)

        loss_val = float(loss.detach().item())
        if not np.isfinite(loss_val) or loss_val > 1e6:  # детектор расходимости
            status, diverged_epoch = "diverged", epoch
            break

        loss.backward()
        should_eval = (epoch == 1) or (epoch % cfg.eval_every == 0) or (epoch == cfg.epochs)
        g1_norm = 0.0
        if should_eval:
            p1 = model.u_weight if model.tie_uv else model.fc1.weight
            if p1.grad is not None:
                g1_norm = float(p1.grad.detach().norm().item())  # норма градиента

        optimizer.step()

        if should_eval:
            tr_acc, te_acc, te_strict, te_loss = _evaluate(model, ds, y_test_oh)
            if not np.isfinite(te_loss) or te_loss > 1e6:  # расходимость на тесте
                status, diverged_epoch = "diverged", epoch
                break

            U, V, W = model.get_uvw_numpy()
            w1_rms, w2_rms = model.weight_rms()
            ipr_s = compute_layer_ipr_summary(U, V, W)

            history["epoch"].append(epoch)
            history["train_loss"].append(loss_val)
            history["test_loss"].append(te_loss)
            history["train_acc"].append(tr_acc)
            history["test_acc"].append(te_acc)
            history["test_acc_strict"].append(te_strict)
            history["w1_rms"].append(w1_rms)
            history["w2_rms"].append(w2_rms)
            history["grad1_norm"].append(g1_norm)
            history["ipr_fft_mean"].append(ipr_s["ipr_fft_mean"])
            history["ipr_rfft_mean"].append(ipr_s["ipr_rfft_mean"])
            history["ipr_fft_nodc_mean"].append(ipr_s["ipr_fft_nodc_mean"])

            if t_mem is None and tr_acc >= 0.99:  # фиксация t_mem
                t_mem = epoch
            if t_grok is None and te_acc >= 0.99:  # фиксация t_grok
                t_grok = epoch
                ipr_fft_at_grok = ipr_s["ipr_fft_mean"]

    result: dict[str, Any] = {
        "run_id": cfg.run_id, "status": status, "diverged_epoch": diverged_epoch,
        "device_used": str(dev), "elapsed_sec": time.perf_counter() - t0, "config": asdict(cfg),
        "t_mem": t_mem, "t_grok": t_grok,
        "grok_mem_ratio": (float(t_grok) / float(t_mem)) if (t_grok and t_mem) else None,
        "ipr_fft_at_grok": ipr_fft_at_grok,
        "n_train": int(len(ds.Y_train)), "n_test": int(len(ds.Y_test)),
        "n_test_strict": int(ds.strict_test_mask.sum().item()), "history": history,
    }

    if status == "ok" and history["epoch"]:
        U, V, W = model.get_uvw_numpy()
        phases = compute_phase_alignment(U, V, W, operation=cfg.operation, threshold_rad=0.3)  # проверка фаз
        pruned = prune_to_top1_harmonic(model, keep_dc=False).to(dev)  # сжатие до 1 гармоники
        _, p_te, p_st, _ = _evaluate(pruned, ds, y_test_oh)
        win_fft = check_ipr_window_overlap(np.array(history["epoch"]), np.array(history["ipr_fft_mean"]), t_grok)  # окно 10-90% IPR

        result.update({
            "final_train_loss": history["train_loss"][-1],
            "final_test_loss": history["test_loss"][-1],
            "final_train_acc": history["train_acc"][-1],
            "final_test_acc": history["test_acc"][-1],
            "final_test_acc_strict": history["test_acc_strict"][-1],
            "final_w1_rms": history["w1_rms"][-1],
            "final_w2_rms": history["w2_rms"][-1],
            "final_ipr_fft_mean": history["ipr_fft_mean"][-1],
            "final_ipr_rfft_mean": history["ipr_rfft_mean"][-1],
            "final_ipr_fft_nodc_mean": history["ipr_fft_nodc_mean"][-1],
            "ipr_window_fft": win_fft,
            "pruned_test_acc_no_dc": p_te,
            "pruned_test_acc_strict_no_dc": p_st,
            "phase_clean_frac_all": phases["clean_frac_lt_thresh_all"],
            "phase_freq_match_all": phases["freq_match_frac_all"],
            "phase_lin13_triple_all": phases["lin13_triple_match_frac_all"],
        })
        if do_save_weights:
            np.savez_compressed(output_dir / f"{cfg.run_id}_weights.npz", U=U, V=V, W=W)  # сохранение весов

    (output_dir / f"{cfg.run_id}.json").write_text(json.dumps(_sanitize_json(result), indent=2), encoding="utf-8")
    if mlflow_dir is not None:
        log_result_to_mlflow(result, mlflow_dir)
    return result
