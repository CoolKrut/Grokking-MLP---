#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import time
from typing import Any

import torch
import yaml

from src.train import RunConfig, log_result_to_mlflow, train_single_run


REPO_ROOT = Path(__file__).resolve().parent


# Эта функция разворачивает YAML-конфиг в список конфигураций RunConfig по сидам
def expand_config(yaml_path: Path, device_override: str | None = None) -> list[RunConfig]:
    raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    blocks = raw["experiments"] if "experiments" in raw else [raw]

    runs: list[RunConfig] = []
    for block in blocks:
        exp_name = block["experiment_name"]
        defaults: dict[str, Any] = dict(block.get("defaults", {}))
        default_seeds: list[int] = list(block.get("seeds", [0, 1, 2]))

        for var in block["variants"]:
            v_params = dict(defaults)
            v_copy = dict(var)
            v_name = v_copy.pop("name")
            v_seeds = v_copy.pop("seeds", default_seeds)
            v_params.update(v_copy)
            save_seed0 = bool(v_params.pop("save_weights_seed0_only", False))

            for seed in v_seeds:
                params = dict(v_params)
                if device_override is not None:
                    params["device"] = device_override
                if save_seed0:
                    params["save_weights"] = int(seed) == 0  # веса только seed 0
                runs.append(RunConfig(
                    experiment_name=exp_name,
                    variant_name=v_name,
                    seed=int(seed),
                    split_seed=1000 + int(seed),  # отдельный сид сплита
                    init_seed=int(seed),
                    **params,
                ))
    return runs


# Эта функция запускает один прогон в дочернем процессе без записи в MLflow
def _worker_run(args: tuple[RunConfig, Path, int]) -> dict[str, Any]:
    cfg, output_root, threads = args
    torch.set_num_threads(max(1, threads))  # ограничение потоков CPU
    return train_single_run(cfg, output_dir=output_root / cfg.experiment_name, mlflow_dir=None)


# Эта функция печатает краткий прогресс завершившегося запуска в терминал
def _print_progress(idx: int, total: int, res: dict[str, Any]) -> None:
    tr, te = res.get("final_train_acc"), res.get("final_test_acc")
    tr_s = f"{tr:.3f}" if isinstance(tr, (int, float)) else "nan"
    te_s = f"{te:.3f}" if isinstance(te, (int, float)) else "nan"
    print(
        f"  ({idx}/{total}) {res['config']['experiment_name']}/{res['run_id']} "
        f"[{res['status']}] tr={tr_s} te={te_s} t_mem={res.get('t_mem')} t_grok={res.get('t_grok')} ({res.get('elapsed_sec', 0.0):.1f}s)",
        flush=True,
    )


# Эта функция разбирает аргументы командной строки и запускает все эксперименты конфига
def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск экспериментов Grokking-MLP по YAML-конфигу.")
    parser.add_argument("--config", type=Path, required=True, help="Путь к YAML-конфигу.")
    parser.add_argument("--device", type=str, default=None, help="Устройство: auto|cpu|mps|cuda.")
    parser.add_argument("--workers", type=int, default=1, help="Число параллельных процессов.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "raw", help="Папка сырых JSON.")
    parser.add_argument("--mlflow-dir", type=Path, default=REPO_ROOT / "results" / "mlruns", help="Папка MLflow.")
    parser.add_argument("--no-mlflow", action="store_true", help="Отключить запись в MLflow.")
    parser.add_argument("--skip-existing", action="store_true", help="Пропускать уже готовые JSON.")
    parser.add_argument("--only", type=str, default=None, help="Фильтр по подстроке в experiment/variant.")
    parser.add_argument("--dry-run", action="store_true", help="Показать список прогонов без запуска.")
    args = parser.parse_args()

    runs = expand_config(args.config, device_override=args.device)
    if args.only:
        runs = [r for r in runs if args.only in f"{r.experiment_name}/{r.variant_name}"]

    if args.dry_run:
        print(f"[DRY-RUN] {args.config.name}: total_runs={len(runs)}")
        for r in runs[:8]:
            print(f"  - {r.experiment_name}/{r.run_id} (opt={r.optimizer}, param={r.parametrization}, N={r.width}, alpha={r.alpha}, lr={r.lr}, wd={r.weight_decay})")
        if len(runs) > 8:
            print(f"  ... (+{len(runs) - 8} runs)")
        return

    todo = [r for r in runs if not (args.skip_existing and (args.output_dir / r.experiment_name / f"{r.run_id}.json").exists())]  # пропуск готовых
    print(f"[{args.config.name}] Total: {len(runs)}, skipped: {len(runs) - len(todo)}, to run: {len(todo)} (workers={args.workers})", flush=True)
    if not todo:
        return

    t0 = time.perf_counter()
    mlflow_dir = None if args.no_mlflow else args.mlflow_dir
    done = 0

    if args.workers <= 1:
        for cfg in todo:  # последовательный запуск
            res = train_single_run(cfg, output_dir=args.output_dir / cfg.experiment_name, mlflow_dir=mlflow_dir)
            done += 1
            _print_progress(done, len(todo), res)
    else:
        threads = max(1, (os.cpu_count() or 4) // args.workers)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:  # параллельный пул
            futs = [pool.submit(_worker_run, (cfg, args.output_dir, threads)) for cfg in todo]
            for fut in as_completed(futs):
                res = fut.result()
                if mlflow_dir is not None:
                    log_result_to_mlflow(res, mlflow_dir)  # безопасная запись MLflow
                done += 1
                _print_progress(done, len(todo), res)

    print(f"[{args.config.name}] Done {done} runs in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
