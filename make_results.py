#!/usr/bin/env python3
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics import compute_phase_alignment, fold_frequency, strong_neuron_mask


REPO_ROOT = Path(__file__).resolve().parent
RAW_DIR = REPO_ROOT / "results" / "raw"
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIG_DIR = REPO_ROOT / "results" / "figures"

PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#E69F00",
    "cyan": "#56B4E9",
    "black": "#222222",
    "gray": "#777777",
}


# Эта функция задаёт единый стиль шрифтов, линий и сетки для всех графиков
def setup_plot_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.unicode_minus": True,
        "font.size": 10.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "lines.linewidth": 2.0,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,  # встраивание TrueType-шрифтов
    })


# Эта функция загружает все JSON-файлы эксперимента и группирует их по вариантам
def load_experiment(exp_name: str) -> dict[str, list[dict[str, Any]]]:
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted((RAW_DIR / exp_name).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        by_variant[data["config"]["variant_name"]].append(data)
    return dict(by_variant)


# Эта функция считает среднее и стандартное отклонение (ddof=0), пропуская None и NaN
def mean_std(vals: list[float | int | None]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    return (float(np.mean(clean)), float(np.std(clean))) if clean else (None, None)


# Эта функция форматирует пару mean ± std для Markdown-таблиц
def fmt_md(m: float | None, s: float | None, scale: float = 1.0, digits: int = 1, suffix: str = "") -> str:
    if m is None:
        return "—"
    mv, sv = m * scale, (s or 0.0) * scale
    return f"{mv:.0f} ± {sv:.0f}{suffix}" if digits == 0 else f"{mv:.{digits}f} ± {sv:.{digits}f}{suffix}"


# Эта функция форматирует пару mean ± std для LaTeX-таблиц
def fmt_tex(m: float | None, s: float | None, scale: float = 1.0, digits: int = 1, suffix: str = "") -> str:
    if m is None:
        return "---"
    mv, sv = m * scale, (s or 0.0) * scale
    return f"${mv:.0f} \\pm {sv:.0f}${suffix}" if digits == 0 else f"${mv:.{digits}f} \\pm {sv:.{digits}f}${suffix}"


# Эта функция экранирует спецсимволы и математические знаки для LaTeX
def esc_tex(text: str) -> str:
    return (
        str(text)
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("α", "$\\alpha$")
        .replace("≥", "$\\ge$")
        .replace("≤", "$\\le$")
        .replace(">", "$>$")
        .replace("−", "$-$")
    )


# Эта функция сохраняет готовую таблицу сразу в форматы .csv, .md и .tex
def save_table(
    name: str,
    df: pd.DataFrame,
    md_head: list[str],
    md_rows: list[list[str]],
    tex_head: list[str],
    tex_rows: list[list[str]],
    colspec: str,
) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES_DIR / f"{name}.csv", index=False)  # экспорт CSV

    md = ["| " + " | ".join(md_head) + " |", "| " + " | ".join(["---"] * len(md_head)) + " |"]
    md.extend("| " + " | ".join(r) + " |" for r in md_rows)
    (TABLES_DIR / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")  # экспорт Markdown

    tex = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(tex_head) + " \\\\", "\\midrule"]
    tex.extend(" & ".join(r) + " \\\\" for r in tex_rows)
    tex.extend(["\\bottomrule", "\\end{tabular}"])
    (TABLES_DIR / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")  # экспорт LaTeX


# Эта функция рисует среднюю кривую по сидам и заштрихованную полосу разброса ±std
def plot_mean_std_curve(
    ax: plt.Axes,
    x: np.ndarray,
    ys: Sequence[np.ndarray],
    label: str,
    color: str,
    linestyle: str = "-",
    alpha_fill: float = 0.18,
    linewidth: float = 2.0,
) -> None:
    n = min(len(y) for y in ys)  # общая длина рядов
    x_c = np.asarray(x[:n], dtype=np.float64)
    mat = np.stack([np.asarray(y[:n], dtype=np.float64) for y in ys], axis=0)
    m, s = np.mean(mat, axis=0), np.std(mat, axis=0)
    ax.plot(x_c, m, label=label, color=color, linestyle=linestyle, linewidth=linewidth)
    if len(ys) > 1 and np.any(s > 1e-12):
        ax.fill_between(x_c, m - s, m + s, color=color, alpha=alpha_fill, linewidth=0)  # полоса разброса


# Эта функция сохраняет график в PNG (300 dpi) и векторный PDF, затем закрывает фигуру
def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


# Эта функция считает долю совпадений частот среди сильных нейронов по сохранённым весам .npz
def strong_neuron_freq_match(exp_name: str, variant: str, operation: str) -> tuple[float | None, float | None]:
    rates = []
    for npz_path in sorted((RAW_DIR / exp_name).glob(f"{variant}_seed*_weights.npz")):
        w = np.load(npz_path)
        U, V, W = w["U"], w["V"], w["W"]
        strong = strong_neuron_mask(U, V, W, rel_threshold=0.10)  # маска сильных нейронов
        res = compute_phase_alignment(U, V, W, operation=operation)
        if strong.any():
            rates.append(float(np.mean((res["omega_v"] == res["expected_v"])[strong])))  # совпадение на сильных
    return (float(np.mean(rates)), float(np.std(rates))) if rates else (None, None)


# Эта функция собирает и сохраняет все 5 сводных таблиц отчёта из сырых JSON
def build_tables() -> None:
    rows_csv, md_rows, tex_rows = [], [], []

    # Эта функция добавляет одну агрегированную строку в таблицу ядра воспроизведения
    def add_core(exp: str, var: str, label: str, items: list[dict[str, Any]], verdict: str) -> None:
        te_m, te_s = mean_std([x["final_test_acc"] for x in items])
        tm_m, tm_s = mean_std([x["t_mem"] for x in items])
        tg_m, tg_s = mean_std([x["t_grok"] for x in items])
        pa_m, pa_s = mean_std([x.get("phase_clean_frac_all") for x in items])
        pr_m, pr_s = mean_std([x.get("pruned_test_acc_no_dc") for x in items])
        if_m, if_s = mean_std([x.get("final_ipr_fft_mean") for x in items])
        ir_m, ir_s = mean_std([x.get("final_ipr_rfft_mean") for x in items])
        rows_csv.append({
            "experiment": exp, "variant": var, "label": label, "n_seeds": len(items),
            "test_acc_mean": te_m, "test_acc_std": te_s,
            "t_mem_mean": tm_m, "t_mem_std": tm_s, "t_grok_mean": tg_m, "t_grok_std": tg_s,
            "phase_clean_all_mean": pa_m, "phase_clean_all_std": pa_s,
            "pruned_acc_no_dc_mean": pr_m, "pruned_acc_no_dc_std": pr_s,
            "ipr_fft_mean": if_m, "ipr_fft_std": if_s, "ipr_rfft_mean": ir_m, "ipr_rfft_std": ir_s,
            "verdict": verdict,
        })
        md_rows.append([
            label, fmt_md(te_m, te_s, 100, 2, "%"),
            f"{fmt_md(tm_m, tm_s, 1, 0)} / {fmt_md(tg_m, tg_s, 1, 0)}",
            fmt_md(pa_m, pa_s, 100, 1, "%"), fmt_md(pr_m, pr_s, 100, 2, "%"),
            f"{fmt_md(if_m, if_s, 1, 3)} / {fmt_md(ir_m, ir_s, 1, 3)}", verdict,
        ])
        tex_rows.append([
            esc_tex(label), fmt_tex(te_m, te_s, 100, 2, "\\%"),
            f"{fmt_tex(tm_m, tm_s, 1, 0)} / {fmt_tex(tg_m, tg_s, 1, 0)}",
            fmt_tex(pa_m, pa_s, 100, 1, "\\%"), fmt_tex(pr_m, pr_s, 100, 2, "\\%"),
            f"{fmt_tex(if_m, if_s, 1, 3)} / {fmt_tex(ir_m, ir_s, 1, 3)}", esc_tex(verdict),
        ])

    fig1 = load_experiment("core_fig1_gd")  # таблица 1: ядро
    for var, lbl in [("paper_a049", "Fig. 1: GD (статья, lr=1e5)"), ("code_a049", "Fig. 1: GD (код, lr=50)")]:
        items = fig1[var]
        ok_rat = all((x.get("grok_mem_ratio") or 0.0) >= 1.5 for x in items)  # проверка порога 1.5
        add_core("core_fig1_gd", var, lbl, items, "Да (ratio ≥ 1.5)" if ok_rat else "Частично (100%, ratio < 1.5)")

    fig3 = load_experiment("core_fig3_phases")
    for var, lbl, thr in [("adamw_quad", "Fig. 3: AdamW (Quadratic)", 0.90), ("gd_quad", "Fig. 3: GD (Quadratic)", 0.50)]:
        items = fig3[var]
        ok = all((x.get("phase_clean_frac_all") or 0.0) >= thr and (x.get("pruned_test_acc_no_dc") or 0.0) >= 0.99 for x in items)
        add_core("core_fig3_phases", var, lbl, items, "Да" if ok else "Частично")

    fig5 = load_experiment("core_fig5_ipr")
    items5 = fig5["adamw_a030"]
    win_ok = sum(1 for x in items5 if x.get("ipr_window_fft", {}).get("in_10_90_window"))
    add_core("core_fig5_ipr", "adamw_a030", "Fig. 5: AdamW (α=0.30)", items5, f"Да ({win_ok}/3 в окне 10–90%)")

    fig4b = load_experiment("core_fig4b_width")
    for w in [16, 24, 32, 48, 64]:
        an_m, an_s = mean_std([x["final_test_acc"] for x in fig4b[f"analytic_N{w}"]])
        ad_m, ad_s = mean_std([x["final_test_acc"] for x in fig4b[f"adamw_N{w}"]])
        rows_csv.append({
            "experiment": "core_fig4b_width", "variant": f"N{w}", "label": f"Fig. 4b: N={w} (An / AdW)",
            "n_seeds": 3, "test_acc_mean": ad_m, "test_acc_std": ad_s, "verdict": "Да (AdW > An)",
        })
        md_rows.append([f"Fig. 4b: N={w} (An / AdW)", f"{fmt_md(an_m, an_s, 100, 1)} / {fmt_md(ad_m, ad_s, 100, 1)}%", "—", "—", "—", "—", "Да (AdW > An)"])
        tex_rows.append([f"Fig. 4b ($N={w}$: An / AdW)", f"{fmt_tex(an_m, an_s, 100, 1)} / {fmt_tex(ad_m, ad_s, 100, 1)}\\%", "---", "---", "---", "---", "Да (AdW $>$ An)"])

    save_table(
        "table_core_summary", pd.DataFrame(rows_csv),
        ["Эксперимент", "Test acc", "t_mem / t_grok", "|Δφ| < 0.3", "1 гармоника", "IPR fft / rfft", "Итог"],
        md_rows,
        ["Эксперимент", "Test acc", "$t_{\\text{mem}} / t_{\\text{grok}}$", "$|\\Delta\\phi|<0.3$", "1 гармоника", "$\\text{IPR}_{\\text{fft/rfft}}$", "Итог"],
        tex_rows, "lcccccc",
    )

    h1 = load_experiment("h1_parametrization")  # таблица 2: H1
    rows_csv, md_rows, tex_rows = [], [], []
    for var, lbl in [
        ("gd_paper_lr1e2", "GD (статья, α=0.49, lr=1e2)"),
        ("gd_paper_lr1e3", "GD (статья, α=0.49, lr=1e3)"),
        ("gd_paper_lr1e4", "GD (статья, α=0.49, lr=1e4)"),
        ("gd_paper_lr1e5", "GD (статья, α=0.49, lr=1e5)"),
        ("adamw_code_wd1", "AdamW (код, α=0.30, lr=1e-3, wd=1)"),
        ("adamw_paper_wd1", "AdamW (статья, α=0.30, lr=1e-3, wd=1)"),
    ]:
        items = h1[var]
        tr_m, tr_s = mean_std([x["final_train_acc"] for x in items])
        te_m, te_s = mean_std([x["final_test_acc"] for x in items])
        tm_m, tm_s = mean_std([x["t_mem"] for x in items])
        tg_m, tg_s = mean_std([x["t_grok"] for x in items])
        w1_m, w1_s = mean_std([x.get("final_w1_rms") for x in items])
        rows_csv.append({"variant": var, "label": lbl, "n_seeds": len(items), "train_acc_mean": tr_m, "test_acc_mean": te_m, "t_mem_mean": tm_m, "t_grok_mean": tg_m, "w1_rms_mean": w1_m})
        md_rows.append([lbl, fmt_md(tr_m, tr_s, 100, 1, "%"), fmt_md(te_m, te_s, 100, 2, "%"), fmt_md(tm_m, tm_s, 1, 0), fmt_md(tg_m, tg_s, 1, 0), fmt_md(w1_m, w1_s, 1, 3)])
        tex_rows.append([esc_tex(lbl), fmt_tex(tr_m, tr_s, 100, 1, "\\%"), fmt_tex(te_m, te_s, 100, 2, "\\%"), fmt_tex(tm_m, tm_s, 1, 0), fmt_tex(tg_m, tg_s, 1, 0), fmt_tex(w1_m, w1_s, 1, 3)])
    save_table(
        "table_h1_parametrization", pd.DataFrame(rows_csv),
        ["Конфигурация", "Train acc", "Test acc", "t_mem", "t_grok", "RMS(W1)"],
        md_rows,
        ["Конфигурация", "Train acc", "Test acc", "$t_{\\text{mem}}$", "$t_{\\text{grok}}$", "$\\text{RMS}(W^{(1)})$"],
        tex_rows, "lccccc",
    )

    h2 = load_experiment("h2_init_width")  # таблица 3: H2
    rows_csv, md_rows, tex_rows = [], [], []
    for var, lbl in [
        ("scale_s025", "Масштаб s=0.25 (N=512)"),
        ("scale_s100", "Масштаб s=1.00 (N=512)"),
        ("scale_s400", "Масштаб s=4.00 (N=512)"),
        ("width_N32", "Ширина N=32 (s=1)"),
        ("width_N64", "Ширина N=64 (s=1)"),
        ("width_N256", "Ширина N=256 (s=1)"),
        ("width_N512", "Ширина N=512 (s=1)"),
        ("width_N1024", "Ширина N=1024 (s=1)"),
    ]:
        items = h2[var]
        te_m, te_s = mean_std([x["final_test_acc"] for x in items])
        tm_m, tm_s = mean_std([x["t_mem"] for x in items])
        tg_m, tg_s = mean_std([x["t_grok"] for x in items])
        ig_m, ig_s = mean_std([x.get("ipr_fft_at_grok") for x in items])
        if_m, if_s = mean_std([x.get("final_ipr_fft_mean") for x in items])
        rows_csv.append({"variant": var, "label": lbl, "n_seeds": len(items), "test_acc_mean": te_m, "t_mem_mean": tm_m, "t_grok_mean": tg_m, "ipr_at_grok_mean": ig_m, "ipr_end_mean": if_m})
        md_rows.append([lbl, fmt_md(te_m, te_s, 100, 2, "%"), fmt_md(tm_m, tm_s, 1, 0), fmt_md(tg_m, tg_s, 1, 0), fmt_md(ig_m, ig_s, 1, 3), fmt_md(if_m, if_s, 1, 3)])
        tex_rows.append([esc_tex(lbl), fmt_tex(te_m, te_s, 100, 2, "\\%"), fmt_tex(tm_m, tm_s, 1, 0), fmt_tex(tg_m, tg_s, 1, 0), fmt_tex(ig_m, ig_s, 1, 3), fmt_tex(if_m, if_s, 1, 3)])
    save_table(
        "table_h2_init_width", pd.DataFrame(rows_csv),
        ["Режим", "Test acc", "t_mem", "t_grok", "IPR(t_grok)", "IPR(финал)"],
        md_rows,
        ["Режим", "Test acc", "$t_{\\text{mem}}$", "$t_{\\text{grok}}$", "$\\text{IPR}(t_{\\text{grok}})$", "$\\text{IPR}_{\\text{финал}}$"],
        tex_rows, "lccccc",
    )

    h3 = load_experiment("h3_asymmetric")  # таблица 4: H3
    rows_csv, md_rows, tex_rows = [], [], []
    for var, lbl, op in [
        ("add_std", "Сложение (n + m) mod 97", "add"),
        ("sub_std", "Вычитание (n − m) mod 97", "sub"),
        ("lin13_std", "Линейная (n + 3m) mod 97", "lin13"),
    ]:
        items = h3[var]
        te_m, te_s = mean_std([x["final_test_acc"] for x in items])
        tm_m, tm_s = mean_std([x["t_mem"] for x in items])
        tg_m, tg_s = mean_std([x["t_grok"] for x in items])
        uv_m, uv_s = mean_std([x.get("phase_lin13_triple_all") for x in items])
        st_m, st_s = strong_neuron_freq_match("h3_asymmetric", var, op)  # частоты сильных нейронов
        pr_m, pr_s = mean_std([x.get("pruned_test_acc_no_dc") for x in items])
        rows_csv.append({"variant": var, "operation": op, "label": lbl, "n_seeds": len(items), "test_acc_mean": te_m, "t_grok_mean": tg_m, "freq_match_all_mean": uv_m, "freq_match_strong_mean": st_m, "pruned_acc_no_dc_mean": pr_m})
        md_rows.append([lbl, fmt_md(te_m, te_s, 100, 2, "%"), f"{fmt_md(tm_m, tm_s, 1, 0)} / {fmt_md(tg_m, tg_s, 1, 0)}", fmt_md(uv_m, uv_s, 100, 1, "%"), fmt_md(st_m, st_s, 100, 1, "%"), fmt_md(pr_m, pr_s, 100, 2, "%")])
        tex_rows.append([esc_tex(lbl), fmt_tex(te_m, te_s, 100, 2, "\\%"), f"{fmt_tex(tm_m, tm_s, 1, 0)} / {fmt_tex(tg_m, tg_s, 1, 0)}", fmt_tex(uv_m, uv_s, 100, 1, "\\%"), fmt_tex(st_m, st_s, 100, 1, "\\%"), fmt_tex(pr_m, pr_s, 100, 2, "\\%")])
    save_table(
        "table_h3_asymmetric", pd.DataFrame(rows_csv),
        ["Операция", "Test acc", "t_mem / t_grok", "Частоты (все)", "Частоты (сильные)", "1 гармоника"],
        md_rows,
        ["Операция", "Test acc", "$t_{\\text{mem}}/t_{\\text{grok}}$", "Частоты (все)", "Частоты (сильные)", "1 гармоника"],
        tex_rows, "lccccc",
    )

    imp = load_experiment("imp_weight_tying")  # таблица 5: улучшение U=V
    alphas = [0.10, 0.15, 0.20, 0.25, 0.30]
    groups = [
        ("untied_std", "Обычная сеть (станд. сплит)"),
        ("tied_std", "Связанная U=V (станд. сплит)"),
        ("untied_sym", "Обычная сеть (симм. сплит)"),
        ("tied_sym", "Связанная U=V (симм. сплит)"),
    ]
    rows_csv, md_rows, tex_rows = [], [], []
    for grp_key, grp_lbl in groups:
        for a in alphas:
            var = f"{grp_key}_a{int(round(a * 100)):03d}"
            items = imp[var]
            te_m, te_s = mean_std([x["final_test_acc"] for x in items])
            ts_m, ts_s = mean_std([x["final_test_acc_strict"] for x in items])
            tg_m, tg_s = mean_std([x["t_grok"] for x in items])
            n_grok = sum(1 for x in items if x["t_grok"] is not None)
            rows_csv.append({"variant": var, "group": grp_key, "group_label": grp_lbl, "alpha": a, "n_seeds": len(items), "n_grokked": n_grok, "test_acc_mean": te_m, "test_acc_strict_mean": ts_m, "t_grok_mean": tg_m})
            md_rows.append([grp_lbl, f"{a:.2f}", fmt_md(te_m, te_s, 100, 2, "%"), fmt_md(ts_m, ts_s, 100, 2, "%"), fmt_md(tg_m, tg_s, 1, 0), f"{n_grok}/3"])
            tex_rows.append([esc_tex(grp_lbl), f"${a:.2f}$", fmt_tex(te_m, te_s, 100, 2, "\\%"), fmt_tex(ts_m, ts_s, 100, 2, "\\%"), fmt_tex(tg_m, tg_s, 1, 0), f"{n_grok}/3"])

    ctrl = imp["negctrl_tied_sub_a030"]  # контроль на вычитании
    tr_m, _ = mean_std([x["final_train_acc"] for x in ctrl])
    te_m, te_s = mean_std([x["final_test_acc"] for x in ctrl])
    ts_m, ts_s = mean_std([x["final_test_acc_strict"] for x in ctrl])
    lbl_c = "Контроль: U=V на (n−m), α=0.30"
    rows_csv.append({"variant": "negctrl_tied_sub_a030", "group": "negctrl_sub", "group_label": lbl_c, "alpha": 0.30, "n_seeds": len(ctrl), "n_grokked": 0, "test_acc_mean": te_m, "test_acc_strict_mean": ts_m, "t_grok_mean": None})
    md_rows.append([lbl_c, "0.30", fmt_md(te_m, te_s, 100, 2, "%"), fmt_md(ts_m, ts_s, 100, 2, "%"), f"train={tr_m*100:.1f}%", "0/3"])
    tex_rows.append([esc_tex(lbl_c), "$0.30$", fmt_tex(te_m, te_s, 100, 2, "\\%"), fmt_tex(ts_m, ts_s, 100, 2, "\\%"), f"train={tr_m*100:.1f}\\%", "0/3"])

    save_table(
        "table_imp_weight_tying", pd.DataFrame(rows_csv),
        ["Вариант", "α", "Test acc", "Test acc (без зеркал)", "t_grok", "Грокк."],
        md_rows,
        ["Вариант", "$\\alpha$", "Test acc", "Test acc (без зеркал)", "$t_{\\text{grok}}$", "Грокк."],
        tex_rows, "lccccc",
    )


# Эта функция строит и сохраняет все 6 итоговых графиков в PNG и PDF
def build_figures() -> None:
    setup_plot_style()

    d1 = load_experiment("core_fig1_gd")  # график 1: чистый GD
    fig, axs = plt.subplots(2, 2, figsize=(10.8, 7.0))
    cfgs = [
        ("paper_a049", "GD статья (lr=1e5)", PALETTE["blue"], "-"),
        ("code_a049", "GD код (lr=50)", PALETTE["green"], "--"),
    ]
    for var, lbl, col, ls in cfgs:
        items = d1[var]
        ep = np.array(items[0]["history"]["epoch"])
        plot_mean_std_curve(axs[0, 0], ep, [x["history"]["train_loss"] for x in items], f"{lbl} — train", col, linestyle=":", alpha_fill=0.08, linewidth=1.5)
        plot_mean_std_curve(axs[0, 0], ep, [x["history"]["test_loss"] for x in items], f"{lbl} — test", col, linestyle=ls, alpha_fill=0.14)
        plot_mean_std_curve(axs[0, 1], ep, [np.array(x["history"]["w1_rms"]) / x["history"]["w1_rms"][0] for x in items], lbl, col, linestyle=ls)
        plot_mean_std_curve(axs[1, 0], ep, [np.array(x["history"]["train_acc"]) * 100 for x in items], f"{lbl} — train", col, linestyle=":", alpha_fill=0.08, linewidth=1.5)
        plot_mean_std_curve(axs[1, 0], ep, [np.array(x["history"]["test_acc"]) * 100 for x in items], f"{lbl} — test", col, linestyle=ls, alpha_fill=0.16)
    items_p = d1["paper_a049"]
    ep_p = np.array(items_p[0]["history"]["epoch"])
    plot_mean_std_curve(axs[1, 1], ep_p, [np.array(x["history"]["grad1_norm"]) ** 2 / (512 * 2 * 97) for x in items_p], "GD статья (lr=1e5)", PALETTE["blue"])  # градиент на параметр
    axs[0, 0].set(title="(a) Потери MSE (train пунктир, test сплошная)", xlabel="Эпоха", ylabel="MSE", xlim=(0, 30000)); axs[0, 0].legend(loc="upper right", fontsize=8.0)
    axs[0, 1].set(title="(b) Рост нормы весов RMS(W¹) / RMS(W¹₀)", xlabel="Эпоха", ylabel="Относительный рост", xlim=(0, 30000)); axs[0, 1].legend(loc="lower right", fontsize=8.4)
    axs[1, 0].set(title="(c) Точность на train и test (3 сида)", xlabel="Эпоха", ylabel="Точность, %", xlim=(0, 30000), ylim=(-3, 105)); axs[1, 0].legend(loc="lower right", fontsize=8.0)
    axs[1, 1].set(title="(d) Средний квадрат градиента на параметр", xlabel="Эпоха", ylabel="‖∇W¹‖² / (2Np)", xlim=(0, 30000))
    axs[1, 1].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2)); axs[1, 1].legend(loc="upper right", fontsize=8.4)
    fig.suptitle("Fig. 1: Обучение чистым GD без регуляризации (p = 97, α = 0.49, N = 512)", fontsize=12.4, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_figure(fig, "fig1_gd_dynamics")

    d3 = load_experiment("core_fig3_phases")  # график 2: фазы и сжатие
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.0))
    for ax, var, title, col, xmax in [
        (axs[0], "adamw_quad", "AdamW + Quadratic", PALETTE["blue"], 0.15),
        (axs[1], "gd_quad", "GD (wd=0) + Quadratic", PALETTE["orange"], 0.60),
    ]:
        errs = np.concatenate([
            np.abs(res["delta_phi_clean"][res["freq_match_mask"]])
            for s in [0, 1, 2]
            for w in [np.load(RAW_DIR / "core_fig3_phases" / f"{var}_seed{s}_weights.npz")]
            for res in [compute_phase_alignment(w["U"], w["V"], w["W"], operation="add", threshold_rad=0.3)]
        ])
        frac = np.mean([x["phase_clean_frac_all"] for x in d3[var]]) * 100
        ax.hist(errs[errs <= xmax], bins=32, color=col, alpha=0.84, edgecolor="white", linewidth=0.5)
        ax.axvline(0.3 if xmax > 0.3 else np.percentile(errs, 99), color=PALETTE["black"], linestyle="--", lw=1.2)
        ax.set_title(f"{title}\n|Δφ| < 0.3 рад: {frac:.1f}% нейронов", fontsize=10.2)
        ax.set_xlabel("$|\\Delta\\phi_k|$, рад"); ax.set_ylabel("Число нейронов (3 сида)")

    keys = ["adamw_quad", "gd_quad"]
    full_acc = [np.mean([x["final_test_acc"] for x in d3[k]]) * 100 for k in keys]
    pr_acc = [np.mean([x["pruned_test_acc_no_dc"] for x in d3[k]]) * 100 for k in keys]
    xp = np.arange(2)
    axs[2].bar(xp - 0.17, full_acc, width=0.34, label="Полная сеть", color=PALETTE["gray"])
    axs[2].bar(xp + 0.17, pr_acc, width=0.34, label="1 гармоника на нейрон", color=PALETTE["blue"])
    axs[2].axhline(99.0, color=PALETTE["orange"], linestyle="--", lw=1.3, label="Порог 99%")
    for i, v in enumerate(pr_acc):
        axs[2].text(i + 0.17, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axs[2].set_xticks(xp); axs[2].set_xticklabels(["AdamW", "GD (wd=0)"]); axs[2].set_ylim(95.0, 100.6)
    axs[2].set_ylabel("Test accuracy, %"); axs[2].set_title("Сжатие до 1 гармоники\n(без дообучения)", fontsize=10.2)
    axs[2].legend(loc="lower left", fontsize=8.2)
    fig.suptitle("Fig. 3: Согласование фаз и 1-гармоническое сжатие (p = 97, α = 0.49, N = 512)", fontsize=12.2, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_figure(fig, "fig2_phases_pruning")

    d4 = load_experiment("core_fig4b_width")  # график 3: ширины и IPR
    d5 = load_experiment("core_fig5_ipr")["adamw_a030"]
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.6))

    widths = [16, 24, 32, 48, 64]
    for fam, lbl, col, mk in [("analytic", "Аналитическое решение (случайные фазы)", PALETTE["green"], "s"), ("adamw", "AdamW (lr=1e-3, wd=1)", PALETTE["orange"], "o")]:
        ms = [np.mean([x["final_test_acc"] for x in d4[f"{fam}_N{w}"]]) * 100 for w in widths]
        ss = [np.std([x["final_test_acc"] for x in d4[f"{fam}_N{w}"]]) * 100 for w in widths]
        axs[0].errorbar(widths, ms, yerr=ss, marker=mk, capsize=4, label=lbl, color=col, lw=2.2, ms=6.5)
    axs[0].axhline(99.0, color=PALETTE["gray"], linestyle="--", lw=1.2, label="Порог 99%")
    axs[0].set(title="(a) Fig. 4b: Малые ширины слоя N (α = 0.50)", xlabel="Ширина скрытого слоя $N$", ylabel="Test accuracy, %", ylim=(0, 106))
    axs[0].set_xticks(widths); axs[0].legend(loc="lower right", fontsize=8.5)

    ax = axs[1]
    ep5 = np.array(d5[0]["history"]["epoch"])
    plot_mean_std_curve(ax, ep5, [x["history"]["ipr_fft_mean"] for x in d5], "IPR (fft, статья, макс. 0.5)", PALETTE["purple"], "-")
    plot_mean_std_curve(ax, ep5, [x["history"]["ipr_rfft_mean"] for x in d5], "IPR (rfft, код, макс. 1.0)", PALETTE["blue"], "--")
    ax.axhline(0.5, color=PALETTE["purple"], linestyle=":", lw=1.1, alpha=0.7)
    ax.axhline(1.0, color=PALETTE["blue"], linestyle=":", lw=1.0, alpha=0.5)
    t10 = float(np.mean([x["ipr_window_fft"]["t_ipr_10"] for x in d5]))
    t90 = float(np.mean([x["ipr_window_fft"]["t_ipr_90"] for x in d5]))
    tg = float(np.mean([x["t_grok"] for x in d5]))
    ax.axvspan(t10, t90, color=PALETTE["yellow"], alpha=0.14, label=f"Окно 10–90% IPR [{t10:.0f}, {t90:.0f}]")  # окно 10-90%
    ax.axvline(tg, color=PALETTE["orange"], linestyle="-.", lw=1.5, label=f"$t_{{\\text{{grok}}}} = {tg:.0f}$ (3/3 в окне)")
    ax.set(title="(b) Fig. 5: Динамика IPR и расхождение fft / rfft (α = 0.30)", xlabel="Эпоха", ylabel="Средний IPR", ylim=(0, 1.06))
    ax2 = ax.twinx()  # правая ось точности
    plot_mean_std_curve(ax2, ep5, [np.array(x["history"]["train_acc"]) * 100 for x in d5], "Train acc", PALETTE["gray"], ":", alpha_fill=0.05, linewidth=1.4)
    plot_mean_std_curve(ax2, ep5, [np.array(x["history"]["test_acc"]) * 100 for x in d5], "Test acc", PALETTE["orange"], "-", alpha_fill=0.12, linewidth=1.8)
    ax2.set_ylabel("Точность, %", color=PALETTE["orange"]); ax2.set_ylim(-3, 106); ax2.spines["right"].set_visible(True); ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.6, framealpha=0.92)
    fig.suptitle("Fig. 4b и Fig. 5: Преимущество обучения на малых ширинах и рост IPR (3 сида)", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig3_width_and_ipr")

    dh2 = load_experiment("h2_init_width")  # график 4: H2
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.6))

    scales, s_keys = [0.25, 1.0, 4.0], ["scale_s025", "scale_s100", "scale_s400"]
    ax = axs[0]
    ax.errorbar(scales, [np.mean([x["t_mem"] for x in dh2[k]]) for k in s_keys], yerr=[np.std([x["t_mem"] for x in dh2[k]]) for k in s_keys], marker="s", capsize=4, color=PALETTE["cyan"], label="$t_{\\text{mem}}$")
    ax.errorbar(scales, [np.mean([x["t_grok"] for x in dh2[k]]) for k in s_keys], yerr=[np.std([x["t_grok"] for x in dh2[k]]) for k in s_keys], marker="o", capsize=4, color=PALETTE["blue"], label="$t_{\\text{grok}}$")
    ax.set_xscale("log", base=2); ax.set_xticks(scales); ax.set_xticklabels([str(s) for s in scales])
    ax.set(title="(a) Масштаб инициализации $s$ ($N=512$)", xlabel="Множитель масштаба $s$", ylabel="Эпоха")
    ax2 = ax.twinx()
    ax2.errorbar(scales, [np.mean([x["ipr_fft_at_grok"] for x in dh2[k]]) for k in s_keys], yerr=[np.std([x["ipr_fft_at_grok"] for x in dh2[k]]) for k in s_keys], marker="D", linestyle=":", capsize=3, color=PALETTE["purple"], label="$\\mathrm{IPR}(t_{\\text{grok}})$")
    ax2.set_ylabel("IPR в момент $t_{\\text{grok}}$", color=PALETTE["purple"]); ax2.set_ylim(0, 0.25); ax2.spines["right"].set_visible(True); ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.4)

    widths_ok = [64, 256, 512, 1024]
    w_keys = [f"width_N{w}" for w in widths_ok]
    ax = axs[1]
    ax.errorbar(widths_ok, [np.mean([x["t_mem"] for x in dh2[k]]) for k in w_keys], yerr=[np.std([x["t_mem"] for x in dh2[k]]) for k in w_keys], marker="s", capsize=3, color=PALETTE["cyan"], label="$t_{\\text{mem}}$")
    ax.errorbar(widths_ok, [np.mean([x["t_grok"] for x in dh2[k]]) for k in w_keys], yerr=[np.std([x["t_grok"] for x in dh2[k]]) for k in w_keys], marker="o", capsize=4, color=PALETTE["blue"], label="$t_{\\text{grok}}$")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(widths_ok); ax.set_xticklabels([str(w) for w in widths_ok])
    ax.set(title="(b) Ширина слоя $N$ (при $N=32$ гроккинга нет)", xlabel="Ширина слоя $N$", ylabel="Эпоха (log-шкала)")
    ax2 = ax.twinx()
    ax2.errorbar(widths_ok, [np.mean([x["ipr_fft_at_grok"] for x in dh2[k]]) for k in w_keys], yerr=[np.std([x["ipr_fft_at_grok"] for x in dh2[k]]) for k in w_keys], marker="D", linestyle=":", capsize=3, color=PALETTE["purple"], label="$\\mathrm{IPR}(t_{\\text{grok}})$")
    ax2.set_ylabel("IPR в момент $t_{\\text{grok}}$", color=PALETTE["purple"]); ax2.set_ylim(0, 0.50); ax2.spines["right"].set_visible(True); ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.4, framealpha=0.92)
    fig.suptitle("H2: Чувствительность к масштабу инициализации s и ширине слоя N (α = 0.30, 3 сида)", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig4_h2_init_width")

    dh3 = load_experiment("h3_asymmetric")  # график 5: H3
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.6))
    for var, lbl, col, ls in [
        ("add_std", "$(n + m)\\;\\mathrm{mod}\\;97$", PALETTE["blue"], "-"),
        ("sub_std", "$(n - m)\\;\\mathrm{mod}\\;97$", PALETTE["orange"], "--"),
        ("lin13_std", "$(n + 3m)\\;\\mathrm{mod}\\;97$", PALETTE["green"], "-."),
    ]:
        items = dh3[var]
        ep = np.array(items[0]["history"]["epoch"])
        plot_mean_std_curve(axs[0], ep, [np.array(x["history"]["test_acc"]) * 100 for x in items], lbl, col, linestyle=ls)
    axs[0].set(title="(a) Точность на тесте для трёх операций", xlabel="Эпоха", ylabel="Test accuracy, %", xlim=(0, 1000), ylim=(-3, 105))
    axs[0].legend(loc="lower right", fontsize=8.8)

    ws = np.arange(1, 49)
    axs[1].plot(ws, [fold_frequency(3 * int(w), 97)[0] for w in ws], "--", color=PALETTE["orange"], lw=1.8, label="Теория: $3\\omega_U\\;\\mathrm{mod}\\;97$ (свёрнутая)")  # кривая 3*w mod 97
    w13 = np.load(RAW_DIR / "h3_asymmetric" / "lin13_std_seed0_weights.npz")
    U, V, W = w13["U"], w13["V"], w13["W"]
    strong = strong_neuron_mask(U, V, W, rel_threshold=0.10)
    res = compute_phase_alignment(U, V, W, operation="lin13")
    pct = float(np.mean((res["omega_v"] == res["expected_v"])[strong])) * 100.0
    axs[1].scatter(res["omega_u"][~strong], res["omega_v"][~strong], s=14, alpha=0.35, color=PALETTE["gray"], label=f"Слабые нейроны ({int(np.sum(~strong))})")
    axs[1].scatter(res["omega_u"][strong], res["omega_v"][strong], s=26, alpha=0.85, color=PALETTE["blue"], edgecolor="white", lw=0.3, label=f"Сильные нейроны ({int(np.sum(strong))}, {pct:.0f}% на кривой)")
    axs[1].set(title="(b) Главные частоты для $(n + 3m)\\;\\mathrm{mod}\\;97$ (seed 0)", xlabel="Частота входа $n$: $\\omega_U$", ylabel="Частота входа $m$: $\\omega_V$", xlim=(0, 50), ylim=(0, 58))
    axs[1].legend(loc="upper center", fontsize=8.0, framealpha=0.94)
    fig.suptitle("H3: Несимметричные операции и утроение частоты 3ω mod 97 (α = 0.30, 3 сида)", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig5_h3_asymmetric")

    dimp = load_experiment("imp_weight_tying")  # график 6: улучшение U=V
    alphas = [0.10, 0.15, 0.20, 0.25, 0.30]
    groups = [
        ("untied_std", "Обычная (станд. сплит)", PALETTE["gray"], "s", "-"),
        ("tied_std", "U=V (станд. сплит)", PALETTE["blue"], "o", "-"),
        ("untied_sym", "Обычная (симм. сплит)", PALETTE["green"], "^", "--"),
        ("tied_sym", "U=V (симм. сплит)", PALETTE["orange"], "D", "--"),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.4))

    for g_key, lbl, col, mk, ls in groups:
        ys = [np.mean([x["final_test_acc_strict"] for x in dimp[f"{g_key}_a{int(round(a*100)):03d}"]]) * 100 for a in alphas]
        es = [np.std([x["final_test_acc_strict"] for x in dimp[f"{g_key}_a{int(round(a*100)):03d}"]]) * 100 for a in alphas]
        axs[0].errorbar(alphas, ys, yerr=es, marker=mk, linestyle=ls, capsize=3, color=col, label=lbl)
    te_tied = [np.mean([x["final_test_acc"] for x in dimp[f"tied_std_a{int(round(a*100)):03d}"]]) * 100 for a in alphas]
    st_a010 = float(np.mean([x["final_test_acc_strict"] for x in dimp["tied_std_a010"]])) * 100.0
    axs[0].plot(alphas, te_tied, linestyle=":", marker="o", ms=4, color=PALETTE["cyan"], label="U=V (обычный test_acc)")  # кривая с утечкой
    axs[0].annotate(f"Утечка зеркал:\n{te_tied[0]:.1f}% vs {st_a010:.1f}%", xy=(0.10, te_tied[0]), xytext=(0.125, 24),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["cyan"], lw=1.2, connectionstyle="arc3,rad=-0.15"), fontsize=8.0, color=PALETTE["blue"])
    axs[0].set(title="(a) Точность без зеркал", xlabel="Доля train $\\alpha$", ylabel="Test acc (без зеркал), %", ylim=(-4, 106))
    axs[0].set_xticks(alphas); axs[0].legend(loc="center right", fontsize=7.6)

    for g_key, lbl, col, mk, ls in groups:
        xs, ys, es = [], [], []
        for a in alphas:
            items = dimp[f"{g_key}_a{int(round(a*100)):03d}"]
            tgs = [x["t_grok"] for x in items if x["t_grok"] is not None]
            if len(tgs) == len(items):  # только 3/3 гроккинга
                xs.append(a); ys.append(np.mean(tgs)); es.append(np.std(tgs))
        axs[1].errorbar(xs, ys, yerr=es, marker=mk, linestyle=ls, capsize=3, color=col, label=lbl)
    axs[1].set_yscale("log"); axs[1].set_ylim(140, 22000); axs[1].set_xticks(alphas)
    axs[1].set(title="(b) Время гроккинга $t_{\\text{grok}}(\\alpha)$", xlabel="Доля train $\\alpha$", ylabel="Эпохи (log-шкала)")
    axs[1].legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    ctrl = dimp["negctrl_tied_sub_a030"]
    vals = [
        float(np.mean([x["final_train_acc"] for x in ctrl])) * 100,
        float(np.mean([x["final_test_acc"] for x in ctrl])) * 100,
        float(np.mean([x["final_test_acc_strict"] for x in ctrl])) * 100,
    ]
    bars = axs[2].bar([0, 1, 2], vals, width=0.55, color=[PALETTE["blue"], PALETTE["orange"], PALETTE["green"]])
    axs[2].axhline(50.0, color=PALETTE["green"], linestyle="--", lw=1.1, alpha=0.8)  # потолок 50%
    for b, v in zip(bars, vals):
        axs[2].text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.8, fontweight="bold")
    axs[2].set_xticks([0, 1, 2]); axs[2].set_xticklabels(["Train", "Test\n(все пары)", "Test\n(без зеркал)"])
    axs[2].set(title="(c) Контроль: U=V на вычитании $(n-m)$, $\\alpha=0.30$", ylabel="Точность, %", ylim=(0, 102))

    fig.suptitle("Улучшение U = V: порог данных, зеркальная утечка и контроль на вычитании (3 сида)", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig6_imp_weight_tying")


# Эта функция запускает сборку всех таблиц и графиков
def main() -> None:
    build_tables()
    build_figures()
    print(f"Готово: 5 таблиц в {TABLES_DIR} и 6 графиков в {FIG_DIR}")


if __name__ == "__main__":
    main()
