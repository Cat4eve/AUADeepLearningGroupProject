from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

COMBOS = [
    {
        "arch": "mlp",
        "dataset": "fashion_mnist",
        "title": "MLP / FashionMNIST",
        "short": "mlp_fashion",
        "compare_group": "fmnist_compare",
        "sweep_groups": ("lambda_sweep",),
        "layer_labels": ["Input (784)", "Hidden 1 (300)", "Hidden 2 (100)"],
        "layer_totals": [784.0, 300.0, 100.0],
        "err_ylim": (9.55, 11.30),
        "legend_loc": "upper left",
    },
    {
        "arch": "mlp",
        "dataset": "mnist",
        "title": "MLP / MNIST",
        "short": "mlp_mnist",
        "compare_group": "mnist_verify",
        "sweep_groups": ("mnist_lambda_sweep",),
        "layer_labels": ["Input (784)", "Hidden 1 (300)", "Hidden 2 (100)"],
        "layer_totals": [784.0, 300.0, 100.0],
        "err_ylim": (1.30, 1.88),
        "legend_loc": "upper right",
    },
    {
        "arch": "lenet5",
        "dataset": "fashion_mnist",
        "title": "LeNet-5 / FashionMNIST",
        "short": "lenet_fashion",
        "compare_group": "fmnist_lenet",
        "sweep_groups": ("fmnist_lenet_sweep", "fmnist_lenet"),
        "layer_labels": ["Conv1 (20)", "Conv2 (50)", "FC1 (800)", "FC2 (500)"],
        "layer_totals": [20.0, 50.0, 800.0, 500.0],
        "err_ylim": (8.10, 11.05),
        "legend_loc": "upper left",
    },
    {
        "arch": "lenet5",
        "dataset": "mnist",
        "title": "LeNet-5 / MNIST",
        "short": "lenet_mnist",
        "compare_group": "mnist_lenet",
        "sweep_groups": ("mnist_lenet_sweep", "mnist_lenet"),
        "layer_labels": ["Conv1 (20)", "Conv2 (50)", "FC1 (800)", "FC2 (500)"],
        "layer_totals": [20.0, 50.0, 800.0, 500.0],
        "err_ylim": (0.59, 1.07),
        "legend_loc": "upper right",
    },
]


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "legend.fontsize": 6.8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )


def _group_stats(records: list[dict], group: str) -> dict[tuple, list[dict]]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("group") != group:
            continue
        c = r["config"]
        key = (
            c["dataset"],
            c["arch"],
            c["method"],
            tuple(c["l0_mults"]),
            c["limit_a"],
            c["limit_b"],
            round(c["temperature"], 4),
            c["clamp_loga"],
            c["local_rep"],
            c["weight_decay"],
            c["epochs"],
        )
        grouped[key].append(r)
    return grouped


def _collect_uniform_sweep(records: list[dict], combo: dict) -> list[dict]:
    by_mult: dict[float, dict] = {}
    for grp in combo["sweep_groups"]:
        for r in records:
            c = r["config"]
            if (
                r.get("group") == grp
                and c["dataset"] == combo["dataset"]
                and c["arch"] == combo["arch"]
                and c["method"] == "hard_concrete"
                and len(c["l0_mults"]) == 1
                and c["seed"] == 0
            ):
                m = float(c["l0_mults"][0])
                if m not in by_mult:
                    by_mult[m] = r
    return [by_mult[m] for m in sorted(by_mult)]


OPTIMAL_SPECS = {
    ("mlp", "fashion_mnist"): {"l0_unif": (0.1,), "l0_sep": (0.05, 0.5, 1.0), "gl1_mults": (2.0,), "gl1_tau": 0.001, "svd_mults": (0.25,), "svd_tau": 2.0},
    ("mlp", "mnist"): {"l0_unif": (0.1,), "l0_sep": (0.1, 0.5, 1.0), "gl1_mults": (2.0,), "gl1_tau": 0.001, "svd_mults": (1.0,), "svd_tau": 3.0},
    ("lenet5", "fashion_mnist"): {"l0_unif": (0.1,), "l0_sep": (10.0, 0.5, 0.1, 0.1), "gl1_mults": (1.0,), "gl1_tau": 0.005, "svd_mults": (1.0,), "svd_tau": 3.0},
    ("lenet5", "mnist"): {"l0_unif": (0.1,), "l0_sep": (10.0, 0.5, 0.1, 0.1), "gl1_mults": (10.0, 0.5, 0.1, 0.1), "gl1_tau": 0.005, "svd_mults": (1.0,), "svd_tau": 3.0},
}


def _fmt_mults(mults: tuple[float, ...], compact: bool = False) -> str:
    if len(mults) == 1:
        return f"{mults[0]:g}/N"
    vals = [f"{m:g}"[1:] if (compact and f"{m:g}".startswith("0.")) else f"{m:g}" for m in mults]
    return f"({','.join(vals)})/N"


def _extract_thresh_point(runs: list[dict], tau: float) -> tuple[float, float, float, float] | None:
    pts = []
    for r in runs:
        for sw in r.get("thresh_sweep", []):
            if abs(float(sw["threshold"]) - tau) < 1e-9:
                pts.append(sw)
                break
    if not pts:
        return None
    fl = [100.0 * p["effective_eval_flops_ratio"] for p in pts]
    er = [p["test_err"] for p in pts]
    return float(np.mean(fl)), float(np.std(fl)), float(np.mean(er)), float(np.std(er))


def _plot_pareto_panel(
    ax: plt.Axes,
    combo: dict,
    records: list[dict],
    panel_label: str,
    show_xlabel: bool = True,
    compact: bool = False,
) -> None:
    grouped = _group_stats(records, combo["compare_group"])
    spec = OPTIMAL_SPECS[(combo["arch"], combo["dataset"])]

    def _extract_method(method: str, mults: tuple[float, ...] | None = None, tau: float | None = None) -> tuple[float, float, float, float] | None:
        runs = [
            r
            for k, rs in grouped.items()
            if k[2] == method and (mults is None or k[3] == mults)
            for r in rs
        ]
        if not runs:
            return None
        if tau is not None:
            return _extract_thresh_point(runs, tau)
        fl = [100.0 * r["final"]["effective_eval_flops_ratio"] for r in runs]
        er = [r["final"]["test_err"] for r in runs]
        return float(np.mean(fl)), float(np.std(fl)), float(np.mean(er)), float(np.std(er))

    dense_pt = _extract_method("dense")
    dropout_pt = _extract_method("dropout")
    gl1_pt = _extract_method("group_l1", spec["gl1_mults"], spec["gl1_tau"])
    svd_pt = _extract_method("sparse_vd", spec["svd_mults"], spec["svd_tau"])
    l0_unif_pt = _extract_method("hard_concrete", spec["l0_unif"])
    l0_sep_pt = _extract_method("hard_concrete", spec["l0_sep"])

    ylo, yhi = combo["err_ylim"]
    if dense_pt is not None:
        dense_err = dense_pt[2]
        ax.axhspan(ylo, dense_err, color="#eaf5ec", alpha=0.55, zorder=0)
        ax.axhline(dense_err, color="#555555", linestyle=":", linewidth=0.95, alpha=0.85, zorder=1)

    point_specs = []
    if dense_pt is not None:
        point_specs.append(("Dense", dense_pt, "*", "#222222", "#222222", 7.2, 6, False))
    if dropout_pt is not None:
        point_specs.append(("Dropout", dropout_pt, "D", "none", "#8e44ad", 7.4, 4, True))
    if gl1_pt is not None:
        gl1_lbl = f"Grp-$L_1$ ({_fmt_mults(spec['gl1_mults'], compact=True)})"
        point_specs.append((gl1_lbl, gl1_pt, "^", "#1b7837", "#111111", 6.2, 5, False))
    if svd_pt is not None:
        svd_lbl = f"Sparse-VD ({_fmt_mults(spec['svd_mults'], compact=True)})"
        point_specs.append((svd_lbl, svd_pt, "s", "#d95f02", "#111111", 5.6, 5, False))
    if l0_unif_pt is not None:
        l0u_lbl = rf"$L_{{0_{{hc}}}}$ ({_fmt_mults(spec['l0_unif'], compact=True)})"
        point_specs.append((l0u_lbl, l0_unif_pt, "o", "#1f77b4", "#111111", 5.6, 5, False))
    if l0_sep_pt is not None:
        l0s_lbl = rf"$L_{{0_{{hc}}}}$ ({_fmt_mults(spec['l0_sep'], compact=True)})"
        point_specs.append((l0s_lbl, l0_sep_pt, "P", "#0b5394", "#111111", 6.5, 5, False))

    plotted_xy = []
    legend_handles = []
    for lbl, pt, mk, fcol, ecol, msize, zord, is_hollow in point_specs:
        mx, sx, my, sy = pt
        ax.errorbar(
            mx,
            my,
            xerr=sx if sx > 0 else None,
            yerr=sy if sy > 0 else None,
            fmt="none",
            ecolor=ecol if is_hollow else fcol,
            elinewidth=0.95,
            capsize=2.0,
            alpha=0.8,
            zorder=zord - 1,
        )
        h, = ax.plot(
            mx,
            my,
            marker=mk,
            markerfacecolor=fcol,
            markeredgecolor=ecol,
            markeredgewidth=1.3 if is_hollow else 0.7,
            markersize=msize,
            linestyle="none",
            zorder=zord,
            label=lbl,
        )
        legend_handles.append(h)
        plotted_xy.append((mx, my))

    if plotted_xy:
        pareto_front: list[tuple[float, float]] = []
        best_err = float("inf")
        for fx, ey in sorted(plotted_xy, key=lambda t: (t[0], t[1])):
            if ey < best_err - 1e-6:
                pareto_front.append((fx, ey))
                best_err = ey
        if len(pareto_front) >= 2:
            ax.plot(
                [p[0] for p in pareto_front],
                [p[1] for p in pareto_front],
                color="#444444",
                linestyle="--",
                linewidth=1.1,
                alpha=0.65,
                zorder=2,
            )

    if show_xlabel:
        ax.set_xlabel("Effective Eval FLOPs (% of Dense)")
    ax.set_ylabel("Test Error (%)")
    ax.set_title(f"({panel_label}) {combo['title']} — FLOPs vs. Error")
    ax.set_xlim(4, 106)
    ax.set_ylim(ylo, yhi)
    ax.grid(True, linestyle=":", alpha=0.4)

    ax.legend(
        handles=legend_handles,
        loc=combo.get("legend_loc", "upper right"),
        ncol=2,
        frameon=True,
        framealpha=0.94,
        fontsize=4.9 if compact else 5.8,
        markerscale=0.82,
        labelspacing=0.62 if compact else 0.70,
        columnspacing=0.75,
        handlelength=1.2,
        handletextpad=0.35,
        borderpad=0.38,
    )


def _plot_collapse_panel(
    ax: plt.Axes,
    combo: dict,
    records: list[dict],
    panel_label: str,
    show_xlabel: bool = True,
    compact: bool = False,
) -> None:
    sw_all = _collect_uniform_sweep(records, combo)
    if not sw_all:
        ax.set_title(f"({panel_label}) {combo['title']} — No sweep data")
        return

    lams = [r["config"]["l0_mults"][0] for r in sw_all]
    errs = [r["final"]["test_err"] for r in sw_all]
    layer_colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    layer_markers = ["o", "s", "^", "v"]

    for idx, (lbl, tot) in enumerate(zip(combo["layer_labels"], combo["layer_totals"])):
        pct = [100.0 * r["final"]["per_layer"][idx]["active_units"] / tot for r in sw_all]
        ax.plot(
            lams,
            pct,
            marker=layer_markers[idx],
            color=layer_colors[idx],
            linewidth=1.3,
            markersize=3.6,
            label=lbl,
        )

    ax.set_xscale("log")
    if show_xlabel:
        ax.set_xlabel(r"$L_0$ Penalty Scale $\lambda \cdot N$ ($N=60\mathrm{k}$, log scale)")
    ax.set_ylabel("Active Units Kept (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, linestyle=":", alpha=0.4)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(
        lams,
        errs,
        marker="D",
        color="#d62728",
        linestyle="--",
        linewidth=1.3,
        markersize=3.5,
        label="Test Error (%)",
    )
    ax_r.set_ylabel("Test Error (%)", color="#d62728")
    ax_r.tick_params(axis="y", colors="#d62728")
    ax_r.set_ylim(0, 96)

    collapse_lams = [lam for lam, er in zip(lams, errs) if er >= 25.0]
    if collapse_lams:
        cx = collapse_lams[0]
        ax.axvline(cx, color="#888888", linestyle=":", linewidth=1.0)
        if combo["arch"] == "mlp":
            tx, ty, ha = cx * 0.78, 62.0, "right"
        elif combo["dataset"] == "fashion_mnist":
            tx, ty, ha = cx * 1.18, 24.0, "left"
        else:
            tx, ty, ha = cx * 0.80, 62.0, "right"
        ax.text(
            tx,
            ty,
            rf"Collapse at $\lambda N={cx:g}$",
            ha=ha,
            fontsize=6.1,
            color="#444444",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85),
        )

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="center left",
        frameon=True,
        framealpha=0.92,
        fontsize=5.4 if compact else 6.1,
    )
    ax.set_title(f"({panel_label}) {combo['title']} — Layer Imbalance")


def make_fig1_pareto_and_collapse(
    mlp_records: list[dict],
    lenet_records: list[dict],
    fig_dir: Path,
) -> None:
    records_by_arch = {"mlp": mlp_records, "lenet5": lenet_records}

    for combo in COMBOS:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 2.85), constrained_layout=True)
        recs = records_by_arch[combo["arch"]]
        _plot_pareto_panel(ax1, combo, recs, "a", show_xlabel=True, compact=False)
        _plot_collapse_panel(ax2, combo, recs, "b", show_xlabel=True, compact=False)
        _plot_error_curve_panel(ax3, combo, recs, "c", show_xlabel=True, show_ylabel=True, compact=False)
        fig.savefig(fig_dir / f"fig1_{combo['short']}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(4, 3, figsize=(11.2, 6.35), constrained_layout=True)
    panel_letters = [("a", "b", "c"), ("d", "e", "f"), ("g", "h", "i"), ("j", "k", "l")]
    for row_idx, (combo, (lp, mp, rp)) in enumerate(zip(COMBOS, panel_letters)):
        recs = records_by_arch[combo["arch"]]
        is_bottom = row_idx == len(COMBOS) - 1
        _plot_pareto_panel(axes[row_idx, 0], combo, recs, lp, show_xlabel=is_bottom, compact=True)
        _plot_collapse_panel(axes[row_idx, 1], combo, recs, mp, show_xlabel=is_bottom, compact=True)
        _plot_error_curve_panel(axes[row_idx, 2], combo, recs, rp, show_xlabel=is_bottom, show_ylabel=True, compact=True)
    fig.savefig(fig_dir / "fig1_pareto_collapse.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_lenet_and_diagnostics(
    lenet_records: list[dict],
    latency_records: list[dict],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.35), constrained_layout=True)

    def find_lenet(ds: str, method: str, mults: tuple[float, ...]) -> list[dict]:
        return [
            r
            for r in lenet_records
            if r["config"]["dataset"] == ds
            and r["config"]["method"] == method
            and tuple(r["config"]["l0_mults"]) == mults
            and (method != "hard_concrete" or r.get("group") in ("mnist_lenet", "fmnist_lenet"))
        ]

    def _entry_metrics(runs: list[dict], tau: float | None = None) -> tuple[float, float, float, float, float]:
        if tau is None:
            c1 = float(np.mean([100.0 * r["final"]["per_layer"][0]["active_units"] / 20.0 for r in runs]))
            fc1 = float(np.mean([100.0 * r["final"]["per_layer"][2]["active_units"] / 800.0 for r in runs]))
            prm = float(np.mean([100.0 * r["final"]["param_ratio"] for r in runs]))
            flp = float(np.mean([100.0 * r["final"]["effective_eval_flops_ratio"] for r in runs]))
            err = float(np.mean([r["final"]["test_err"] for r in runs]))
            return c1, fc1, prm, flp, err
        pts = [
            [sw for sw in r.get("thresh_sweep", []) if abs(float(sw["threshold"]) - tau) < 1e-9][0]
            for r in runs
        ]
        arches = [[int(v) for v in p["pruned_arch"].split("-")] for p in pts]
        c1 = float(np.mean([100.0 * a[0] / 20.0 for a in arches]))
        fc1 = float(np.mean([100.0 * a[2] / 800.0 for a in arches]))
        prm = float(np.mean([100.0 * p["param_ratio"] for p in pts]))
        flp = float(np.mean([100.0 * p["effective_eval_flops_ratio"] for p in pts]))
        err = float(np.mean([p["test_err"] for p in pts]))
        return c1, fc1, prm, flp, err

    specs = [
        ("FM\nDense", find_lenet("fashion_mnist", "dense", (0.0,)), None),
        ("FM\n" + r"$L_{0_{hc}}$" + "\n0.1/N", find_lenet("fashion_mnist", "hard_concrete", (0.1,)), None),
        ("FM\n" + r"$L_{0_{hc}}$" + "\n(10,.5,\n.1,.1)", find_lenet("fashion_mnist", "hard_concrete", (10.0, 0.5, 0.1, 0.1)), None),
        ("FM\nGrp-" + r"$L_1$" + "\n1/N\n" + r"$\tau{=}5\mathrm{e-}3$", find_lenet("fashion_mnist", "group_l1", (1.0,)), 0.005),
        ("FM\nSVD\n1/N\n" + r"$\tau_\alpha{=}3$", find_lenet("fashion_mnist", "sparse_vd", (1.0,)), 3.0),
        ("MN\n" + r"$L_{0_{hc}}$" + "\n0.1/N", find_lenet("mnist", "hard_concrete", (0.1,)), None),
        ("MN\n" + r"$L_{0_{hc}}$" + "\n(10,.5,\n.1,.1)", find_lenet("mnist", "hard_concrete", (10.0, 0.5, 0.1, 0.1)), None),
        ("MN\nGrp-" + r"$L_1$" + "\n(10,.5,\n.1,.1)\n" + r"$\tau{=}5\mathrm{e-}3$", find_lenet("mnist", "group_l1", (10.0, 0.5, 0.1, 0.1)), 0.005),
        ("MN\nSVD\n1/N\n" + r"$\tau_\alpha{=}3$", find_lenet("mnist", "sparse_vd", (1.0,)), 3.0),
    ]
    entries = [(lbl, _entry_metrics(runs, tau)) for lbl, runs, tau in specs if runs]

    x = np.arange(len(entries))
    w = 0.20
    c1 = [m[0] for _, m in entries]
    fc1 = [m[1] for _, m in entries]
    prm = [m[2] for _, m in entries]
    flp = [m[3] for _, m in entries]
    errs = [m[4] for _, m in entries]

    ax1.bar(x - 1.5 * w, c1, w, label="Conv1 Kept (%)", color="#1f77b4")
    ax1.bar(x - 0.5 * w, fc1, w, label="FC1 Kept (%)", color="#ff7f0e")
    ax1.bar(x + 0.5 * w, prm, w, label="Active Params (%)", color="#2ca02c")
    ax1.bar(x + 1.5 * w, flp, w, label="Eff. FLOPs (%)", color="#d62728")

    for i in range(len(entries)):
        top_y = max(c1[i], fc1[i], prm[i], flp[i]) + 2.5
        ax1.text(x[i], top_y, f"{errs[i]:.1f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=4.8)
    ax1.set_ylabel("Percentage of Dense (%)")
    ax1.set_ylim(0, 136)
    ax1.set_title("(a) LeNet-5-Caffe: Units vs. Params vs. FLOPs")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax1.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=2, fontsize=6.0)

    if latency_records:
        allowed_keys = {
            (
                combo_arch,
                combo_ds,
                "hard_concrete",
                OPTIMAL_SPECS[(combo_arch, combo_ds)]["l0_unif"],
            )
            for combo_arch, combo_ds in OPTIMAL_SPECS
        } | {
            (
                combo_arch,
                combo_ds,
                "hard_concrete",
                OPTIMAL_SPECS[(combo_arch, combo_ds)]["l0_sep"],
            )
            for combo_arch, combo_ds in OPTIMAL_SPECS
        } | {
            (
                combo_arch,
                combo_ds,
                "sparse_vd",
                OPTIMAL_SPECS[(combo_arch, combo_ds)]["svd_mults"],
            )
            for combo_arch, combo_ds in OPTIMAL_SPECS
        }
        filtered_lat = [
            lr
            for lr in latency_records
            if (
                lr["arch"],
                lr["dataset"],
                lr.get("method", "hard_concrete"),
                tuple(lr["l0_mults"]),
            )
            in allowed_keys
        ]
        labels_lat = []
        train_ovh = []
        cpu_speedup = []
        mps_speedup = []
        for lr in filtered_lat:
            arch = "MLP" if lr["arch"] == "mlp" else "LeNet"
            ds = "FM" if lr["dataset"] == "fashion_mnist" else "MN"
            mth = lr.get("method", "hard_concrete")
            mults = tuple(lr["l0_mults"])
            if len(mults) == 4:
                m_tag = "(10,.5,\n.1,.1)"
            elif len(mults) == 3:
                m_tag = "(.05,\n.5,1)"
            else:
                m_tag = f"{mults[0]:g}/N"
            prefix = "SVD\n" if mth == "sparse_vd" else ""
            labels_lat.append(f"{arch}\n{ds}\n{prefix}{m_tag}")
            train_ovh.append(lr["train_overhead_pct"])
            cpu_speedup.append(lr["eval_cpu_speedup"])
            mps_speedup.append(lr.get("eval_mps_speedup", 1.0))

        xl = np.arange(len(labels_lat))
        wl = 0.25
        ax2.bar(xl - wl, [1.0 + o / 100.0 for o in train_ovh], wl, label="Train Time (rel. Dense)", color="#9467bd")
        ax2.bar(xl, mps_speedup, wl, label="Pruned Speedup (MPS)", color="#1f77b4")
        ax2.bar(xl + wl, cpu_speedup, wl, label="Pruned Speedup (CPU)", color="#2ca02c")
        ax2.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9, label="Dense Parity (1.0x)")
        ax2.set_xticks(xl)
        ax2.set_xticklabels(labels_lat, fontsize=4.8)
        ax2.set_ylabel("Relative Factor vs. Dense (×)")
        max_y = max([1.0 + o / 100.0 for o in train_ovh] + mps_speedup + cpu_speedup + [3.0])
        ax2.set_ylim(0, max_y * 1.28)
        ax2.set_title("(b) Training Overhead vs. Pruned Eval Speedup")
        ax2.grid(True, axis="y", linestyle=":", alpha=0.4)
        ax2.legend(loc="upper left", frameon=True, framealpha=0.95, ncol=2, fontsize=5.6)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig3_ablations(mlp_records: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55), constrained_layout=True)

    st = [r for r in mlp_records if r.get("group") == "stretch_ablation"]
    st.sort(key=lambda r: r["config"]["limit_b"] - r["config"]["limit_a"])

    def _fmt_interval(a: float, b: float) -> str:
        sa = "0" if a == 0 else f"{a:g}"
        sb = "1" if b == 1 else f"{b:g}"
        return f"[{sa},\n{sb}]"

    st_labels = [_fmt_interval(r["config"]["limit_a"], r["config"]["limit_b"]) for r in st]
    x1 = np.arange(len(st))
    err_eval = [r["final"]["test_err"] for r in st]
    err_bin = [r["final"]["binary_test_err"] for r in st]
    flops = [100.0 * r["final"]["effective_eval_flops_ratio"] for r in st]

    ax1.plot(x1, err_eval, marker="o", color="#1f77b4", linewidth=1.4, label=r"Eval ($\hat{z}$ Eq. 13)")
    ax1.plot(x1, err_bin, marker="s", color="#d62728", linestyle="--", linewidth=1.4, label=r"Binarized ($\mathbf{1}[\hat{z}>0]$)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(st_labels, fontsize=7.2)
    ax1.set_xlabel(r"Stretch Support $[\gamma, \zeta]$ ($\lambda = 0.5/N$)")
    ax1.set_ylabel("FashionMNIST Test Error (%)")
    ax1.set_ylim(9.0, 23.0)
    ax1.grid(True, linestyle=":", alpha=0.4)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.bar(x1, flops, width=0.36, alpha=0.22, color="#2ca02c", label="Eff. FLOPs (%)")
    ax1_r.set_ylabel("Eff. FLOPs (%)", color="#2ca02c")
    ax1_r.tick_params(axis="y", colors="#2ca02c")
    ax1_r.set_ylim(0, 120)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True, framealpha=0.95, fontsize=6.6)
    ax1.set_title(r"(a) Effect of Stretch Support $[\gamma, \zeta]$")

    tp = [r for r in mlp_records if r.get("group") == "temp_ablation"]
    tp.sort(key=lambda r: r["config"]["temperature"])
    betas = [r["config"]["temperature"] for r in tp]
    t_err = [r["final"]["test_err"] for r in tp]
    t_bin = [r["final"]["binary_test_err"] for r in tp]
    t_frac = [100.0 * r["final"]["total_fractional_gates"] / r["final"]["total_gates"] for r in tp]

    ax2.plot(betas, t_err, marker="o", color="#1f77b4", linewidth=1.4, label=r"Eval ($\hat{z}$ Eq. 13)")
    ax2.plot(betas, t_bin, marker="s", color="#d62728", linestyle="--", linewidth=1.4, label=r"Binarized ($\mathbf{1}[\hat{z}>0]$)")
    ax2.set_xlabel(r"Concrete Temperature $\beta$ ($\lambda = 0.5/N$)")
    ax2.set_ylabel("FashionMNIST Test Error (%)")
    ax2.set_ylim(9.0, 23.0)
    ax2.grid(True, linestyle=":", alpha=0.4)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(betas, t_frac, marker="^", color="#ff7f0e", linestyle=":", linewidth=1.5, label="Fractional Gates (%)")
    ax2_r.set_ylabel("Fractional Gates (%)", color="#ff7f0e")
    ax2_r.tick_params(axis="y", colors="#ff7f0e")
    ax2_r.set_ylim(0, 100)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", frameon=True, framealpha=0.95, fontsize=6.6)
    ax2.set_title(r"(b) Temperature $\beta$ & Fractional Gates")

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig4_hyperparameter_selection(
    mlp_records: list[dict],
    lenet_records: list[dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.1), constrained_layout=True)
    ax1, ax2, ax3 = axes
    records_by_arch = {"mlp": mlp_records, "lenet5": lenet_records}
    combo_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for combo, col in zip(COMBOS, combo_colors):
        sweep = _collect_uniform_sweep(records_by_arch[combo["arch"]], combo)
        if not sweep:
            continue
        lams = [r["config"]["l0_mults"][0] for r in sweep]
        errs = [r["final"]["test_err"] for r in sweep]
        ax1.plot(lams, errs, marker="o", markersize=3.5, linewidth=1.3, color=col, label=combo["title"])
    ax1.set_xscale("log")
    ax1.set_xlabel(r"$L_0$ Penalty scale $\lambda N$ ($N=60\mathrm{k}$)")
    ax1.set_ylabel("Test error (%)")
    ax1.set_ylim(0, 96)
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.axvline(0.1, color="#555555", linewidth=0.9, linestyle=":", label=r"Selected $\lambda N=0.1$")
    ax1.legend(loc="upper left", fontsize=6.2, frameon=True)
    ax1.set_title(r"(a) $L_{0_{hc}}$ Sensitivity vs. Penalty Scale ($N=60\mathrm{k}$)")

    for combo, col in zip(COMBOS, combo_colors):
        recs = records_by_arch[combo["arch"]]
        svd_mults = OPTIMAL_SPECS[(combo["arch"], combo["dataset"])]["svd_mults"]
        svd_runs = [
            r for r in recs
            if r.get("group") == combo["compare_group"]
            and r["config"]["method"] == "sparse_vd"
            and tuple(r["config"]["l0_mults"]) == svd_mults
        ]
        if not svd_runs:
            continue
        by_th: dict[float, list[dict]] = defaultdict(list)
        for r in svd_runs:
            for sw in r.get("thresh_sweep", []):
                by_th[float(sw["threshold"])].append(sw)
        ths = sorted(by_th)
        ers = [float(np.mean([s["test_err"] for s in by_th[t]])) for t in ths]
        ax2.plot(
            ths,
            ers,
            marker="s",
            markersize=3.5,
            linewidth=1.3,
            color=col,
            label=f"{combo['title']} ({_fmt_mults(svd_mults)})",
        )
    ax2.axvline(3.0, color="#555555", linewidth=0.9, linestyle=":")
    ax2.axvline(2.0, color="#1f77b4", linewidth=0.8, linestyle="--", alpha=0.7)
    ax2.text(3.12, 34, r"$\tau_\alpha=3$ (opt MN/LeNet)" + "\n" + r"$\tau_\alpha=2$ (opt FM MLP)", ha="left", fontsize=6.2, color="#333333")
    ax2.set_xlabel(r"Bayesian Sparse-VD threshold $\tau_\alpha$ ($\log\alpha \leq \tau_\alpha$)")
    ax2.set_ylabel("Test error (%)")
    ax2.set_ylim(0, 96)
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=5.8, frameon=True)
    ax2.set_title(r"(b) Sparse-VD Cutoff Sensitivity")

    layer_names = ["Conv1", "Conv2", "FC1", "FC2"]
    x = np.arange(len(layer_names))
    width = 0.36
    uniform = np.full(4, 0.1)
    separate = np.array([10.0, 0.5, 0.1, 0.1])
    bars_uniform = ax3.bar(x - width / 2, uniform, width, color="#9ecae1", label=r"$(0.1,0.1,0.1,0.1)/N$")
    bars_separate = ax3.bar(x + width / 2, separate, width, color="#1f77b4", label=r"$(10,0.5,0.1,0.1)/N$")
    ax3.set_yscale("log")
    ax3.set_ylim(0.05, 25)
    ax3.set_xticks(x)
    ax3.set_xticklabels(layer_names)
    ax3.set_ylabel(r"Layer penalty scale $\lambda_\ell N$")
    ax3.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax3.legend(loc="upper right", fontsize=6.2, frameon=True)
    ax3.bar_label(bars_uniform, labels=["0.1"] * 4, padding=2, fontsize=6.4)
    ax3.bar_label(bars_separate, labels=["10", "0.5", "0.1", "0.1"], padding=2, fontsize=6.4)

    lines_box = []
    for ds_key, ds_lbl in [("fashion_mnist", "FM"), ("mnist", "MN")]:
        unif = [
            r for r in lenet_records
            if r["config"]["dataset"] == ds_key and r["config"]["method"] == "hard_concrete"
            and r["config"]["l0_mults"] == [0.1]
        ]
        sep = [
            r for r in lenet_records
            if r["config"]["dataset"] == ds_key and r["config"]["method"] == "hard_concrete"
            and len(r["config"]["l0_mults"]) == 4
        ]
        if unif and sep:
            ue, uf = np.mean([r["final"]["test_err"] for r in unif]), np.mean([100.0 * r["final"]["effective_eval_flops_ratio"] for r in unif])
            se, sf = np.mean([r["final"]["test_err"] for r in sep]), np.mean([100.0 * r["final"]["effective_eval_flops_ratio"] for r in sep])
            lines_box.append(f"{ds_lbl}: 0.1/N {ue:.2f}%/{uf:.1f}% vs (10,.5,.1,.1) {se:.2f}%/{sf:.1f}%")
    if lines_box:
        ax3.text(
            0.02,
            0.03,
            "\n".join(lines_box),
            transform=ax3.transAxes,
            fontsize=5.8,
            va="bottom",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#bbbbbb", "alpha": 0.92},
        )
    ax3.set_title(r"(c) LeNet $0.1/N$ vs. $(10,0.5,0.1,0.1)/N$")

    fig.suptitle(
        "Hyperparameter sensitivity and provenance across architectures and datasets",
        fontsize=9.5,
        fontweight="bold",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_error_curve_panel(
    ax: plt.Axes,
    combo: dict,
    records: list[dict],
    panel_label: str | None = None,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    compact: bool = False,
) -> None:
    grouped = _group_stats(records, combo["compare_group"])
    spec = OPTIMAL_SPECS[(combo["arch"], combo["dataset"])]

    series_specs = [
        ("Dense", "dense", None, "#222222", 2.4, 3),
        (rf"Group-$L_1$ ({_fmt_mults(spec['gl1_mults'], compact=True)})", "group_l1", spec["gl1_mults"], "#1b7837", 2.25, 4),
        (rf"$L_{{0_{{\mathrm{{sep}}}}}}$ ({_fmt_mults(spec['l0_sep'], compact=True)})", "hard_concrete", spec["l0_sep"], "#0b5394", 2.4, 5),
    ]

    max_ep = 100 if combo["arch"] == "mlp" else 80
    for lbl, method, mults, color, lw, zord in series_specs:
        runs = [
            r
            for k, rs in grouped.items()
            if k[2] == method and (mults is None or k[3] == mults)
            for r in rs
        ]
        if not runs:
            continue
        epochs = [h["epoch"] for h in runs[0]["history"]]
        test_mean = np.mean([[h["test_err"] for h in r["history"]] for r in runs], axis=0)
        train_mean = np.mean([[100.0 - h["train_acc"] for h in r["history"]] for r in runs], axis=0)
        ax.plot(epochs, test_mean, color=color, linestyle="-", linewidth=lw, label=lbl, zorder=zord)
        ax.plot(epochs, train_mean, color=color, linestyle="--", linewidth=lw * 0.72, alpha=0.88, zorder=zord - 1)

    ax.set_xlim(0, max_ep)
    if combo["dataset"] == "fashion_mnist":
        ax.set_ylim(0.0, 20.0)
    elif combo["arch"] == "mlp":
        ax.set_ylim(0.0, 5.0)
    else:
        ax.set_ylim(0.0, 5.5)

    if show_xlabel:
        ax.set_xlabel("Epochs")
    if show_ylabel:
        ax.set_ylabel("Error (%)")
    title = f"({panel_label}) {combo['title']} — Error vs. Epochs" if panel_label else combo["title"]
    ax.set_title(title)
    ax.grid(True, linestyle="-", alpha=0.3)
    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.92,
        fontsize=5.2 if compact else 6.2,
        handlelength=1.2,
        borderpad=0.28,
        labelspacing=0.30,
    )


def make_fig5_error_curves(
    mlp_records: list[dict],
    lenet_records: list[dict],
    fig_dir: Path,
) -> None:
    records_by_arch = {"mlp": mlp_records, "lenet5": lenet_records}

    for combo in COMBOS:
        fig, ax = plt.subplots(figsize=(4.2, 2.75), constrained_layout=True)
        _plot_error_curve_panel(ax, combo, records_by_arch[combo["arch"]], panel_label=None, show_xlabel=True, show_ylabel=True, compact=False)
        fig.savefig(fig_dir / f"fig5_curves_{combo['short']}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(8.6, 1.72), constrained_layout=True)
    for ax, combo, lbl in zip(axes, COMBOS, ("a", "b", "c", "d")):
        _plot_error_curve_panel(ax, combo, records_by_arch[combo["arch"]], panel_label=lbl, show_xlabel=True, show_ylabel=(lbl == "a"), compact=True)
    fig.savefig(fig_dir / "fig5_error_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def print_summary_tables(mlp_records: list[dict], lenet_records: list[dict], latency_records: list[dict]) -> None:
    comparison_methods = {"dense", "dropout", "group_l1", "sparse_vd", "hard_concrete"}
    records_by_arch = {"mlp": mlp_records, "lenet5": lenet_records}

    for combo in COMBOS:
        print(f"\n=== {combo['title']} ({combo['compare_group']}) ===")
        grouped = _group_stats(records_by_arch[combo["arch"]], combo["compare_group"])
        for k, runs in sorted(grouped.items(), key=lambda kv: (kv[0][2], kv[0][3])):
            if k[2] not in comparison_methods:
                continue
            errs = [r["final"]["test_err"] for r in runs]
            bin_errs = [r["final"]["binary_test_err"] for r in runs]
            flps = [100.0 * r["final"]["effective_eval_flops_ratio"] for r in runs]
            prms = [100.0 * r["final"]["param_ratio"] for r in runs]
            fracs = [r["final"]["total_fractional_gates"] for r in runs]
            archs = [r["final"]["pruned_arch"] for r in runs]
            mult_str = "sep" if len(k[3]) > 1 else f"{k[3][0]:.2f}"
            print(
                f"n={len(runs)} {k[2]:14s} m={mult_str:5s} | "
                f"err={np.mean(errs):.2f}±{np.std(errs):.2f}% | "
                f"bin={np.mean(bin_errs):.2f}±{np.std(bin_errs):.2f}% | "
                f"effFLOP={np.mean(flps):.1f}±{np.std(flps):.1f}% | "
                f"params={np.mean(prms):.1f}% | frac={np.mean(fracs):.0f} | arch={archs[0]}"
            )

    print("\n=== Latency Summary ===")
    for lr in latency_records:
        print(lr)


def main() -> None:
    _set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mlp = json.loads((RESULTS_DIR / "mlp_results.json").read_text())
    lenet = json.loads((RESULTS_DIR / "lenet_results.json").read_text())
    lat_path = RESULTS_DIR / "latency_results.json"
    lat = json.loads(lat_path.read_text()) if lat_path.exists() else []

    make_fig1_pareto_and_collapse(mlp, lenet, FIG_DIR)
    make_fig2_lenet_and_diagnostics(lenet, lat, FIG_DIR / "fig2_lenet_latency.pdf")
    make_fig3_ablations(mlp, FIG_DIR / "fig3_ablations.pdf")
    make_fig4_hyperparameter_selection(mlp, lenet, FIG_DIR / "fig4_hyperparameter_selection.pdf")
    make_fig5_error_curves(mlp, lenet, FIG_DIR)
    print_summary_tables(mlp, lenet, lat)
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()

