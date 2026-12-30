#!/usr/bin/env python3
"""Build seven plain-language result charts (PNG + PDF) from committed summaries.

Sources (read-only, no raw predictions):
  results-summary/v4-laya-donor-decisionbank/stats/a1_descriptive.csv
  results-summary/v4-laya-donor-decisionbank/stats/secondary_slices.csv
  results-summary/v1-decisionbank-nextera/metrik-ringkas.csv
  results-summary/v2-decisionbank-nextera-full/metrik-ringkas.csv
  results-summary/v3-fresh-compare/stats/model_summary.csv
  results-summary/v4-fresh-ft/stats/model_summary.csv
  results-summary/v5-jev-decision-index/jev-summary.json
  results-summary/v5-jev-decision-index/next-laya-jev-decision-index-return/full/index.json
  results-summary/v1-decisionbank-nextera/manifest.json
  results-summary/v2-decisionbank-nextera-full/manifest.json

All values are read from those files; only labels, colors and layout are
hardcoded. Output is deterministic (matplotlib Agg, no timestamps).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

ORANGE = "#D55E00"
BLUE = "#0072B2"
GREEN = "#009E73"
PURPLE = "#CC79A7"
ORANGE_LIGHT = "#E69F65"
BLUE_LIGHT = "#6FA8D0"
UNSUPPORTED = "#CC6677"
GRID = "#D9D9D9"
TEXT = "#222222"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": "#666666",
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_a1() -> dict[tuple[str, str], dict[str, str]]:
    rows = read_csv_rows(
        ROOT / "results-summary/v4-laya-donor-decisionbank/stats/a1_descriptive.csv"
    )
    return {
        (r["slice_group"], r["slice"]): r for r in rows if r["split"] == "test"
    }


def read_metrik_overall(path: Path) -> float:
    rows = read_csv_rows(path)
    matches = [
        r
        for r in rows
        if r["split"] == "test"
        and r["stage"] == "after"
        and r["cal"] == "raw"
        and r["group"] == "overall"
        and r["name"] == "all"
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one overall row in {path}, got {len(matches)}")
    return float(matches[0]["accuracy"])


def read_train_rows(manifest_path: Path) -> int:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return int(data["dataset"]["sampling"]["train_rows"])


def read_v3() -> tuple[list[str], dict[tuple[str, str], float], dict[str, int]]:
    rows = read_csv_rows(
        ROOT / "results-summary/v3-fresh-compare/stats/model_summary.csv"
    )
    models: list[str] = []
    acc: dict[tuple[str, str], float] = {}
    n_rows: dict[str, int] = {}
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
        acc[(r["model"], r["scope"])] = float(r["micro_accuracy"])
        if r["scope"].startswith("dataset:"):
            n_rows[r["scope"]] = int(r["n_rows"])
    return models, acc, n_rows


V3_MODELS = ["arm2-transfer", "laya-zs", "julia-zs", "bekko-zs"]
V3_EXPECTED = {
    "arm2-transfer": {
        "seconds": 196.7,
        "params_m": 143.72,
        "acc": 0.5028773,
    },
    "laya-zs": {
        "seconds": 203.8,
        "params_m": 321.9,
        "acc": 0.41440022,
    },
    "julia-zs": {
        "seconds": 338.7,
        "params_m": 144.29,
        "acc": 0.43426732,
    },
    "bekko-zs": {
        "seconds": 418.4,
        "params_m": 68.0,
        "acc": 0.46084812,
    },
}


def read_v3_runtime() -> tuple[dict[str, dict[str, float]], int]:
    rows = read_csv_rows(
        ROOT / "results-summary/v3-fresh-compare/stats/model_summary.csv"
    )
    overall = [r for r in rows if r["scope"] == "overall"]
    if sorted(r["model"] for r in overall) != sorted(V3_MODELS):
        raise ValueError(
            f"unexpected overall models in v3 model_summary.csv: "
            f"{sorted(r['model'] for r in overall)}"
        )
    runtime: dict[str, dict[str, float]] = {}
    n_rows_seen: set[int] = set()
    for r in overall:
        model = r["model"]
        if int(r["n_cells"]) != 66:
            raise ValueError(f"unexpected n_cells for {model}: {r['n_cells']}")
        n_rows_seen.add(int(r["n_rows"]))
        runtime[model] = {
            "seconds": float(r["eval_seconds_max_rank"]),
            "params_m": float(r["params_m"]),
            "acc": float(r["micro_accuracy"]),
        }
    if len(n_rows_seen) != 1:
        raise ValueError(f"inconsistent n_rows across overall rows: {n_rows_seen}")
    for model, expected in V3_EXPECTED.items():
        got = runtime[model]
        if abs(got["seconds"] - expected["seconds"]) > 1e-6:
            raise ValueError(
                f"v3 timing drift for {model}: {got['seconds']} != {expected['seconds']}"
            )
        if abs(got["params_m"] - expected["params_m"]) > 1e-6:
            raise ValueError(
                f"v3 params drift for {model}: {got['params_m']} != {expected['params_m']}"
            )
        if abs(got["acc"] - expected["acc"]) > 1e-7:
            raise ValueError(
                f"v3 accuracy drift for {model}: {got['acc']} != {expected['acc']}"
            )
    return runtime, next(iter(n_rows_seen))


def read_v4() -> tuple[list[str], dict[tuple[str, str, str, str], tuple[float, int]]]:
    rows = read_csv_rows(
        ROOT / "results-summary/v4-fresh-ft/stats/model_summary.csv"
    )
    models: list[str] = []
    values: dict[tuple[str, str, str, str], tuple[float, int]] = {}
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
        key = (r["model"], r["dataset_key"], r["split"], r["task"])
        values[key] = (float(r["accuracy"]), int(r["n_labeled"]))
    return models, values


def save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        path = out_dir / f"{stem}{suffix}"
        if suffix == ".png":
            kw = {"dpi": 180}
        else:
            kw = {"metadata": {"CreationDate": None, "ModDate": None}}
        fig.savefig(path, bbox_inches="tight", facecolor="white", **kw)
        try:
            shown = path.relative_to(ROOT)
        except ValueError:
            shown = path
        print(f"wrote {shown}")
    plt.close(fig)


def style_axis(ax: plt.Axes, xlabel: str = "Accuracy (%)") -> None:
    ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.tick_params(axis="y", length=0)


def pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def chart_a(a1: dict[tuple[str, str], dict[str, str]], out_dir: Path) -> None:
    overall = a1[("overall", "all")]
    n_total = int(overall["n"])
    laya_zs = float(overall["acc_a1_zero_shot"])
    next_laya_ft = float(overall["acc_arm2_ft"])
    laya_ft = float(overall["acc_a2_laya_ft"])
    next_laya_small = read_metrik_overall(
        ROOT / "results-summary/v1-decisionbank-nextera/metrik-ringkas.csv"
    )
    next_laya_full = read_metrik_overall(
        ROOT / "results-summary/v2-decisionbank-nextera-full/metrik-ringkas.csv"
    )
    small_rows = read_train_rows(
        ROOT / "results-summary/v1-decisionbank-nextera/manifest.json"
    )
    full_rows = read_train_rows(
        ROOT / "results-summary/v2-decisionbank-nextera-full/manifest.json"
    )

    labels = [
        "Laya — zero-shot (no training)",
        f"Next-Laya — {small_rows:,} training rows",
        f"Next-Laya — {full_rows:,} training rows",
        "Laya — full fine-tune",
    ]
    values = [laya_zs, next_laya_small, next_laya_full, laya_ft]
    colors = [BLUE_LIGHT, ORANGE_LIGHT, ORANGE, BLUE]

    fig, ax = plt.subplots(figsize=(11.2, 4.5))
    y = list(range(len(labels)))
    ax.barh(y, [v * 100 for v in values], color=colors, height=0.58)
    ax.set_yticks(y, labels, fontsize=12.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    style_axis(ax)
    ax.set_title(
        f"DecisionBank test accuracy ({n_total:,} questions)",
        fontsize=14,
        pad=14,
        loc="left",
    )
    for yi, v in zip(y, values):
        ax.text(
            v * 100 + 1.2,
            yi,
            pct(v),
            va="center",
            ha="left",
            fontsize=11.5,
            fontweight="bold",
        )
    fig.tight_layout()
    save(fig, out_dir, "plain_decisionbank_overall")


def chart_b(
    a1: dict[tuple[str, str], dict[str, str]], out_dir: Path
) -> None:
    qtype_rows = [
        ("overall", "All questions"),
        ("choice", "Choice"),
        ("score", "Score"),
        ("noul", "Yes/No"),
    ]
    family_rows = [
        ("boolq", "BoolQ"),
        ("helpsteer3_pref", "HelpSteer3 preference"),
        ("imdb", "IMDb"),
        ("j11_llm_router", "J11 LLM router"),
        ("mnli", "MNLI"),
        ("prosocial_safety", "Prosocial safety"),
        ("rules_boolean", "Rules boolean"),
    ]
    family_readable = dict(family_rows)
    overall = a1[("overall", "all")]
    n_total = int(overall["n"])
    full_rows = read_train_rows(
        ROOT / "results-summary/v2-decisionbank-nextera-full/manifest.json"
    )
    next_laya_label = f"Next-Laya ({full_rows:,} training rows)"
    laya_label = "Laya (full fine-tune)"

    sec_rows = read_csv_rows(
        ROOT / "results-summary/v4-laya-donor-decisionbank/stats/secondary_slices.csv"
    )
    non_sig: list[str] = []
    for r in sec_rows:
        if r["sig_bh_0_05"].strip().lower() == "true":
            continue
        if r["slice_group"] == "family":
            non_sig.append(family_readable.get(r["slice"], r["slice"]))
        elif r["slice_group"] == "qtype":
            non_sig.append(r["slice"])
        else:
            non_sig.append(r["slice"].replace("_", " "))
    if non_sig:
        sig_note = (
            "All differences shown are statistically significant except "
            + ", ".join(non_sig)
            + "."
        )
    else:
        sig_note = "All differences shown are statistically significant."

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2))

    def draw_panel(
        ax: plt.Axes,
        rows: list[tuple[str, str]],
        title: str,
    ) -> None:
        n_rows = len(rows)
        ys = list(range(n_rows))
        h = 0.36
        next_vals = []
        laya_vals = []
        for key, _ in rows:
            if key == "overall":
                rec = a1[("overall", "all")]
            else:
                group = "qtype" if key in dict(qtype_rows) else "family"
                rec = a1[(group, key)]
            next_vals.append(float(rec["acc_arm2_ft"]) * 100)
            laya_vals.append(float(rec["acc_a2_laya_ft"]) * 100)
        next_y = [yi - h / 2 for yi in ys]
        laya_y = [yi + h / 2 for yi in ys]
        ax.barh(next_y, next_vals, height=h, color=ORANGE, label=next_laya_label)
        ax.barh(laya_y, laya_vals, height=h, color=BLUE, label=laya_label)
        ax.set_yticks(ys, [label for _, label in rows], fontsize=11)
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        style_axis(ax)
        ax.set_title(title, fontsize=12.5, pad=10, loc="left")
        for yi, v in zip(next_y, next_vals):
            ax.text(v + 1.2, yi, f"{v:.1f}%", va="center", ha="left", fontsize=10)
        for yi, v in zip(laya_y, laya_vals):
            ax.text(v + 1.2, yi, f"{v:.1f}%", va="center", ha="left", fontsize=10)

    draw_panel(axes[0], qtype_rows, "By question type")
    draw_panel(axes[1], family_rows, "By source dataset")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=2,
        frameon=False,
        fontsize=11.5,
    )
    fig.suptitle(
        f"DecisionBank test accuracy by slice: {next_laya_label} vs {laya_label}; n={n_total:,}",
        fontsize=13.2,
        y=0.985,
    )
    fig.text(0.5, 0.012, sig_note, ha="center", va="bottom", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.88))
    save(fig, out_dir, "plain_decisionbank_slices")


def chart_c(out_dir: Path) -> None:
    models, acc, n_rows = read_v3()
    dataset_order = [
        ("chris0035_enterprise", "Chris0035 enterprise"),
        ("decisiongator", "DecisionGator"),
        ("delvix_cyber", "Delvix Cyber"),
        ("liveqa_moderation", "LiveQA moderation"),
        ("tamarillo_refusal", "Tamarillo refusal"),
        ("tamarillo_routing", "Tamarillo routing"),
    ]
    model_style = {
        "arm2-transfer": ("Next-Laya (fine-tuned on DecisionBank)", ORANGE),
        "laya-zs": ("Laya (zero-shot)", BLUE),
        "julia-zs": ("Julia 1 (zero-shot)", GREEN),
        "bekko-zs": ("Bekko (zero-shot)", PURPLE),
    }
    model_order = [m for m in ["arm2-transfer", "laya-zs", "julia-zs", "bekko-zs"] if m in models]
    n_models = len(model_order)
    h = 0.19
    offsets = {
        4: [-0.30, -0.10, 0.10, 0.30],
        3: [-0.21, 0.0, 0.21],
        2: [-0.11, 0.11],
        1: [0.0],
    }[n_models]

    fig, ax = plt.subplots(figsize=(12.2, 9.0))
    ys = list(range(len(dataset_order)))
    for idx, model in enumerate(model_order):
        label, color = model_style[model]
        vals = []
        for key, _ in dataset_order:
            vals.append(acc[(model, f"dataset:{key}")] * 100)
        bar_y = [yi + offsets[idx] for yi in ys]
        ax.barh(bar_y, vals, height=h, color=color, label=label)
        for yi, v in zip(bar_y, vals):
            ax.text(v + 1.0, yi, f"{v:.1f}%", va="center", ha="left", fontsize=11.5)

    row_labels = []
    for key, name in dataset_order:
        n = n_rows[f"dataset:{key}"]
        row_labels.append(f"{name} (n={n:,})")
    ax.set_yticks(ys, row_labels, fontsize=12.5)
    ax.set_ylim(len(dataset_order) - 0.5, -0.5)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    style_axis(ax)
    ax.set_xlabel("Accuracy (%)", fontsize=12.5)
    ax.tick_params(axis="x", labelsize=12)
    fig.tight_layout(rect=(0, 0.0, 1, 0.855))
    fig.text(
        0.5,
        0.985,
        "Fresh arena accuracy by dataset (zero-shot baselines vs fine-tuned Next-Laya)",
        ha="center",
        va="top",
        fontsize=15.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.947,
        "Mixed training regimes: Next-Laya was fine-tuned on DecisionBank; the other three models were not.",
        ha="center",
        va="top",
        fontsize=12,
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=4,
        frameon=False,
        fontsize=12,
        columnspacing=1.4,
        handlelength=1.4,
    )
    save(fig, out_dir, "plain_fresh_arena")


def chart_d(out_dir: Path) -> None:
    models, values = read_v4()
    cells = [
        ("decisiongator", "test", "yes_no", "DecisionGator yes/no test"),
        ("decisiongator", "test", "choices", "DecisionGator choices test"),
        ("routing", "phi4_ood_test", "routing", "Routing phi4 unseen test"),
        ("refusal", "phi4_disclaimer_stress", "refusal", "Refusal phi4 disclaimer stress"),
    ]
    model_style = {
        "arm2": ("Next-Laya (fine-tuned)", ORANGE),
        "laya": ("Laya (fine-tuned)", BLUE),
        "julia": ("Julia 1 (fine-tuned)", GREEN),
        "bekko": ("Bekko (fine-tuned)", PURPLE),
    }
    model_order = [m for m in ["arm2", "laya", "julia", "bekko"] if m in models]
    n_models = len(model_order)
    h = 0.19
    offsets = {
        4: [-0.30, -0.10, 0.10, 0.30],
        3: [-0.21, 0.0, 0.21],
        2: [-0.11, 0.11],
        1: [0.0],
    }[n_models]

    # Verify which non-shown cells are tied at 100% across all models.
    shown = {(ds, sp, task) for ds, sp, task, _ in cells}
    other_tied_100: list[tuple[str, str, str]] = []
    other_not_tied: list[tuple[str, str, str]] = []
    all_cell_keys = sorted({(ds, sp, task) for (_, ds, sp, task) in values})
    for ds, sp, task in all_cell_keys:
        if (ds, sp, task) in shown:
            continue
        accs = [values[(m, ds, sp, task)][0] for m in model_order]
        if all(abs(a - 1.0) < 1e-12 for a in accs):
            other_tied_100.append((ds, sp, task))
        else:
            other_not_tied.append((ds, sp, task))
    assert other_not_tied, "unexpected: all other cells tied at 100%"
    assert all(
        (ds in ("routing", "refusal")) for ds, _, _ in other_tied_100
    ), f"unexpected tied cells: {other_tied_100}"
    tied_note = (
        "Other routing and refusal cells (validation and synthetic): "
        "all four models scored 100%."
    )

    fig, ax = plt.subplots(figsize=(12.2, 7.2))
    ys = list(range(len(cells)))
    row_labels = []
    for ds, sp, task, name in cells:
        n = values[(model_order[0], ds, sp, task)][1]
        row_labels.append(f"{name} (n={n})")
        for m in model_order:
            assert values[(m, ds, sp, task)][1] == n
    n_counts = [values[(model_order[0], ds, sp, task)][1] for ds, sp, task, _ in cells]

    for idx, model in enumerate(model_order):
        label, color = model_style[model]
        vals = [
            values[(model, ds, sp, task)][0] * 100
            for ds, sp, task, _ in cells
        ]
        bar_y = [yi + offsets[idx] for yi in ys]
        ax.barh(bar_y, vals, height=h, color=color, label=label)
        for yi, v in zip(bar_y, vals):
            ax.text(v + 1.0, yi, f"{v:.1f}%", va="center", ha="left", fontsize=11.5)

    ax.set_yticks(ys, row_labels, fontsize=12.5)
    ax.set_ylim(len(cells) - 0.5, -0.5)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    style_axis(ax)
    ax.set_xlabel("Accuracy (%)", fontsize=12.5)
    ax.tick_params(axis="x", labelsize=12)
    fig.tight_layout(rect=(0, 0.09, 1, 0.865))
    fig.text(
        0.5,
        0.985,
        "After fine-tuning on three new arenas: key test results",
        ha="center",
        va="top",
        fontsize=15.5,
        fontweight="bold",
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=4,
        frameon=False,
        fontsize=12,
        columnspacing=1.6,
        handlelength=1.4,
    )
    fig.text(0.5, 0.012, tied_note, ha="center", va="bottom", fontsize=12.5)
    save(fig, out_dir, "plain_finetuned_cells")


def chart_e(out_dir: Path) -> None:
    js = json.loads(
        (ROOT / "results-summary/v5-jev-decision-index/jev-summary.json").read_text(
            encoding="utf-8"
        )
    )
    counts = js["results"]["counts"]
    ok = int(counts["ok"])
    unsupported = int(counts["unsupported"])
    completed = int(js["results"]["completed"])
    if ok + unsupported != completed:
        raise ValueError("ok + unsupported != completed")
    decision_index = float(js["results"]["decision_index"])

    index_path = (
        ROOT
        / "results-summary/v5-jev-decision-index/next-laya-jev-decision-index-return/full/index.json"
    )
    idx = json.loads(index_path.read_text(encoding="utf-8"))
    benchmarks = idx["benchmarks"]
    n_benchmarks = len(benchmarks)
    n_zero = sum(1 for b in benchmarks.values() if float(b.get("coverage", -1)) == 0.0)

    ok_pct = ok / completed * 100
    un_pct = unsupported / completed * 100

    fig, ax = plt.subplots(figsize=(11.2, 3.5))
    ax.barh([0], [ok_pct], height=0.5, color=BLUE)
    ax.barh([0], [un_pct], left=[ok_pct], height=0.5, color=UNSUPPORTED)
    ax.text(
        ok_pct / 2,
        0,
        f"Answered\n{ok:,} ({ok_pct:.1f}%)",
        ha="center",
        va="center",
        color="white",
        fontsize=11,
        fontweight="bold",
        linespacing=1.35,
    )
    ax.text(
        ok_pct + un_pct / 2,
        0,
        f"Unsupported (counted wrong)\n{unsupported:,} ({un_pct:.1f}%)",
        ha="center",
        va="center",
        color="white",
        fontsize=11,
        fontweight="bold",
        linespacing=1.35,
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"Share of {completed:,} scored requests", fontsize=11)
    ax.set_title(
        f"JEV Decision Index public suite 0.3: what happened to {completed:,} requests",
        fontsize=13.5,
        pad=16,
        loc="left",
    )
    note = (
        f"Scores as-scored on the frozen public suite; not a Full score. "
        f"0 answered on {n_zero} of {n_benchmarks} benchmarks."
    )
    note2 = (
        f"Reported index {decision_index:.2f} "
        "(depends heavily on how many requests are answered)."
    )
    fig.text(0.5, -0.01, note, ha="center", va="top", fontsize=11.5)
    fig.text(0.5, -0.105, note2, ha="center", va="top", fontsize=11.5)
    fig.tight_layout()
    save(fig, out_dir, "plain_jev_coverage")


def chart_f(out_dir: Path) -> None:
    runtime, _n_rows = read_v3_runtime()
    rows = [
        ("arm2-transfer", "Next-Laya (DecisionBank fine-tuned)", ORANGE),
        ("laya-zs", "Laya (zero-shot)", BLUE),
        ("julia-zs", "Julia 1 (zero-shot)", GREEN),
        ("bekko-zs", "Bekko (zero-shot)", PURPLE),
    ]
    rows.sort(key=lambda item: runtime[item[0]]["seconds"])
    labels = [label for _, label, _ in rows]
    values = [runtime[model]["seconds"] for model, _, _ in rows]
    colors = [color for _, _, color in rows]

    fig, ax = plt.subplots(figsize=(11.2, 4.3))
    y = list(range(len(rows)))
    ax.barh(y, values, color=colors, height=0.58)
    ax.set_yticks(y, labels, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, 470)
    ax.set_xticks([0, 100, 200, 300, 400])
    style_axis(ax, xlabel="Evaluation time (seconds)")
    ax.set_title(
        "Fresh-arena evaluation time (29,284 rows, 2×T4)",
        fontsize=14,
        pad=42,
        loc="left",
    )
    ax.text(
        0.0,
        1.02,
        "Seconds per full evaluation pass; lower is faster. One run per model.\n"
        "Includes preprocessing/tokenization; not a pure forward-pass latency benchmark.",
        transform=ax.transAxes,
        fontsize=9.8,
        color="#555555",
        va="bottom",
        ha="left",
        linespacing=1.35,
    )
    for yi, v in zip(y, values):
        ax.text(
            v + 5.0,
            yi,
            f"{v:.1f} s",
            va="center",
            ha="left",
            fontsize=11.5,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.text(
        0.5,
        -0.015,
        "One full evaluation pass including tokenization/preprocessing; "
        "not a controlled latency benchmark.",
        ha="center",
        va="top",
        fontsize=10.5,
    )
    fig.text(
        0.5,
        -0.085,
        "Mixed regime: Next-Laya was fine-tuned on DecisionBank; baselines were zero-shot.",
        ha="center",
        va="top",
        fontsize=10.5,
    )
    save(fig, out_dir, "plain_inference_time")


def chart_g(out_dir: Path) -> None:
    runtime, _n_rows = read_v3_runtime()
    model_style = {
        "arm2-transfer": ("Next-Laya", ORANGE, "o"),
        "laya-zs": ("Laya", BLUE, "s"),
        "julia-zs": ("Julia 1", GREEN, "^"),
        "bekko-zs": ("Bekko", PURPLE, "D"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))

    # Panel A: evaluation time vs overall accuracy.
    ax = axes[0]
    for model in V3_MODELS:
        label, color, marker = model_style[model]
        rec = runtime[model]
        ax.scatter(
            rec["seconds"],
            rec["acc"] * 100,
            s=120,
            marker=marker,
            color=color,
            edgecolors="white",
            linewidths=0.8,
            zorder=4,
            label=label,
        )
    next_rec = runtime["arm2-transfer"]
    ax.scatter(
        next_rec["seconds"],
        next_rec["acc"] * 100,
        s=420,
        marker="o",
        facecolors="none",
        edgecolors=TEXT,
        linewidths=1.8,
        zorder=5,
    )
    ax.annotate(
        "Pareto frontier: Next-Laya only",
        xy=(next_rec["seconds"] + 2.0, next_rec["acc"] * 100 + 0.2),
        xytext=(245, 51.9),
        fontsize=10.5,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": TEXT, "linewidth": 1.0},
        ha="left",
        va="center",
    )
    ax.text(
        188,
        52.55,
        "better: faster & more accurate",
        fontsize=9.5,
        style="italic",
        color="#666666",
    )
    laya = runtime["laya-zs"]
    ax.annotate(
        "Laya",
        xy=(laya["seconds"], laya["acc"] * 100),
        xytext=(laya["seconds"] + 9, laya["acc"] * 100 - 0.15),
        fontsize=10.5,
        va="center",
        ha="left",
    )
    julia = runtime["julia-zs"]
    ax.annotate(
        "Julia 1",
        xy=(julia["seconds"], julia["acc"] * 100),
        xytext=(julia["seconds"] + 10, julia["acc"] * 100 - 0.25),
        fontsize=10.5,
        va="center",
        ha="left",
    )
    bekko = runtime["bekko-zs"]
    ax.annotate(
        "Bekko",
        xy=(bekko["seconds"], bekko["acc"] * 100),
        xytext=(bekko["seconds"] - 8, bekko["acc"] * 100 - 0.85),
        fontsize=10.5,
        va="center",
        ha="right",
    )
    ax.annotate(
        "Next-Laya",
        xy=(next_rec["seconds"], next_rec["acc"] * 100),
        xytext=(next_rec["seconds"] + 10, next_rec["acc"] * 100 - 0.55),
        fontsize=10.5,
        va="center",
        ha="left",
    )
    ax.set_xlim(185, 445)
    ax.set_ylim(38.5, 53.1)
    ax.set_xticks([200, 250, 300, 350, 400])
    ax.set_yticks([40, 42, 44, 46, 48, 50, 52])
    ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Evaluation time (seconds)", fontsize=11)
    ax.set_ylabel("Overall accuracy (%)", fontsize=11)
    ax.set_title("A. Evaluation time vs overall accuracy", fontsize=12.5, pad=10, loc="left")

    # Panel B: model size (parameters) vs overall accuracy.
    ax = axes[1]
    bekko_rec = runtime["bekko-zs"]
    frontier = [bekko_rec, next_rec]
    ax.plot(
        [r["params_m"] for r in frontier],
        [r["acc"] * 100 for r in frontier],
        linestyle=(0, (4, 3)),
        color="#555555",
        linewidth=1.4,
        zorder=1,
    )
    for model in V3_MODELS:
        label, color, marker = model_style[model]
        rec = runtime[model]
        ax.scatter(
            rec["params_m"],
            rec["acc"] * 100,
            s=120,
            marker=marker,
            color=color,
            edgecolors="white",
            linewidths=0.8,
            zorder=4,
            label=label,
        )
    for rec in frontier:
        ax.scatter(
            rec["params_m"],
            rec["acc"] * 100,
            s=420,
            marker="o",
            facecolors="none",
            edgecolors=TEXT,
            linewidths=1.8,
            zorder=5,
        )
    ax.annotate(
        "Pareto frontier:\nNext-Laya + Bekko",
        xy=(next_rec["params_m"], next_rec["acc"] * 100),
        xytext=(170, 48.4),
        fontsize=10.5,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": TEXT, "linewidth": 1.0},
        ha="left",
        va="center",
    )
    ax.text(
        42,
        52.55,
        "better: smaller & more accurate",
        fontsize=9.5,
        style="italic",
        color="#666666",
    )
    ax.annotate(
        "Bekko",
        xy=(bekko_rec["params_m"], bekko_rec["acc"] * 100),
        xytext=(bekko_rec["params_m"] + 7, bekko_rec["acc"] * 100 - 1.15),
        fontsize=10.5,
        va="center",
        ha="left",
    )
    ax.annotate(
        "Next-Laya",
        xy=(next_rec["params_m"], next_rec["acc"] * 100),
        xytext=(next_rec["params_m"] + 8, next_rec["acc"] * 100 + 0.8),
        fontsize=10.5,
        va="center",
        ha="left",
    )
    laya = runtime["laya-zs"]
    ax.annotate(
        "Laya",
        xy=(laya["params_m"], laya["acc"] * 100),
        xytext=(laya["params_m"] + 8, laya["acc"] * 100),
        fontsize=10.5,
        va="center",
        ha="left",
    )
    julia = runtime["julia-zs"]
    ax.annotate(
        "Julia 1",
        xy=(julia["params_m"], julia["acc"] * 100),
        xytext=(julia["params_m"] + 8, julia["acc"] * 100 - 0.35),
        fontsize=10.5,
        va="center",
        ha="left",
    )
    ax.set_xlim(40, 360)
    ax.set_ylim(38.5, 53.1)
    ax.set_xticks([50, 100, 150, 200, 250, 300, 350])
    ax.set_yticks([40, 42, 44, 46, 48, 50, 52])
    ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Parameters (millions)", fontsize=11)
    ax.set_ylabel("Overall accuracy (%)", fontsize=11)
    ax.set_title("B. Model size vs overall accuracy", fontsize=12.5, pad=10, loc="left")

    fig.suptitle(
        "Fresh-arena Pareto views: evaluation time and model size vs overall accuracy",
        fontsize=14,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0.16, 1, 0.94))
    footnote = (
        "Accuracy uses the 29,194 labeled rows and is a descriptive pooled summary; protocol "
        "forbids pooled claims (per-dataset/per-cell results are primary). Next-Laya was "
        "DecisionBank fine-tuned; baselines were zero-shot. Time = one 2×T4 run including "
        "preprocessing, not a controlled latency benchmark. Frontier uses point estimates "
        "only; 95% intervals overlap widely."
    )
    fig.text(
        0.5,
        0.012,
        footnote,
        ha="center",
        va="bottom",
        fontsize=9.5,
        linespacing=1.35,
        wrap=True,
    )
    save(fig, out_dir, "plain_pareto_time_accuracy")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/figures"),
        help="Output directory, relative to repo root (default: docs/figures)",
    )
    args = parser.parse_args()
    out_dir = args.out if args.out.is_absolute() else ROOT / args.out

    a1 = read_a1()
    chart_a(a1, out_dir)
    chart_b(a1, out_dir)
    chart_c(out_dir)
    chart_d(out_dir)
    chart_e(out_dir)
    chart_f(out_dir)
    chart_g(out_dir)


if __name__ == "__main__":
    main()
