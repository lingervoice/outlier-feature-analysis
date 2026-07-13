import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, MaxNLocator


METRICS = ["precision", "recall", "fpr"]

# 方法显示顺序与样式。表中没有的方法会自动跳过。
METHOD_STYLE = {
    "oga":          {"name": "OGA",               "color": "#1f77b4", "marker": "o", "linestyle": "--"},
    "identity":     {"name": "Identity",          "color": "#8c564b", "marker": "s", "linestyle": "--"},
    "datainf":      {"name": "DataInf",           "color": "#e377c2", "marker": "*", "linestyle": "--"},
    "lissa":        {"name": "LiSSA",             "color": "#7f7f7f", "marker": "X", "linestyle": "--"},
    "self_datainf": {"name": "Self-DataInf",      "color": "#bcbd22", "marker": "P", "linestyle": "--"},
    "self_lissa":   {"name": "Self-LiSSA",        "color": "#17becf", "marker": "+", "linestyle": "--"},

    # 新增 direct baselines
    "cleanlab":     {"name": "Cleanlab/CL",       "color": "#ff7f0e", "marker": "h", "linestyle": "--"},
    "el2n":         {"name": "EL2N",              "color": "#a55194", "marker": ">", "linestyle": "--"},
    "prototype":    {"name": "Prototype-based",   "color": "#393b79", "marker": "<", "linestyle": "--"},
    "deep_knn":     {"name": "Deep kNN",          "color": "#637939", "marker": "d", "linestyle": "--"},

    # OFA / feature baselines
    "ofa-knn":      {"name": "OFA-KNN",       "color": "#2ca02c", "marker": "^", "linestyle": "-"},
    "ofa-l2":       {"name": "OFA-L2",        "color": "#d62728", "marker": "D", "linestyle": "-"},
    "ofa-l1":       {"name": "OFA-L1",        "color": "#9467bd", "marker": "v", "linestyle": "-"},
}

METHOD_ORDER = [
    "oga", "identity", "datainf", "lissa", "self_datainf", "self_lissa",
    "cleanlab", "el2n", "prototype", "deep_knn", "ofa-knn", "ofa-l2", "ofa-l1",
]

# 重点方法：加粗显示
FOCUS_METHODS = {"Feature-KNN", "Feature-L2", "Feature-L1"}

# 新增 baseline：略微突出，但不超过 OFA 主方法
NEW_BASELINES = {"Cleanlab/CL", "EL2N", "Prototype-based", "Deep kNN"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=str,
        default="./tiny-imagenet-noise_class.csv",
        help="Path to result table. Supports .csv/.xlsx."
    )
    parser.add_argument(
        "--sheet_name",
        type=str,
        default=None,
        help="Sheet name for xlsx input. If omitted, the first sheet is used."
    )
    parser.add_argument(
        "--output_png",
        type=str,
        default="tiny-imagenet_metrics_comparison.png",
        help="Output figure path."
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--select_methods",
        type=str,
        default="",
        help=(
            "Optional comma-separated method prefixes to plot. "
            "Example: cleanlab,el2n,prototype,deep_knn,ofa-knn,ofa-l2,ofa-l1. "
            "If empty, all complete methods in the table are plotted."
        )
    )
    parser.add_argument(
        "--legend_ncol",
        type=int,
        default=0,
        help="Number of legend columns. 0 means automatic."
    )
    return parser.parse_args()


def read_result_table(path, sheet_name=None):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path, sheet_name=sheet_name if sheet_name is not None else 0)
    return pd.read_csv(path)


def infer_method_prefixes(df, select_methods=None):
    """从 *_precision / *_recall / *_fpr 自动推断完整方法前缀。"""
    suffixes = [f"_{m}" for m in METRICS]
    prefix_sets = []

    for suffix in suffixes:
        prefixes = {c[:-len(suffix)] for c in df.columns if c.endswith(suffix)}
        prefix_sets.append(prefixes)

    common = set.intersection(*prefix_sets)
    if select_methods:
        selected = [x.strip() for x in select_methods.split(",") if x.strip()]
        selected_set = set(selected)
        common = common.intersection(selected_set)

    ordered = [p for p in METHOD_ORDER if p in common]
    extra = sorted([p for p in common if p not in METHOD_ORDER])
    return ordered + extra


def fallback_style(prefix, idx):
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "d", "<", ">"]
    linestyles = ["-", "--", "-.", ":"]
    return {
        "name": prefix,
        "color": f"C{idx % 10}",
        "marker": markers[idx % len(markers)],
        "linestyle": linestyles[idx % len(linestyles)],
    }


def build_methods(df, select_methods=None):
    method_prefixes = infer_method_prefixes(df, select_methods=select_methods)
    if len(method_prefixes) == 0:
        raise ValueError(
            "没有找到完整的 *_precision / *_recall / *_fpr 方法列。"
            "请检查表头或 --select_methods 参数。"
        )

    methods = []
    for i, prefix in enumerate(method_prefixes):
        style = METHOD_STYLE.get(prefix, fallback_style(prefix, i))
        methods.append((prefix, style["name"], style["color"], style["marker"], style["linestyle"]))
    return methods


def set_adaptive_ylim(ax, metric, values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    ymax = float(np.nanmax(values)) if len(values) > 0 else 1.0

    if metric == "precision":
        ax.set_ylim(0, min(1.0, max(0.05, ymax + 0.08)))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))

    elif metric == "recall":
        ax.set_ylim(0, min(1.0, max(0.05, ymax * 1.12 + 0.02)))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))

    elif metric == "fpr":
        upper = max(0.005, ymax * 1.25)
        ax.set_ylim(0, upper)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))


def plot_metrics(df, methods, output_png, dpi=300, legend_ncol=0):
    df = df.sort_values("k_ratio").reset_index(drop=True)
    x = df["k_ratio"].to_numpy(dtype=float)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "legend.title_fontsize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
    })

    fig_width = max(16.0, 0.85 * len(methods) + 8.5)
    fig, axes = plt.subplots(1, 3, figsize=(fig_width, 4.6), sharex=True)

    metric_info = [
        ("precision", "Precision", "Precision vs. k"),
        ("recall", "Recall", "Recall vs. k"),
        ("fpr", "False Positive Rate", "False Positive Rate vs. k"),
    ]

    handles, labels = [], []

    for ax, (metric, ylabel, title) in zip(axes, metric_info):
        metric_cols = [f"{prefix}_{metric}" for prefix, *_ in methods if f"{prefix}_{metric}" in df.columns]
        metric_values = df[metric_cols].to_numpy(dtype=float).ravel()

        for prefix, name, color, marker, linestyle in methods:
            col_name = f"{prefix}_{metric}"
            if col_name not in df.columns:
                print(f"警告: 列 {col_name} 不存在，跳过 {name}")
                continue

            y = df[col_name].to_numpy(dtype=float)
            is_focus = name in FOCUS_METHODS
            is_new = name in NEW_BASELINES

            line, = ax.plot(
                x,
                y,
                label=name,
                color=color,
                linestyle=linestyle,
                marker=marker,
                linewidth=2. if is_focus else 1.,
                markersize=6.8 if is_focus else 5.4,
                markeredgewidth=0.9,
                alpha=1.0 if is_focus else (0.92 if is_new else 0.74),
                zorder=4 if is_focus else (3 if is_new else 2),
            )

            if metric == "precision":
                handles.append(line)
                labels.append(name)

        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v * 100:g}%" for v in x], rotation=35, ha="right")

        ax.set_xlabel("k ratio / selected samples (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=7, fontweight="bold")

        ax.grid(True, which="major", linestyle="--", linewidth=0.7, alpha=0.35)
        ax.grid(True, which="minor", axis="x", linestyle=":", linewidth=0.45, alpha=0.20)

        set_adaptive_ylim(ax, metric, metric_values)

    if legend_ncol <= 0:
        legend_ncol = min(7, max(1, int(np.ceil(len(labels) / 2))))

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.045),
        ncol=legend_ncol,
        frameon=False,
        title="Methods",
        handlelength=2.4,
        columnspacing=1.25,
        labelspacing=0.45,
    )

    fig.align_ylabels(axes)
    fig.tight_layout(rect=[0, 0.15, 1, 1])

    out_dir = os.path.dirname(output_png)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    plt.savefig(
        output_png,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close()

    print(f"对比图片已保存至: {output_png}")


def main():
    args = parse_args()

    df = read_result_table(args.data_path, args.sheet_name)
    if "k_ratio" not in df.columns:
        raise ValueError("输入表中必须包含 k_ratio 列。")

    methods = build_methods(df, select_methods=args.select_methods)

    print("将绘制以下方法：")
    for prefix, name, *_ in methods:
        print(f"  {prefix} -> {name}")

    plot_metrics(
        df=df,
        methods=methods,
        output_png=args.output_png,
        dpi=args.dpi,
        legend_ncol=args.legend_ncol,
    )


if __name__ == "__main__":
    main()