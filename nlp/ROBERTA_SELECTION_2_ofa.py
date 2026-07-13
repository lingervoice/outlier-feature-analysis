import matplotlib.pyplot as plt
import numpy as np
import pickle
from matplotlib.lines import Line2D

# LOAD DATA
with open('saved_ofa_roberta/qnli.pkl', 'rb') as f:
    qnli = pickle.load(f)
with open('saved_ofa_roberta/sst2.pkl', 'rb') as f:
    sst2 = pickle.load(f)
with open('saved_ofa_roberta/qqp.pkl', 'rb') as f:
    qqp = pickle.load(f)
with open('saved_ofa_roberta/mrpc.pkl', 'rb') as f:
    mrpc = pickle.load(f)


def stack_metric(accs, method, metric_name="accuracy"):
    return np.array([run[metric_name] for run in accs[method]], dtype=np.float32)


def plot_one_curve(ax, x, arr, color, label=None, lw=2.0):
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    ax.plot(x, mean, color=color, lw=lw, label=label)
    ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=color)


def plot_sub(ax, results, title, metric_name="accuracy"):
    ax.margins(x=0)
    x = list(range(1, len(results['outlier'][0][metric_name]) + 1))

    plot_one_curve(ax, x, stack_metric(results, 'outlier', metric_name), 'tab:red', lw=2.5)
    plot_one_curve(ax, x, stack_metric(results, 'feature_energy', metric_name), 'tab:brown', lw=2.0)
    plot_one_curve(ax, x, stack_metric(results, 'feature_knn', metric_name), 'tab:cyan', lw=2.0)
    plot_one_curve(ax, x, stack_metric(results, 'feature_l2', metric_name), 'tab:green', lw=2.0)
    plot_one_curve(ax, x, stack_metric(results, 'feature_l1', metric_name), 'tab:gray', lw=2.0)
    plot_one_curve(ax, x, stack_metric(results, 'identity', metric_name), 'tab:orange', lw=2.0)
    plot_one_curve(ax, x, stack_metric(results, 'datainf', metric_name), 'tab:purple', lw=2.0)
    plot_one_curve(ax, x, stack_metric(results, 'self_datainf', metric_name), 'tab:pink', lw=2.0)
    plot_one_curve(ax, x, stack_metric(results, 'lissa', metric_name), 'tab:blue', lw=2.0)
    plot_one_curve(ax, x, stack_metric(results, 'self_lissa', metric_name), 'tab:olive', lw=2.0)

    ax.set_xlabel("Epoch", fontsize=16)
    ax.set_ylabel(metric_name.upper(), fontsize=16)
    ax.set_title(title, fontsize=16, style='italic')


def make_legend():
    od_leg = Line2D([0], [0], label='OGA', color='tab:red', lw=3.5)
    iden_leg = Line2D([0], [0], label='Gradient Tracing', color='tab:orange', lw=3.5)
    datainf_leg = Line2D([0], [0], label='DataInf', color='tab:purple', lw=3.5)
    self_datainf_leg = Line2D([0], [0], label='Self-DataInf', color='tab:pink', lw=3.5)
    lissa_leg = Line2D([0], [0], label='LiSSA', color='tab:blue', lw=3.5)
    self_lissa_leg = Line2D([0], [0], label='Self-LiSSA', color='tab:olive', lw=3.5)

    feature_energy_leg = Line2D([0], [0], label='Feature-Energy', color='tab:brown', lw=3.5)
    feature_knn_leg = Line2D([0], [0], label='Feature-KNN', color='tab:cyan', lw=3.5)
    feature_l2_leg = Line2D([0], [0], label='Feature-L2', color='tab:green', lw=3.5)
    feature_l1_leg = Line2D([0], [0], label='Feature-L1', color='tab:gray', lw=3.5)

    return [
        iden_leg, lissa_leg, datainf_leg, self_lissa_leg, self_datainf_leg,
        od_leg, feature_energy_leg, feature_knn_leg, feature_l2_leg, feature_l1_leg
    ]


def draw_and_save(metric_name, save_path):
    fig, axs = plt.subplots(1, 4, figsize=(18, 4))

    plot_sub(axs[0], qnli, 'QNLI', metric_name=metric_name)
    plot_sub(axs[1], sst2, 'SST2', metric_name=metric_name)
    plot_sub(axs[2], qqp, 'QQP', metric_name=metric_name)
    plot_sub(axs[3], mrpc, 'MRPC', metric_name=metric_name)

    fig.subplots_adjust(bottom=0.1)

    for a in axs.flatten():
        a.tick_params(axis='both', which='major', labelsize=12)
        a.tick_params(axis='both', which='minor', labelsize=12)

    plt.figlegend(
        handles=make_legend(),
        loc='lower center',
        ncol=5,
        fontsize=13,
        prop={'size': 13},
        bbox_to_anchor=(0.5, -0.24),
        shadow=True
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


draw_and_save(
    metric_name="accuracy",
    save_path='saved_ofa_roberta/combined_roberta_accuracy.png'
)

draw_and_save(
    metric_name="f1",
    save_path='saved_ofa_roberta/combined_roberta_f1.png'
)