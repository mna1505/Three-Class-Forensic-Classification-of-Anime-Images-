import ast
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

MODELS_ORDER = ["swin_tiny", "convnext_tiny", "maxvit_tiny", "cvt_21"]
MODEL_LABELS = {
    "swin_tiny": "Swin-Tiny",
    "convnext_tiny": "ConvNeXt-Tiny",
    "maxvit_tiny": "MaxViT-Tiny",
    "cvt_21": "CvT-21",
}

def get_paths():
    current_file = Path(__file__).resolve()
    root_dir = current_file.parent.parent if current_file.parent.name == "src" else current_file.parent
    results_dir = root_dir / "results"
    figures_dir = results_dir / "figures_joiv"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return results_dir, figures_dir

def plot_fig4_confusion_matrices(results_dir, out_path):
    df_pre = pd.read_csv(results_dir / "evaluation_summary_model_baru.csv").set_index("model")
    df_scr = pd.read_csv(results_dir / "evaluation_summary_model_scratch.csv").set_index("model")

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.15))
    classes = ["Real", "Inp.", "T2I"]

    for col_idx, m_key in enumerate(MODELS_ORDER):
        # Baris 0: Pretrained
        cm_pre = np.array(ast.literal_eval(df_pre.loc[m_key, "confusion_matrix_3class"]))
        ax0 = axes[0, col_idx]
        ax0.imshow(cm_pre, cmap="Blues", vmin=0, vmax=500)
        ax0.set_title(MODEL_LABELS[m_key])
        ax0.set_xticks(range(3))
        ax0.set_yticks(range(3))
        ax0.set_xticklabels([])
        if col_idx == 0:
            ax0.set_yticklabels(classes)
            ax0.set_ylabel("Pretrained\nTrue label")
        else:
            ax0.set_yticklabels([])

        for i in range(3):
            for j in range(3):
                val = cm_pre[i, j]
                ax0.text(j, i, str(val), ha="center", va="center",
                         color="white" if val > 250 else "black", fontsize=8)

        # Baris 1: From scratch
        cm_scr = np.array(ast.literal_eval(df_scr.loc[m_key, "confusion_matrix_3class"]))
        ax1 = axes[1, col_idx]
        ax1.imshow(cm_scr, cmap="Blues", vmin=0, vmax=500)
        ax1.set_xticks(range(3))
        ax1.set_yticks(range(3))
        ax1.set_xticklabels(classes)
        ax1.set_xlabel("Predicted label")
        if col_idx == 0:
            ax1.set_yticklabels(classes)
            ax1.set_ylabel("From scratch\nTrue label")
        else:
            ax1.set_yticklabels([])

        for i in range(3):
            for j in range(3):
                val = cm_scr[i, j]
                ax1.text(j, i, str(val), ha="center", va="center",
                         color="white" if val > 250 else "black", fontsize=8)

    plt.subplots_adjust(wspace=0.14, hspace=0.14)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[✓] Tersimpan: {out_path}")

def plot_fig5_training_dynamics(results_dir, out_path):
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 2.75))

    for col_idx, m_key in enumerate(MODELS_ORDER):
        # Baris 0: Pretrained (20 epochs)
        df_pre = pd.read_csv(results_dir / f"standalone_history_{m_key}.csv")
        best_pre = int(df_pre.sort_values(by=["val_acc", "val_loss"], ascending=[False, True]).iloc[0]["epoch"])

        ax0 = axes[0, col_idx]
        ax0.plot(df_pre["epoch"], df_pre["train_acc"], label="Train", color="#1f77b4", lw=1.4)
        ax0.plot(df_pre["epoch"], df_pre["val_acc"], label="Validation", color="#ff7f0e", ls="--", lw=1.4)
        ax0.axvline(best_pre, color="black", ls=":", lw=1.1)
        ax0.set_title(MODEL_LABELS[m_key])
        ax0.set_xlim(1, 20)
        ax0.set_ylim(0.40, 1.02)
        ax0.set_xticklabels([])
        ax0.grid(True, alpha=0.3)
        if col_idx == 0:
            ax0.set_ylabel("Pretrained\naccuracy")
            ax0.legend(frameon=False, loc="lower right", fontsize=7.5)
        else:
            ax0.set_yticklabels([])

        # Baris 1: From scratch (30 epochs)
        df_scr = pd.read_csv(results_dir / f"standalone_history_{m_key}_scratch.csv")
        best_scr = int(df_scr.sort_values(by=["val_acc", "val_loss"], ascending=[False, True]).iloc[0]["epoch"])

        ax1 = axes[1, col_idx]
        ax1.plot(df_scr["epoch"], df_scr["train_acc"], color="#1f77b4", lw=1.4)
        ax1.plot(df_scr["epoch"], df_scr["val_acc"], color="#ff7f0e", ls="--", lw=1.4)
        ax1.axvline(best_scr, color="black", ls=":", lw=1.1)
        ax1.set_xlim(1, 30)
        ax1.set_ylim(0.30, 0.90)
        ax1.set_xlabel("Epoch")
        ax1.grid(True, alpha=0.3)
        if col_idx == 0:
            ax1.set_ylabel("From scratch\naccuracy")
        else:
            ax1.set_yticklabels([])

    plt.subplots_adjust(wspace=0.10, hspace=0.16)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[✓] Tersimpan: {out_path}")

def plot_fig7_regime_and_tradeoff(results_dir, out_path):
    eval_pre = pd.read_csv(results_dir / "evaluation_summary_model_baru.csv").set_index("model")
    eval_scr = pd.read_csv(results_dir / "evaluation_summary_model_scratch.csv").set_index("model")
    eff_pre = pd.read_csv(results_dir / "efficiency_summary_model_baru.csv").set_index("model")

    labels = [MODEL_LABELS[m] for m in MODELS_ORDER]
    acc_pre = [eval_pre.loc[m, "acc_3class"] * 100 for m in MODELS_ORDER]
    acc_scr = [eval_scr.loc[m, "acc_3class"] * 100 for m in MODELS_ORDER]
    vram = [eff_pre.loc[m, "peak_gpu_vram_mb"] for m in MODELS_ORDER]
    thr = [eff_pre.loc[m, "throughput_images_per_sec"] for m in MODELS_ORDER]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.35))

    # Panel (a)
    x = np.arange(len(labels))
    width = 0.36
    r1 = ax1.bar(x - width/2, acc_pre, width, label="Pretrained", color="#5b84b1", edgecolor="black", lw=0.6)
    r2 = ax1.bar(x + width/2, acc_scr, width, label="From scratch", color="#f29e4c", edgecolor="black", lw=0.6)
    ax1.axhline(33.33, color="gray", ls=":", lw=1.0)
    ax1.set_ylabel("Three-class accuracy (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 118)
    ax1.set_title("(a)", loc="left", fontweight="normal")
    ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.5)

    for r in r1:
        ax1.text(r.get_x() + r.get_width()/2, r.get_height() + 1.5, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    for r in r2:
        ax1.text(r.get_x() + r.get_width()/2, r.get_height() + 1.5, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)

    # Panel (b)
    colors = ["#4e89ae", "#f28e2b", "#59a14f", "#e15759"]
    offsets = [(-58, -3), (12, -3), (-68, -3), (-38, -14)]
    for i, m in enumerate(MODELS_ORDER):
        ax2.scatter(vram[i], acc_pre[i], s=thr[i]*5.2, color=colors[i], edgecolor="black", lw=0.7, alpha=0.92, zorder=3)
        ax2.annotate(labels[i], xy=(vram[i], acc_pre[i]), xytext=offsets[i], textcoords="offset points", fontsize=8)

    ax2.set_xlabel("Peak GPU memory (MB)")
    ax2.set_ylabel("Pretrained accuracy (%)")
    ax2.set_xlim(400, 1060)
    ax2.set_ylim(96.2, 98.4)
    ax2.grid(True, alpha=0.3, zorder=0)
    ax2.set_title("(b)", loc="left", fontweight="normal")

    plt.subplots_adjust(wspace=0.25)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[✓] Tersimpan: {out_path}")

def main():
    results_dir, figures_dir = get_paths()
    plot_fig4_confusion_matrices(results_dir, figures_dir / "fig4_confusion_matrices.png")
    plot_fig5_training_dynamics(results_dir, figures_dir / "fig5_training_dynamics.png")
    plot_fig7_regime_and_tradeoff(results_dir, figures_dir / "fig7_regime_and_tradeoff.png")

if __name__ == "__main__":
    main()
