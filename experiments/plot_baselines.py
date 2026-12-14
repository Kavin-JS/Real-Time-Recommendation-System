import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(HERE, "results", "baselines")


def main():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "benchmark_results.csv"))
    methods = df["Method"].tolist()
    x = range(len(methods))

    # --- Fig 5: latency & throughput across batch sizes ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    batch_sizes = [1, 32, 128]
    width = 0.25
    for i, bs in enumerate(batch_sizes):
        axes[0].bar([j + (i - 1) * width for j in x], df[f"Latency_ms_bs{bs}"], width=width, label=f"batch={bs}")
        axes[1].bar([j + (i - 1) * width for j in x], df[f"Throughput_reqs_bs{bs}"], width=width, label=f"batch={bs}")
    for ax, title, ylabel in [
        (axes[0], "Per-request latency vs. batch size", "Latency (ms/request)"),
        (axes[1], "Throughput vs. batch size", "Throughput (req/s)"),
    ]:
        ax.set_xticks(list(x))
        ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
    plt.suptitle("Inference Performance vs. Batch Size (measured, CPU, single core)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig5_inference_performance.png"), dpi=150)
    plt.close()

    # --- Fig 6: accuracy with error bars across seeds ---
    fig, ax = plt.subplots(figsize=(10, 5.5))
    metrics = ["HitRate@10", "NDCG@10", "MRR"]
    width = 0.25
    for i, metric in enumerate(metrics):
        means = df[f"{metric}_mean"]
        stds = df[f"{metric}_std"]
        ax.bar([j + (i - 1) * width for j in x], means, width=width, yerr=stds, capsize=3, label=metric)
    ax.set_xticks(list(x))
    ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Score")
    ax.legend()
    plt.title("Accuracy Comparison Across Methods (mean ± std over 3 seeds)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig6_accuracy_comparison.png"), dpi=150)
    plt.close()

    # --- Fig 7: resource consumption (params, size, peak memory) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].bar([i - 0.2 for i in x], df["Parameters_K"], width=0.4, label="Parameters (K)", color="#55A868")
    ax2 = axes[0].twinx()
    ax2.bar([i + 0.2 for i in x], df["Model_Size_MB"], width=0.4, label="Model Size (MB)", color="#C44E52")
    axes[0].set_xticks(list(x)); axes[0].set_xticklabels(methods, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Parameters (thousands)")
    ax2.set_ylabel("Model Size (MB)")
    axes[0].set_title("Parameter count & on-disk model size")
    lines1, labels1 = axes[0].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[0].legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    axes[1].bar(list(x), df["Peak_Memory_MB_subprocess"], color="#8172B2")
    axes[1].set_xticks(list(x)); axes[1].set_xticklabels(methods, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("Peak RSS (MB, isolated subprocess)")
    axes[1].set_title("Peak inference memory (measured)")
    baseline_mem = df["Peak_Memory_MB_subprocess"].min()
    axes[1].set_ylim(baseline_mem * 0.98, df["Peak_Memory_MB_subprocess"].max() * 1.01)

    plt.suptitle("Resource Consumption Comparison (measured)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig7_resource_consumption.png"), dpi=150)
    plt.close()

    print("Saved 3 figures to", RESULTS_DIR)

    # --- Fig 8: structured-pruning ratio sweep (Pareto curve) ---
    sweep_path = os.path.join(RESULTS_DIR, "structured_pruning_sweep.csv")
    if os.path.exists(sweep_path):
        sweep = pd.read_csv(sweep_path).sort_values("Keep_Ratio")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

        axes[0].errorbar(sweep["Dense_FLOPs_K"], sweep["HitRate@10_mean"], yerr=sweep["HitRate@10_std"],
                          marker="o", capsize=3, color="#4C72B0")
        for _, r in sweep.iterrows():
            axes[0].annotate(f"keep={r['Keep_Ratio']:.2f}", (r["Dense_FLOPs_K"], r["HitRate@10_mean"]),
                              textcoords="offset points", xytext=(6, 6), fontsize=8)
        axes[0].set_xlabel("Dense FLOPs (thousands, per request)")
        axes[0].set_ylabel("HitRate@10")
        axes[0].set_title("Accuracy vs. compute (structured-pruning sweep)")

        axes[1].errorbar(sweep["Throughput_reqs_bs128"], sweep["HitRate@10_mean"], yerr=sweep["HitRate@10_std"],
                          marker="o", capsize=3, color="#DD8452")
        for _, r in sweep.iterrows():
            axes[1].annotate(f"keep={r['Keep_Ratio']:.2f}", (r["Throughput_reqs_bs128"], r["HitRate@10_mean"]),
                              textcoords="offset points", xytext=(6, 6), fontsize=8)
        axes[1].set_xlabel("Measured throughput @ batch=128 (req/s)")
        axes[1].set_ylabel("HitRate@10")
        axes[1].set_title("Accuracy vs. measured throughput")

        plt.suptitle("Structured Pruning: Accuracy/Compute/Latency Pareto Curve (mean ± std over 3 seeds)")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "fig8_structured_pruning_sweep.png"), dpi=150)
        plt.close()
        print("Saved fig8 (structured pruning sweep) to", RESULTS_DIR)


if __name__ == "__main__":
    main()
