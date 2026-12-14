import sys, os, time, json, copy
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.environ["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader

from recaccel.data.taobao_synthetic import generate_synthetic_taobao, build_sequences
from recaccel.data.dataset import NextItemDataset, build_leave_one_out_examples
from recaccel.models.recommender import SelfAttentionRecommender
from recaccel.models.prune import iterative_prune, sparsity_report, apply_masks, structured_prune_model
from recaccel.models.quantize import fake_quantize_weights, quantize_dynamic_linear
from recaccel.models.flops import count_dense_flops, count_effective_flops
from recaccel.training import train_model, evaluate_ranking
from recaccel.benchmark import (
    count_params, count_nonzero_params, model_size_mb,
    measure_latency_throughput_multi, measure_peak_memory_mb,
)

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "baselines")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------- Config ----------------
# Single-core, ~4GB CPU sandbox -- see README for how to scale this up.
N_USERS = 900
N_ITEMS = 400
SEQ_LEN = 30
N_CANDIDATES = 30
BASELINE_HIDDEN, BASELINE_LAYERS, BASELINE_HEADS = 48, 2, 4
STUDENT_HIDDEN, STUDENT_LAYERS, STUDENT_HEADS = 16, 1, 2
STEPS_BASELINE = 200
STEPS_UNSTRUCT_FINETUNE = 60     # per unstructured-pruning round
UNSTRUCT_PRUNE_ROUNDS = 3
STEPS_STRUCT_FINETUNE = 100       # single fine-tune pass after structural surgery
STEPS_SWEEP_FINETUNE = 50         # lighter fine-tune for each sweep point
STEPS_COMBINED_FINETUNE = 60
STEPS_DISTILL = 200
PRUNE_TARGET_SPARSITY = 0.40
STRUCT_HEAD_KEEP = 0.5
STRUCT_FFN_KEEP = 0.5
STRUCT_SWEEP_RATIOS = [0.25, 0.4, 0.5, 0.65, 0.8]
COMBINED_HEAD_KEEP = 0.7   # lighter ratio -- the student is already tiny
COMBINED_FFN_KEEP = 0.7
BATCH_SIZE = 64
K_EVAL = 10
BENCH_BATCH_SIZES = (1, 32, 128)
SEEDS = [0, 1, 2]
DEVICE = "cpu"
torch.set_num_threads(1)


def log(msg):
    print(f"[run_all] {msg}", flush=True)


def make_data():
    """Leave-last-interaction-out split, decided at the user-sequence
    level (see data/dataset.py for why this replaces the earlier
    example-level random split)."""
    df = generate_synthetic_taobao(n_users=N_USERS, n_items=N_ITEMS, avg_events_per_user=40, seed=42)
    sequences = build_sequences(df, max_seq_len=60, min_seq_len=5)
    train_examples, test_examples = build_leave_one_out_examples(sequences, seq_len=SEQ_LEN, min_seq_len=4)
    train_ds = NextItemDataset(train_examples, n_items=N_ITEMS, n_candidates=N_CANDIDATES, seed=1)
    test_ds = NextItemDataset(test_examples, n_items=N_ITEMS, n_candidates=N_CANDIDATES, seed=2)
    return train_ds, test_ds, len(df), len(sequences)


def run_one_seed(seed, train_ds, test_ds):
    """Trains every variant once for a given seed; returns accuracy rows + the trained models (for reference-seed benchmarking) + sweep/combined results."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(seed))
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    rows = {}

    # --- Baseline ---
    baseline = SelfAttentionRecommender(N_ITEMS, BASELINE_HIDDEN, BASELINE_LAYERS, BASELINE_HEADS, SEQ_LEN)
    train_model(baseline, train_loader, epochs=1000, max_steps=STEPS_BASELINE, device=DEVICE, verbose=False)
    rows["Baseline"] = evaluate_ranking(baseline, test_loader, device=DEVICE, k=K_EVAL)

    # --- Quantized (derived from baseline, no extra training) ---
    quantized_for_acc = fake_quantize_weights(baseline, bit_width=8)
    rows["Quantized"] = evaluate_ranking(quantized_for_acc, test_loader, device=DEVICE, k=K_EVAL)

    # --- Unstructured pruned (magnitude, iterative, dynamic threshold) ---
    unstruct = copy.deepcopy(baseline)

    def finetune_unstruct(m):
        train_model(m, train_loader, epochs=1000, max_steps=STEPS_UNSTRUCT_FINETUNE, lr=5e-4, device=DEVICE, verbose=False)

    unstruct, masks = iterative_prune(unstruct, finetune_unstruct, target_sparsity=PRUNE_TARGET_SPARSITY, rounds=UNSTRUCT_PRUNE_ROUNDS)
    achieved_sparsity = sparsity_report(unstruct, masks)
    rows["Pruned (unstructured)"] = evaluate_ranking(unstruct, test_loader, device=DEVICE, k=K_EVAL)

    upq = fake_quantize_weights(unstruct, bit_width=8)
    apply_masks(upq, masks)
    rows["Pruned (unstructured) + Quantized"] = evaluate_ranking(upq, test_loader, device=DEVICE, k=K_EVAL)

    # --- Structured pruned (real head/neuron removal, physically smaller matrices) ---
    struct = structured_prune_model(copy.deepcopy(baseline), head_keep_ratio=STRUCT_HEAD_KEEP, ffn_keep_ratio=STRUCT_FFN_KEEP)
    train_model(struct, train_loader, epochs=1000, max_steps=STEPS_STRUCT_FINETUNE, lr=5e-4, device=DEVICE, verbose=False)
    rows["Pruned (structured)"] = evaluate_ranking(struct, test_loader, device=DEVICE, k=K_EVAL)

    # --- Structured-pruning ratio sweep (accuracy only here; latency/FLOPs measured once from seed[0]'s sweep models) ---
    sweep_models = {}
    for ratio in STRUCT_SWEEP_RATIOS:
        sm = structured_prune_model(copy.deepcopy(baseline), head_keep_ratio=ratio, ffn_keep_ratio=ratio)
        train_model(sm, train_loader, epochs=1000, max_steps=STEPS_SWEEP_FINETUNE, lr=5e-4, device=DEVICE, verbose=False)
        sweep_models[ratio] = dict(model=sm, metrics=evaluate_ranking(sm, test_loader, device=DEVICE, k=K_EVAL))

    # --- Distilled: output-only KD (paper Formula 3 applied to final scores) ---
    student_out = SelfAttentionRecommender(N_ITEMS, STUDENT_HIDDEN, STUDENT_LAYERS, STUDENT_HEADS, SEQ_LEN)
    train_model(student_out, train_loader, epochs=1000, max_steps=STEPS_DISTILL, device=DEVICE,
                teacher=baseline, kd_weight=0.5, kd_temp=2.0, kd_attn_weight=0.0, verbose=False)
    rows["Distilled (output KD)"] = evaluate_ranking(student_out, test_loader, device=DEVICE, k=K_EVAL)

    # --- Distilled: output + attention-map KD ---
    student_attn = SelfAttentionRecommender(N_ITEMS, STUDENT_HIDDEN, STUDENT_LAYERS, STUDENT_HEADS, SEQ_LEN)
    train_model(student_attn, train_loader, epochs=1000, max_steps=STEPS_DISTILL, device=DEVICE,
                teacher=baseline, kd_weight=0.5, kd_temp=2.0, kd_attn_weight=0.5, verbose=False)
    rows["Distilled (output + attention KD)"] = evaluate_ranking(student_attn, test_loader, device=DEVICE, k=K_EVAL)

    # --- Combined: distillation + structured pruning + quantization, stacked ---
    combined = structured_prune_model(copy.deepcopy(student_out), head_keep_ratio=COMBINED_HEAD_KEEP, ffn_keep_ratio=COMBINED_FFN_KEEP)
    train_model(combined, train_loader, epochs=1000, max_steps=STEPS_COMBINED_FINETUNE, lr=5e-4, device=DEVICE, verbose=False)
    combined_for_acc = fake_quantize_weights(combined, bit_width=8)
    rows["Combined (distill+struct-prune+quant)"] = evaluate_ranking(combined_for_acc, test_loader, device=DEVICE, k=K_EVAL)

    models = dict(
        baseline=baseline, quantized_for_acc=quantized_for_acc, unstruct=unstruct, upq=upq, masks=masks,
        struct=struct, student_out=student_out, student_attn=student_attn,
        combined=combined, combined_for_acc=combined_for_acc,
        sweep_models=sweep_models, achieved_sparsity=achieved_sparsity,
    )
    return rows, models


def aggregate_seed_results(all_rows):
    """all_rows: list (per seed) of {method: {metric: value}}. Returns {method: {metric: (mean, std, [per-seed values])}}."""
    methods = list(all_rows[0].keys())
    metrics = list(all_rows[0][methods[0]].keys())
    agg = {}
    for method in methods:
        agg[method] = {}
        for metric in metrics:
            vals = np.array([seed_rows[method][metric] for seed_rows in all_rows])
            agg[method][metric] = (vals.mean(), vals.std(), vals.tolist())
    return agg


def paired_significance(agg, metric=f"HitRate@{K_EVAL}", reference="Baseline"):
    """Paired t-test (paired by seed) of each variant vs. `reference` on `metric`."""
    ref_vals = np.array(agg[reference][metric][2])
    rows = []
    for method, metrics in agg.items():
        if method == reference:
            continue
        vals = np.array(metrics[metric][2])
        if len(vals) < 2:
            continue
        t_stat, p_val = stats.ttest_rel(vals, ref_vals)
        rows.append(dict(
            Method=method, Metric=metric,
            Mean_Diff_vs_Baseline=vals.mean() - ref_vals.mean(),
            t_stat=t_stat, p_value=p_val,
            Significant_at_0_05=bool(p_val < 0.05),
        ))
    return pd.DataFrame(rows)


def main():
    t_start = time.time()

    log("Generating synthetic Taobao-schema behavior logs (leave-one-out split)...")
    train_ds, test_ds, n_events, n_seqs = make_data()
    log(f"{n_events} events, {n_seqs} user sequences, {N_ITEMS} items, "
        f"{len(train_ds)} train examples / {len(test_ds)} held-out test users (1 example each)")

    log(f"Training all variants across {len(SEEDS)} seeds: {SEEDS} ...")
    all_seed_rows = []
    models_by_seed = {}
    for seed in SEEDS:
        t0 = time.time()
        rows, models = run_one_seed(seed, train_ds, test_ds)
        all_seed_rows.append(rows)
        models_by_seed[seed] = models
        log(f"  seed={seed} done in {time.time()-t0:.1f}s  "
            f"Baseline HitRate@{K_EVAL}={rows['Baseline']['HitRate@%d' % K_EVAL]:.3f}  "
            f"achieved_unstruct_sparsity={models['achieved_sparsity']:.3f}")

    agg = aggregate_seed_results(all_seed_rows)

    # ---------------- Paired significance vs. Baseline ----------------
    log("Running paired significance tests (t-test across seeds) vs. Baseline...")
    sig_df = paired_significance(agg, metric=f"HitRate@{K_EVAL}")
    sig_path = os.path.join(RESULTS_DIR, "significance_tests.csv")
    sig_df.to_csv(sig_path, index=False)
    print(sig_df.to_string(index=False))

    # ---------------- Benchmark (architecture-driven; measure once, using seed[0]'s trained weights) ----------------
    log("Benchmarking latency/throughput/FLOPs/memory at multiple batch sizes (using seed[0] models)...")
    ref = models_by_seed[SEEDS[0]]
    quantized_for_latency = quantize_dynamic_linear(ref["baseline"])
    upq_for_latency = quantize_dynamic_linear(ref["unstruct"])
    combined_for_latency = quantize_dynamic_linear(ref["combined"])

    variants = [
        ("Baseline", ref["baseline"], count_params(ref["baseline"]), 4, None),
        ("Quantized", quantized_for_latency, count_params(ref["baseline"]), 1, None),
        ("Pruned (unstructured)", ref["unstruct"], count_nonzero_params(ref["unstruct"], ref["masks"]), 4, ref["masks"]),
        ("Pruned (unstructured) + Quantized", upq_for_latency, count_nonzero_params(ref["unstruct"], ref["masks"]), 1, ref["masks"]),
        ("Pruned (structured)", ref["struct"], count_params(ref["struct"]), 4, None),
        ("Distilled (output KD)", ref["student_out"], count_params(ref["student_out"]), 4, None),
        ("Distilled (output + attention KD)", ref["student_attn"], count_params(ref["student_attn"]), 4, None),
        ("Combined (distill+struct-prune+quant)", combined_for_latency, count_params(ref["combined"]), 1, None),
    ]

    rows = []
    for name, model, n_params, bytes_per_param, masks in variants:
        bench = measure_latency_throughput_multi(model, seq_len=SEQ_LEN, n_candidates=N_CANDIDATES, batch_sizes=BENCH_BATCH_SIZES, device=DEVICE)
        try:
            peak_mem = measure_peak_memory_mb(model, n_items=N_ITEMS, seq_len=SEQ_LEN, n_candidates=N_CANDIDATES)
        except Exception as e:
            log(f"  (memory measurement failed for {name}: {e})")
            peak_mem = float("nan")

        # FLOPs: use the un-quantized reference model with matching architecture for shape-based counting
        flops_model = {
            "Quantized": ref["baseline"], "Pruned (unstructured) + Quantized": ref["unstruct"],
            "Combined (distill+struct-prune+quant)": ref["combined"],
        }.get(name, model)
        dense_flops = count_dense_flops(flops_model, SEQ_LEN, N_CANDIDATES)
        eff_flops = count_effective_flops(flops_model, SEQ_LEN, N_CANDIDATES, masks) if masks else dense_flops

        acc = agg[name]
        row = dict(
            Method=name,
            Parameters_K=n_params / 1e3,
            Model_Size_MB=model_size_mb(n_params, bytes_per_param),
            Peak_Memory_MB_subprocess=peak_mem,
            Dense_FLOPs_K=dense_flops / 1e3,
            Effective_Sparse_FLOPs_K=eff_flops / 1e3,
        )
        for bs in BENCH_BATCH_SIZES:
            lat, thr = bench[bs]
            row[f"Latency_ms_bs{bs}"] = lat
            row[f"Throughput_reqs_bs{bs}"] = thr
        for metric, (mean, std, _) in acc.items():
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        rows.append(row)
        log(f"  {name}: params={n_params/1e3:.1f}K  dense_kFLOPs={dense_flops/1e3:.0f}  bs1_latency={bench[1][0]:.3f}ms  "
            f"bs128_thr={bench[128][1]:.0f}req/s  peak_mem={peak_mem:.1f}MB  "
            f"HitRate@{K_EVAL}={acc['HitRate@%d'%K_EVAL][0]:.3f}±{acc['HitRate@%d'%K_EVAL][1]:.3f}")

    results_df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "benchmark_results.csv")
    results_df.to_csv(csv_path, index=False)
    log(f"Saved results table to {csv_path}")
    print(results_df.to_string(index=False))

    # ---------------- Structured-pruning ratio sweep (Pareto curve) ----------------
    log("Building structured-pruning ratio sweep table...")
    sweep_rows = []
    for ratio in STRUCT_SWEEP_RATIOS:
        hit_vals = [models_by_seed[s]["sweep_models"][ratio]["metrics"][f"HitRate@{K_EVAL}"] for s in SEEDS]
        ndcg_vals = [models_by_seed[s]["sweep_models"][ratio]["metrics"][f"NDCG@{K_EVAL}"] for s in SEEDS]
        ref_sweep_model = models_by_seed[SEEDS[0]]["sweep_models"][ratio]["model"]
        bench = measure_latency_throughput_multi(ref_sweep_model, seq_len=SEQ_LEN, n_candidates=N_CANDIDATES, batch_sizes=BENCH_BATCH_SIZES, device=DEVICE)
        dense_flops = count_dense_flops(ref_sweep_model, SEQ_LEN, N_CANDIDATES)
        sweep_rows.append(dict(
            Keep_Ratio=ratio,
            Parameters_K=count_params(ref_sweep_model) / 1e3,
            Dense_FLOPs_K=dense_flops / 1e3,
            Latency_ms_bs1=bench[1][0],
            Throughput_reqs_bs128=bench[128][1],
            **{f"HitRate@{K_EVAL}_mean": np.mean(hit_vals), f"HitRate@{K_EVAL}_std": np.std(hit_vals)},
            **{f"NDCG@{K_EVAL}_mean": np.mean(ndcg_vals), f"NDCG@{K_EVAL}_std": np.std(ndcg_vals)},
        ))
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_path = os.path.join(RESULTS_DIR, "structured_pruning_sweep.csv")
    sweep_df.to_csv(sweep_path, index=False)
    log(f"Saved sweep table to {sweep_path}")
    print(sweep_df.to_string(index=False))

    meta = dict(
        n_users=N_USERS, n_items=N_ITEMS, seq_len=SEQ_LEN, n_candidates=N_CANDIDATES, k_eval=K_EVAL,
        seeds=SEEDS, bench_batch_sizes=list(BENCH_BATCH_SIZES),
        baseline_arch=dict(hidden=BASELINE_HIDDEN, layers=BASELINE_LAYERS, heads=BASELINE_HEADS),
        student_arch=dict(hidden=STUDENT_HIDDEN, layers=STUDENT_LAYERS, heads=STUDENT_HEADS),
        structured_prune=dict(head_keep_ratio=STRUCT_HEAD_KEEP, ffn_keep_ratio=STRUCT_FFN_KEEP),
        structured_sweep_ratios=STRUCT_SWEEP_RATIOS,
        combined_keep_ratio=dict(head=COMBINED_HEAD_KEEP, ffn=COMBINED_FFN_KEEP),
        unstructured_prune=dict(target_sparsity=PRUNE_TARGET_SPARSITY, rounds=UNSTRUCT_PRUNE_ROUNDS,
                                 achieved_sparsity_by_seed={s: models_by_seed[s]["achieved_sparsity"] for s in SEEDS}),
        total_runtime_sec=time.time() - t_start,
        device=DEVICE,
    )
    with open(os.path.join(RESULTS_DIR, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log(f"Done in {meta['total_runtime_sec']:.1f}s")

    return results_df, sweep_df, sig_df, meta


if __name__ == "__main__":
    main()
