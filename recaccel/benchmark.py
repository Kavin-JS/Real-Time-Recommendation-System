import time
import io
import torch


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_nonzero_params(model, masks=None):
    if masks is None:
        return count_params(model)
    total = 0
    for name, p in model.named_parameters():
        base = name.rsplit(".weight", 1)[0]
        if base in masks:
            total += int(masks[base].sum().item())
        else:
            total += p.numel()
    return total


def model_size_mb(n_params: int, bytes_per_param: float) -> float:
    return n_params * bytes_per_param / (1024 ** 2)


@torch.no_grad()
def _timed_batch(model, hist, cand, n_reps):
    t0 = time.perf_counter()
    for _ in range(n_reps):
        model(hist, cand)
    return time.perf_counter() - t0


@torch.no_grad()
def measure_latency_throughput_multi(
    model, seq_len=50, n_candidates=50, batch_sizes=(1, 32, 128),
    n_warmup=5, n_iters=30, device="cpu",
):
    """
    Real wall-clock CPU latency (ms/request) and throughput (req/s) at
    several batch sizes. batch=1 approximates a single real-time serving
    request; larger batches approximate concurrent/batched load, which is
    exactly the regime where INT8 dynamic quantization's per-call
    overhead is amortized and tends to start winning (see README).
    Returns: {batch_size: (latency_ms_per_request, throughput_req_per_s)}
    """
    model = model.to(device).eval()
    n_items = model.item_emb.num_embeddings - 1

    def make_batch(bs):
        hist = torch.randint(1, n_items + 1, (bs, seq_len))
        cand = torch.randint(1, n_items + 1, (bs, n_candidates))
        return hist.to(device), cand.to(device)

    results = {}
    for bs in batch_sizes:
        hist, cand = make_batch(bs)
        for _ in range(n_warmup):
            model(hist, cand)
        elapsed = _timed_batch(model, hist, cand, n_iters)
        per_call_ms = (elapsed / n_iters) * 1000
        latency_per_req_ms = per_call_ms / bs
        throughput = (bs * n_iters) / elapsed
        results[bs] = (latency_per_req_ms, throughput)
    return results


def measure_latency_throughput(model, seq_len=50, n_candidates=50, device="cpu", **kw):
    """Back-compat single-batch-size (bs=1) view used by older call sites."""
    r = measure_latency_throughput_multi(model, seq_len, n_candidates, batch_sizes=(1,), device=device, **kw)
    return r[1]


def state_dict_size_mb(model) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue()) / (1024 ** 2)


# =====================================================================
# PEAK MEMORY (measured in an isolated subprocess)
# =====================================================================
# resource.getrusage(RUSAGE_SELF).ru_maxrss is monotonically increasing
# for the life of a process, so measuring several models one after another
# in the same process would just report the biggest one seen so far. We
# instead run each model's inference loop in its own fresh subprocess and
# read back that subprocess's peak RSS, giving a real, isolated per-model
# number (activations + parameters + framework overhead, as an actual OS
# would report it) rather than an analytic estimate.
import multiprocessing as mp
import resource


def _memory_worker(model, n_items, seq_len, n_candidates, n_iters, queue):
    import torch as _torch

    model.eval()
    with _torch.no_grad():
        for _ in range(n_iters):
            hist = _torch.randint(1, n_items + 1, (32, seq_len))
            cand = _torch.randint(1, n_items + 1, (32, n_candidates))
            model(hist, cand)
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KB on Linux
    queue.put(peak_kb / 1024.0)  # MB


def measure_peak_memory_mb(model, n_items, seq_len=50, n_candidates=50, n_iters=20):
    """
    Forks a fresh subprocess (sharing the parent's already-imported
    torch/CUDA-quantization state via copy-on-write, so quantized models
    with native packed-param objects work too -- no pickling needed),
    runs a batch-32 inference loop there, and returns that subprocess's
    peak resident set size in MB. Isolating in a subprocess avoids the
    "ru_maxrss is monotonic across the whole process" trap that would
    otherwise make every model after the biggest one look identical.
    Note: because the child inherits the parent's already-loaded
    torch/numpy/pandas baseline, absolute peak-RSS numbers are dominated
    by framework overhead, not model size, for models this small -- see
    README. Relative *differences* between variants are still meaningful.
    """
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    p = ctx.Process(target=_memory_worker, args=(model, n_items, seq_len, n_candidates, n_iters, queue))
    p.start()
    peak_mb = queue.get(timeout=60)
    p.join(timeout=10)
    return peak_mb
