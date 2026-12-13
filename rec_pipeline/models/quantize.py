"""
Two layers of quantization matching the paper's Stage 2:

1. `fake_quantize_weights`: implements Formulas 8-9 directly (dynamic-range
   step size s = (max-min)/(2^(b-1)-1), round-clip weight mapping) so the
   *numerical effect* of INT8 quantization on accuracy can be measured
   in an otherwise full-precision model (quantization-aware simulation).

2. `quantize_dynamic_linear`: uses torch's real INT8 dynamic quantization
   (torch.ao.quantization.quantize_dynamic) on nn.Linear layers to get an
   *actual* on-disk size reduction and CPU inference speedup for the
   benchmark stage, since we don't have TensorRT/GPU INT8 kernels
   available in this sandbox.
"""
import copy
import torch
import torch.nn as nn


def fake_quantize_weights(model: nn.Module, bit_width: int = 8) -> nn.Module:
    """Simulates INT8 quantization noise on all nn.Linear/Embedding weights (Formulas 8-9)."""
    model = copy.deepcopy(model)
    qmax = 2 ** (bit_width - 1) - 1
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                w = m.weight.data
                w_min, w_max = w.min(), w.max()
                if (w_max - w_min).item() == 0:
                    continue
                s = (w_max - w_min) / qmax
                q = torch.clamp(torch.round(w / s), -qmax, qmax) * s
                m.weight.data.copy_(q)
    return model


def quantize_dynamic_linear(model: nn.Module) -> nn.Module:
    """Real INT8 dynamic quantization of Linear layers for CPU deployment benchmarking."""
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    quantized = torch.ao.quantization.quantize_dynamic(
        model_cpu, {nn.Linear}, dtype=torch.qint8
    )
    return quantized
