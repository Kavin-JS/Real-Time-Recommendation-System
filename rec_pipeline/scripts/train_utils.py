import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def _attn_kd_loss(student_attn_layers, teacher_attn_layers):
    """
    Attention-map distillation (paper Formula 3: KL(S_teacher || S_student)).
    Both lists are per-layer (B, H, L, L) attention maps, already
    row-normalized by softmax. Heads are averaged down to one map per
    layer (S_t in the paper is a single map), and -- since the student may
    have fewer layers than the teacher -- only the *last* layer of each is
    compared, which is the layer whose output feeds the pooled user vector
    and therefore matters most for the downstream ranking loss.
    """
    s_attn = student_attn_layers[-1].mean(dim=1)  # (B, L, L)
    t_attn = teacher_attn_layers[-1].mean(dim=1)
    s_log = torch.log(s_attn.clamp(min=1e-9))
    return F.kl_div(s_log, t_attn, reduction="batchmean")


def train_model(
    model, train_loader, epochs=3, lr=1e-3, device="cpu",
    teacher=None, kd_weight=0.5, kd_temp=2.0, kd_attn_weight=0.0,
    verbose=True, max_steps=None, optimizer=None,
):
    """
    Standard training on candidate-set cross entropy. If `teacher` is
    provided, add:
      - an output-distribution KD loss (paper Formula 3 applied to the
        final scores): KL divergence between teacher and student
        score distributions, temperature-scaled;
      - optionally (kd_attn_weight > 0) an *attention-map* KD loss
        (paper Formula 3 applied directly to attention maps S_t), which
        is the more literal reading of the paper and typically preserves
        accuracy better than output-only KD since it teaches the student
        *where to look*, not just *what to answer*.
    """
    model.to(device)
    # `optimizer` (optional) lets callers continue training across several
    # short calls without resetting Adam's moment estimates (used by the
    # accuracy-guided recovery loop). Default behaviour is unchanged.
    opt = optimizer if optimizer is not None else torch.optim.Adam(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    if teacher is not None:
        teacher.to(device)
        teacher.eval()

    step = 0
    for epoch in range(epochs):
        model.train()
        total_loss, n_batches = 0.0, 0
        for hist, cand, label in train_loader:
            if max_steps is not None and step >= max_steps:
                break
            hist, cand, label = hist.to(device), cand.to(device), label.to(device)
            opt.zero_grad()

            if teacher is not None and kd_attn_weight > 0:
                scores, student_attn = model(hist, cand, return_attn=True)
            else:
                scores = model(hist, cand)
            loss = ce(scores, label)

            if teacher is not None:
                with torch.no_grad():
                    if kd_attn_weight > 0:
                        teacher_scores, teacher_attn = teacher(hist, cand, return_attn=True)
                    else:
                        teacher_scores = teacher(hist, cand)
                student_logp = torch.log_softmax(scores / kd_temp, dim=-1)
                teacher_p = torch.softmax(teacher_scores / kd_temp, dim=-1)
                kd_loss = F.kl_div(student_logp, teacher_p, reduction="batchmean") * (kd_temp ** 2)
                loss = (1 - kd_weight) * loss + kd_weight * kd_loss

                if kd_attn_weight > 0:
                    attn_loss = _attn_kd_loss(student_attn, teacher_attn)
                    loss = loss + kd_attn_weight * attn_loss

            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batches += 1
            step += 1
        if verbose:
            print(f"  epoch {epoch+1}/{epochs}  loss={total_loss/max(n_batches,1):.4f}  step={step}")
        if max_steps is not None and step >= max_steps:
            break
    return model


@torch.no_grad()
def evaluate_ranking(model, loader, device="cpu", k=50):
    """Hit Rate@k, NDCG@k, MRR over the candidate set (k = candidate set size)."""
    model.to(device)
    model.eval()
    hits, ndcgs, mrrs, n = 0.0, 0.0, 0.0, 0
    for hist, cand, label in loader:
        hist, cand, label = hist.to(device), cand.to(device), label.to(device)
        scores = model(hist, cand)
        ranks = torch.argsort(scores, dim=-1, descending=True)
        pos_rank = (ranks == label.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]  # 0-indexed rank of the true item
        in_topk = pos_rank < k
        hits += in_topk.float().sum().item()
        ndcgs += torch.where(in_topk, 1.0 / torch.log2(pos_rank.float() + 2), torch.zeros_like(pos_rank.float())).sum().item()
        mrrs += (1.0 / (pos_rank.float() + 1)).sum().item()
        n += hist.size(0)
    return {"HitRate@%d" % k: hits / n, "NDCG@%d" % k: ndcgs / n, "MRR": mrrs / n}
