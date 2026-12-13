import numpy as np
import torch
from torch.utils.data import Dataset


def build_leave_one_out_examples(sequences, seq_len: int = 50, min_seq_len: int = 3):
    """
    Splits each user's sequence into train / test examples using the
    standard sequential-recommendation "leave-last-interaction-out"
    protocol (SASRec/BERT4Rec-style), instead of pooling every sliding
    window from every user and randomly splitting *examples*.

    Why this matters: a naive sliding window over each user's full
    sequence, followed by a random example-level train/test split, puts
    (history-up-to-t, target-at-t) and (history-up-to-t+1, target-at-t+1)
    for the *same user* on opposite sides of the split. Those two
    examples share nearly all of their history and are highly correlated,
    so the model can partly "solve" a test example just from having
    trained on its near-duplicate neighbor -- inflating every accuracy
    number. Leave-one-out avoids this: each user contributes many
    training examples from strictly earlier positions in their history,
    and exactly one test example (their final interaction), so no
    (history, target) pair -- nor a near-duplicate of one -- ever appears
    on both sides.

    (Earlier positions of a test user's history legitimately appear as
    *context* inside that one held-out test example -- that's expected
    and correct, matching real deployment where you always know a user's
    past behavior when predicting their next action. What's avoided is
    the same *prediction target* -- or an adjacent one -- leaking across
    the split.)

    Returns: (train_examples, test_examples), each a list of
    (hist_padded: List[int], target: int) with item ids shifted +1 so 0
    is reserved for padding.
    """
    train_examples, test_examples = [], []
    for user_id, items in sequences:
        if len(items) < min_seq_len + 1:
            continue
        items = [i + 1 for i in items]  # reserve 0 for padding

        # Test: the single final interaction, using everything before it as context.
        test_target = items[-1]
        test_hist = items[max(0, len(items) - 1 - seq_len):-1]
        pad_len = seq_len - len(test_hist)
        test_examples.append(([0] * pad_len + test_hist, test_target))

        # Train: sliding window over every position *strictly before* the
        # held-out final interaction, so no training target is the same
        # position (or later) than the test target.
        for t in range(min_seq_len, len(items) - 1):
            target = items[t]
            hist = items[max(0, t - seq_len):t]
            pad_len = seq_len - len(hist)
            train_examples.append(([0] * pad_len + hist, target))

    return train_examples, test_examples


class NextItemDataset(Dataset):
    """
    Next-item prediction with a candidate set of size m (paper's setup:
    "candidate set to 50"): candidates = [positive] + (m-1) sampled
    negatives, shuffled; label = index of positive within candidates.

    Takes a pre-built list of (hist_padded, target) examples (see
    `build_leave_one_out_examples`) rather than building its own sliding
    window, so the train/test split is decided once, upstream, at the
    user-sequence level.
    """

    def __init__(self, examples, n_items: int, n_candidates: int = 50, seed: int = 0):
        self.examples = examples
        self.n_items = n_items
        self.n_candidates = n_candidates
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        hist, target = self.examples[idx]
        # negatives sampled from shifted id space [1, n_items]
        negatives = self.rng.integers(1, self.n_items + 1, size=self.n_candidates * 2)
        negatives = np.unique(negatives[negatives != target])[: self.n_candidates - 1]
        while len(negatives) < self.n_candidates - 1:
            extra = self.rng.integers(1, self.n_items + 1)
            if extra != target and extra not in negatives:
                negatives = np.append(negatives, extra)
        candidates = np.concatenate([[target], negatives[: self.n_candidates - 1]])
        perm = self.rng.permutation(self.n_candidates)
        candidates = candidates[perm]
        label = int(np.where(candidates == target)[0][0])

        return (
            torch.tensor(hist, dtype=torch.long),
            torch.tensor(candidates, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )


def build_leave_two_out_examples(sequences, seq_len: int = 50, min_seq_len: int = 3):
    """
    Train / validation / test split for the accuracy-guided compression
    workflow. Extends `build_leave_one_out_examples` with a *validation*
    split so that threshold decisions and recovery checkpoint selection
    never touch the held-out test targets.

    Per user (items in time order, length n):
      - test:       target = items[n-1], history = items[:n-1]
      - validation: target = items[n-2], history = items[:n-2]
      - train:      sliding-window targets at positions
                    min_seq_len .. n-3 (strictly before the validation target)

    No training or validation target ever shares a position with the test
    target, and no training target shares a position with the validation
    target. (A user's earlier history legitimately appears as *context*
    for later held-out targets, exactly as in deployment.)

    The existing `build_leave_one_out_examples` is unchanged; results
    produced with it (the original benchmark tables) are not affected.
    """
    train_examples, val_examples, test_examples = [], [], []

    def _pad(hist):
        hist = hist[-seq_len:]
        return [0] * (seq_len - len(hist)) + hist

    for user_id, items in sequences:
        if len(items) < min_seq_len + 2:
            continue
        items = [i + 1 for i in items]  # reserve 0 for padding
        n = len(items)
        test_examples.append((_pad(items[: n - 1]), items[n - 1]))
        val_examples.append((_pad(items[: n - 2]), items[n - 2]))
        for t in range(min_seq_len, n - 2):
            train_examples.append((_pad(items[:t]), items[t]))
    return train_examples, val_examples, test_examples
