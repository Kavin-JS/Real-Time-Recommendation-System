"""
Synthetic generator that mimics the schema and statistical shape of the
Alibaba Taobao User Behavior Dataset (UserBehavior.csv):
    columns: user_id, item_id, category_id, behavior_type, timestamp
    behavior_type in {pv, cart, fav, buy}

NOTE ON DATA PROVENANCE
------------------------
This sandbox has no network access to Alibaba Tianchi (the real dataset is
gated behind Tianchi's own auth/download flow and is not on an allowed
outbound domain), so the real 50M-log file cannot be pulled in here.
Instead we synthesize data that:
  - uses the same 5 columns / behavior taxonomy as the real set,
  - follows a similar long-tail item popularity distribution (Zipf),
  - gives each user a variable-length, time-ordered click/cart/fav/buy
    sequence, exactly like the real log,
so the modeling / pruning / quantization / distillation / benchmarking code
downstream is a faithful stand-in for what would run on the real file
(swap `generate_synthetic_taobao` for a CSV loader and nothing else changes).
"""
import numpy as np
import pandas as pd

BEHAVIOR_TYPES = ["pv", "cart", "fav", "buy"]
BEHAVIOR_WEIGHTS = [0.89, 0.05, 0.03, 0.03]  # pv dominates, matches real UserBehavior ratios


def generate_synthetic_taobao(
    n_users: int = 5000,
    n_items: int = 2000,
    n_categories: int = 200,
    avg_events_per_user: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Zipfian item popularity (long-tail), like real e-commerce click logs
    item_rank = np.arange(1, n_items + 1)
    item_probs = 1.0 / item_rank
    item_probs = item_probs / item_probs.sum()

    item_to_cat = rng.integers(0, n_categories, size=n_items)

    rows = []
    start_ts = 1511539200  # 2017-11-25, matches real dataset's time window
    for user_id in range(n_users):
        n_events = max(5, int(rng.poisson(avg_events_per_user)))
        item_ids = rng.choice(n_items, size=n_events, p=item_probs)
        behaviors = rng.choice(BEHAVIOR_TYPES, size=n_events, p=BEHAVIOR_WEIGHTS)
        # timestamps increasing within a ~7 day window per user
        offsets = np.sort(rng.integers(0, 7 * 24 * 3600, size=n_events))
        for item_id, behavior, off in zip(item_ids, behaviors, offsets):
            rows.append((user_id, int(item_id), int(item_to_cat[item_id]), behavior, start_ts + int(off)))

    df = pd.DataFrame(rows, columns=["user_id", "item_id", "category_id", "behavior_type", "timestamp"])
    df.sort_values(["user_id", "timestamp"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def build_sequences(df: pd.DataFrame, max_seq_len: int = 100, min_seq_len: int = 5):
    """
    Truncate each user's behavior sequence to the latest `max_seq_len`
    entries, as described in the paper's experimental setup.
    Returns: list of (user_id, item_seq) with item_seq sorted by time.
    """
    sequences = []
    for user_id, g in df.groupby("user_id", sort=False):
        items = g["item_id"].tolist()
        if len(items) < min_seq_len:
            continue
        items = items[-max_seq_len:]
        sequences.append((user_id, items))
    return sequences


if __name__ == "__main__":
    df = generate_synthetic_taobao()
    print(df.head())
    print(f"rows={len(df)} users={df.user_id.nunique()} items={df.item_id.nunique()}")
