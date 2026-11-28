"""Split variant groups without sharing source images across partitions."""

import random

def row_group_id(row):
    if row.get("image_id") is not None:
        return row["image_id"]
    return row.get("image") or row["id"]


def group_ids(rows):
    return {row_group_id(row) for row in rows}


def validate_explicit_splits(train_rows, val_rows, test_rows):
    train_groups = group_ids(train_rows)
    val_groups = group_ids(val_rows)
    test_groups = group_ids(test_rows)
    overlap = (
        train_groups.intersection(val_groups)
        | train_groups.intersection(test_groups)
        | val_groups.intersection(test_groups)
    )
    if overlap:
        raise RuntimeError(f"explicit split leakage: {len(overlap)} overlapping groups")
    return train_groups, val_groups, test_groups


def group_split_rows(rows, val_frac, test_frac, seed):
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac >= 1:
        raise ValueError("Require val_frac >= 0, test_frac >= 0, and sum < 1.")
    groups = {}
    for row in rows:
        group_id = row_group_id(row)
        groups.setdefault(group_id, []).append(row)

    group_items = list(groups.items())
    rng = random.Random(seed)
    rng.shuffle(group_items)

    target_val = max(1, round(len(rows) * val_frac))
    target_test = round(len(rows) * test_frac)
    val_rows = []
    test_rows = []
    train_rows = []
    val_groups = set()
    test_groups = set()
    for group_id, group_rows in group_items:
        if len(val_rows) < target_val:
            val_rows.extend(group_rows)
            val_groups.add(group_id)
        elif len(test_rows) < target_test:
            test_rows.extend(group_rows)
            test_groups.add(group_id)
        else:
            train_rows.extend(group_rows)

    train_group_ids = {row_group_id(row) for row in train_rows}
    overlap = (
        train_group_ids.intersection(val_groups)
        | train_group_ids.intersection(test_groups)
        | val_groups.intersection(test_groups)
    )
    if overlap:
        raise RuntimeError(f"group split leakage: {len(overlap)} overlapping groups")
    if not train_rows or not val_rows:
        raise ValueError("Grouped splitting requires nonempty training and validation sets.")
    return train_rows, val_rows, test_rows, train_group_ids, val_groups, test_groups
