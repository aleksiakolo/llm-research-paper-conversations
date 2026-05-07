from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def create_train_val_test_split(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    stratify_col: str | None = "primary_category",
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Create train/validation/test splits.

    If stratification is not possible because some categories are too small,
    the function falls back to random splitting.
    """
    if round(train_size + val_size + test_size, 5) != 1.0:
        raise ValueError("train_size + val_size + test_size must equal 1.0")

    df = df.copy()

    stratify = None
    if stratify_col and stratify_col in df.columns:
        counts = df[stratify_col].value_counts()
        valid_for_stratify = df[stratify_col].map(counts) >= 2

        if valid_for_stratify.all() and df[stratify_col].nunique() > 1:
            stratify = df[stratify_col]

    try:
        train_df, temp_df = train_test_split(
            df,
            train_size=train_size,
            random_state=random_seed,
            stratify=stratify,
        )
    except ValueError:
        train_df, temp_df = train_test_split(
            df,
            train_size=train_size,
            random_state=random_seed,
            stratify=None,
        )

    relative_val_size = val_size / (val_size + test_size)

    temp_stratify = None
    if stratify_col and stratify_col in temp_df.columns:
        counts = temp_df[stratify_col].value_counts()
        valid_for_stratify = temp_df[stratify_col].map(counts) >= 2

        if valid_for_stratify.all() and temp_df[stratify_col].nunique() > 1:
            temp_stratify = temp_df[stratify_col]

    try:
        val_df, test_df = train_test_split(
            temp_df,
            train_size=relative_val_size,
            random_state=random_seed,
            stratify=temp_stratify,
        )
    except ValueError:
        val_df, test_df = train_test_split(
            temp_df,
            train_size=relative_val_size,
            random_state=random_seed,
            stratify=None,
        )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    return (
        pd.concat([train_df, val_df, test_df], ignore_index=True)
        .sample(frac=1, random_state=random_seed)
        .reset_index(drop=True)
    )
