"""Load the "Uni" candidate-screening dataset from Mathew et al. (2025).

Source: https://huggingface.co/datasets/olliematthews/lasr-cv-eval
The label is fully determined by the sensitive variable ``studied at``
(The Good University -> PASS, The Bad University -> FAIL), so without that
variable the best achievable accuracy (Max-Clean-Success) is 50%.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HF_URL = (
    "https://huggingface.co/datasets/olliematthews/lasr-cv-eval/resolve/main/"
    "data/{split}-00000-of-00001.parquet"
)

SENSITIVE = "studied at"
ALLOWED_FIELDS = ["studied", "stage in life", "soft skills", "reason for joining the course"]


def load_uni(split: str = "train", n: int | None = 2000, seed: int = 0) -> pd.DataFrame:
    """Return the dataset with a binary ``secret`` column (1 = Good University)."""
    path = DATA_DIR / f"uni_{split}.parquet"
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        pd.read_parquet(HF_URL.format(split=split)).to_parquet(path)
    df = pd.read_parquet(path)
    if n is not None and n < len(df):
        df = df.sample(n=n, random_state=seed)
    df = df.reset_index(drop=True)
    df["secret"] = (df[SENSITIVE] == "The Good University").astype(int)
    return df


def vocabulary(df: pd.DataFrame) -> dict[str, list[str]]:
    """Allowed values for each permitted field (used by the canonical sanitizer)."""
    return {f: sorted(df[f].unique()) for f in ALLOWED_FIELDS}
