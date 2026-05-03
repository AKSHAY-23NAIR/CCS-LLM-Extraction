import pandas as pd


def load_facts(path: str) -> pd.DataFrame:
    """
    Loads factual statements and their negations.

    Expected columns:
    - statement
    - negated_statement
    - label
    """
    df = pd.read_csv(path)

    required_columns = {"statement", "negated_statement", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_columns}")

    df = df.dropna(subset=["statement", "negated_statement", "label"])
    df["label"] = df["label"].astype(int)

    return df