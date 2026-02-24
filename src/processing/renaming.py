import pandas as pd

def rename_columns_remove_numbers(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(
        columns=lambda c: "".join(ch for ch in c if not ch.isdigit()).rstrip("_")
    )

def normalize_sector_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza el nombre de la columna de sectores."""
    df = df.copy()
    if "SectorBranchesSIC" in df.columns:
        df = df.rename(columns={"SectorBranchesSIC": "SectorBranches"})
    if "SectorBranchesSBI" in df.columns:
        df = df.rename(columns={"SectorBranchesSBI": "SectorBranches"})
    return df
