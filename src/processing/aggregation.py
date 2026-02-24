import pandas as pd
import streamlit as st
import numpy as np

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Añade Year y Quarter a partir de Periods."""
    df = df.copy()
    df["Quarter"] = pd.to_datetime(df["Periods"], errors="coerce").dt.to_period("Q")
    df["Quarter_ts"] = df["Quarter"].dt.to_timestamp()
    return df

def aggregate_business_surveys(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """
    Agrega múltiples Business Survey datasets sumando TODAS las columnas numéricas menos Year,
    por (Periods, SectorBranches, Regions).

    - Si Regions no existe, se asigna 'ALL'
    - SectorBranchesSIC / SBI se normalizan
    """

    prepared = []

    for df in dfs:
        tmp = df.copy()

        # -----------------------------
        # Normalizar SectorBranches
        # -----------------------------
        if "SectorBranchesSIC" in tmp.columns:
            tmp = tmp.rename(columns={"SectorBranchesSIC": "SectorBranches"})
        if "SectorBranchesSBI" in tmp.columns:
            tmp = tmp.rename(columns={"SectorBranchesSBI": "SectorBranches"})

        # -----------------------------
        # Normalizar Regions
        # -----------------------------
        if "Regions" not in tmp.columns:
            tmp["Regions"] = "ALL"

        prepared.append(tmp)

    combined = pd.concat(prepared)

    numeric_cols = combined.select_dtypes(include=np.number).columns.difference(["Periods"])

    return (
        combined
        .groupby(["Periods",  "SectorBranches", "Regions"], as_index=False)
        .agg({col: "sum" for col in numeric_cols})
        .sort_values(["SectorBranches"])
    )
