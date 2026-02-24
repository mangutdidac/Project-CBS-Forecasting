import pandas as pd
import streamlit as st
import numpy as np
from  src.processing.aggregation import add_time_features
from src.processing.renaming import normalize_sector_columns


def show_unique_values_by_column(
    df: pd.DataFrame,
    dataset_name: str,
    max_values: int = 20
):
    """
    Muestra los valores únicos de cada columna de un DataFrame.
    Si una columna tiene muchos valores únicos, se muestran solo los primeros.
    """

    st.subheader(f"Valores únicos por columna — {dataset_name}")
    st.caption(
        f"Se muestran hasta {max_values} valores únicos por columna "
        "(si hay más, se indica el total)."
    )

    for col in df.columns:
        unique_vals = df[col].dropna().unique()
        n_unique = len(unique_vals)

        with st.expander(f"{col} — {n_unique} valores únicos"):
            if n_unique == 0:
                st.write("Columna vacía o solo valores nulos.")
            elif n_unique <= max_values:
                st.write(list(unique_vals))
            else:
                st.write(list(unique_vals[:max_values]))
                st.caption(f"... y {n_unique - max_values} valores adicionales")

def describe_dataset(df: pd.DataFrame, dataset_name: str):
    """
    Muestra una descripción breve del dataset y métricas básicas.
    """

    st.header(f"Descripción del dataset — {dataset_name}")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Filas", df.shape[0])
    with col2:
        st.metric("Columnas", df.shape[1])
    with col3:
        st.metric("Columnas numéricas", df.select_dtypes(include="number").shape[1])
    with col4:
        st.metric("Columnas categóricas", df.select_dtypes(exclude="number").shape[1])

    st.markdown("**Vista previa**")
    st.dataframe(df.head(), use_container_width=True)

def compute_basic_kpis(df: pd.DataFrame) -> dict:
    """Calcula KPIs básicos numéricos."""
    numeric = df.select_dtypes(include=[np.number])
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "start_year": int(df["Year"].min()),
        "end_year": int(df["Year"].max()),
        "mean_turnover_next_3m": numeric.get("BalanceTurnoverNextThreeMonths", pd.Series()).mean(),
    }


def render_kpis(kpis: dict):
    """Renderiza KPIs en columnas."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Filas", kpis["rows"])
    c2.metric("Columnas", kpis["columns"])
    c3.metric("Año inicio", kpis["start_year"])
    c4.metric("Año fin", kpis["end_year"])
    c5.metric("Media Turnover +3M", round(kpis["mean_turnover_next_3m"], 2))

# -------------------------------------------------------------
# 4. Fusión y agregación de Business Surveys
# -------------------------------------------------------------

def merge_business_surveys(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    """Merge y agregación por SectorBranches y Periods."""
    numeric_cols = [
        "BalanceTurnoverLastThreeMonths",
        "BalanceTurnoverNextThreeMonths",
        "BalancePurchaseOrders",
        "BalanceWorkforceLastThreeMonths",
        "BalanceWorkforceNextThreeMonths",
        "BalanceBusinessClimateLastMonths",
        "BalanceEconomicClimateNextMonths",
        "BalanceProfitabilityLastMonths",
    ]

    def prepare(df):
        df = normalize_sector_columns(df)
        df = add_time_features(df)
        for col in numeric_cols:
            if col not in df.columns:
                df[col] = 0
        return df[["Periods", "Year", "SectorBranches"] + numeric_cols]

    combined = pd.concat([prepare(df1), prepare(df2)])

    return (
        combined
        .groupby(["Periods", "Year", "SectorBranches"], as_index=False)
        .sum()
        .sort_values(["SectorBranches", "Year"])
    )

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

        # -----------------------------
        # Asegurar tipos
        # -----------------------------
        tmp["Periods"] = tmp["Periods"].astype(str)
        tmp["SectorBranches"] = tmp["SectorBranches"].astype(str)
        tmp["Regions"] = tmp["Regions"].astype(str)
        

        prepared.append(tmp)

    # -----------------------------
    # Concatenar verticalmente
    # -----------------------------
    combined = pd.concat(prepared, axis=0, ignore_index=True)

    # -----------------------------
    # Columnas clave y numéricas
    # -----------------------------
    key_cols = ["Periods", "SectorBranches", "Regions"]
    numeric_cols = combined.select_dtypes(include="number").columns.tolist()

    # -----------------------------
    # Agregación FINAL (suma)
    # -----------------------------
    aggregated = (
        combined
        .groupby(key_cols, as_index=False)[numeric_cols]
        .sum()
        .sort_values(key_cols)
    )

    return aggregated