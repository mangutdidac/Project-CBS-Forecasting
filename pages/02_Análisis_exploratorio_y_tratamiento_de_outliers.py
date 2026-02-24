# =============================================================
# 02_Data_Preparation.py
# Exploratory Data Analysis sobre df_master
# =============================================================

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from scipy.stats import shapiro, probplot
from statsmodels.tsa.seasonal import seasonal_decompose
from pandas.plotting import autocorrelation_plot

from src.utils.utils import (
    show_unique_values_by_column,
    describe_dataset,
    compute_basic_kpis,
    render_kpis,
)

sns.set_theme(style="whitegrid")

# -------------------------------------------------------------
# 1. Visualizaciones
# -------------------------------------------------------------

def plot_box(df, column: str, title: str):
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=df[column])
    plt.title(title)
    st.pyplot(plt)
    plt.clf()

def plot_hist_kde(df, column: str, title: str):
    plt.figure(figsize=(8, 4))
    sns.histplot(df[column], kde=True, bins=30)
    plt.title(title)
    st.pyplot(plt)
    plt.clf()

def plot_qq(df, column: str, title: str):
    plt.figure(figsize=(6, 6))
    probplot(df[column].dropna(), plot=plt)
    plt.title(title)
    st.pyplot(plt)
    plt.clf()

def plot_quarterly_trend(df, y: str, title: str):
    plt.figure(figsize=(12, 5))
    sns.lineplot(data=df, x="Periods", y=y, marker="o")
    plt.title(title)
    plt.xticks(rotation=45)
    st.pyplot(plt)
    plt.clf()

def plot_heatmap_correlation(df: pd.DataFrame):
    num_df = df.select_dtypes(include="number")
    corr = num_df.corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8},
        linewidths=0.5,
    )
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.title("Mapa de correlaciones (valores)")
    st.pyplot(plt)
    plt.clf()

def plot_balance_by_sector(df):
    data = df[df["Regions"] != "All"]
    order = (
        data.groupby("Regions")["BalanceTurnoverNextThreeMonths"]
        .mean()
        .sort_values(ascending=False)
        .index
    )

    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=data,
        x="SectorBranches",
        y="BalanceTurnoverNextThreeMonths",
        order=order,
    )
    plt.xticks(rotation=45)
    st.pyplot(plt)
    plt.clf()



def prepare_time_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Periods ya es datetime → usamos directamente
    df["Date"] = df["Periods"]

    return df.sort_values(["SectorBranches", "Regions", "Date"])

def plot_scatter(df, x_col, y_col, title):
    data = df[[x_col, y_col]].dropna()
    if data.empty:
        st.write(f"No hay datos para {title}")
        return
    data = data.rename(columns={x_col: x_col, y_col: y_col})
    st.caption(title)
    st.scatter_chart(data, use_container_width=True)

# Lags

def add_lag_features(
    df: pd.DataFrame,
    target: str,
    lags=(1, 2, 4)
) -> pd.DataFrame:

    df = df.copy()

    for lag in lags:
        df[f"{target}_lag_{lag}"] = (
            df
            .groupby(["SectorBranches", "Regions"])[target]
            .shift(lag)
        )

    return df

def add_rolling_features(
    df: pd.DataFrame,
    target: str,
    windows=(2, 4)
) -> pd.DataFrame:

    df = df.copy()

    for w in windows:
        df[f"{target}_roll_mean_{w}"] = (
            df
            .groupby(["SectorBranches", "Regions"])[target]
            .shift(1)
            .rolling(window=w)
            .mean()
        )

    return df

def target_encoding(
    df: pd.DataFrame,
    target: str,
    col: str
) -> pd.Series:

    return df.groupby(col)[target].transform("mean")

def final_cleanup(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna().reset_index(drop=True)



# -------------------------------------------------------------
# 2. App principal
# -------------------------------------------------------------

def main():
    st.header("EDA y Preparación — Dataset Maestro")

    # -------------------------
    # Carga ÚNICA del dataset
    # -------------------------
    try:
        df_master = pd.read_csv("data/cbs_master_dataset.csv")
    except FileNotFoundError:
        st.error("No se encuentra data/cbs_master_dataset.csv. Ejecuta antes la Page 1.")
        st.stop()

    # Tipos
    df_master["Periods"] = pd.to_datetime(df_master["Periods"], errors="coerce")
    df_master["Year"] = pd.to_numeric(df_master["Year"], errors="coerce")

    # -------------------------
    # Descripción general
    # -------------------------
    describe_dataset(df_master, "Dataset Maestro")
    show_unique_values_by_column(df_master, "Dataset Maestro")

    # -------------------------
    # KPIs
    # -------------------------
    st.subheader("KPIs principales")
    render_kpis(compute_basic_kpis(df_master))

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Distribución – BalanceTurnoverNextThreeMonths")
        plot_box(
            df_master,
            "BalanceTurnoverNextThreeMonths",
            "Boxplot original",
        )

    with col2:
        st.subheader("Evolución temporal")
        plot_quarterly_trend(
            df_master,
            "BalanceTurnoverNextThreeMonths",
            "Evolución trimestral",
        )

    with col3:
        st.subheader("Mapa de correlaciones")
        plot_heatmap_correlation(df_master)

    # -------------------------------------------------
    # OUTLIERS
    # -------------------------------------------------

    st.info(
        "Los outliers pueden deberse a sectores volátiles, shocks económicos o ruido "
        "en la encuesta. Se aplica capping por IQR y se valida visualmente su impacto."
    )

    st.markdown("### Capping por IQR")

    # Guardar variable original para comparación
    original = df_master["BalanceTurnoverNextThreeMonths"].copy()

    Q1 = original.quantile(0.25)
    Q3 = original.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df_master["BalanceTurnoverNextThreeMonths"] = original.clip(
        lower=lower_bound,
        upper=upper_bound,
    )

    # -------------------------------------------------
    # VALIDACIÓN VISUAL DEL TRATAMIENTO
    # -------------------------------------------------

    st.subheader("Validación visual del tratamiento de outliers")

    # Preparar series
    s_before = original.dropna()
    s_after = df_master["BalanceTurnoverNextThreeMonths"].dropna()

    # Estadísticas comparativas resumidas
    stats = {
        "mean": [s_before.mean(), s_after.mean()],
        "median": [s_before.median(), s_after.median()],
        "std": [s_before.std(), s_after.std()],
        "Q1": [s_before.quantile(0.25), s_after.quantile(0.25)],
        "Q3": [s_before.quantile(0.75), s_after.quantile(0.75)],
        "count": [s_before.count(), s_after.count()],
    }
    stats_df = pd.DataFrame(stats, index=["Before", "After"]).T

    # Mostrar estadísticas en columnas (más legible)
    st.markdown("**Resumen estadístico (antes vs después)**")
    st.dataframe(stats_df.round(3))

    # Figura con comparativa: 3 filas (box, hist+kde, qq) x 2 columnas (before/after)
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # Row 0: Boxplots
    sns.boxplot(x=s_before, ax=axes[0, 0], color="steelblue")
    axes[0, 0].set_title("Boxplot — BEFORE capping")
    axes[0, 0].set_xlabel("BalanceTurnoverNextThreeMonths")

    sns.boxplot(x=s_after, ax=axes[0, 1], color="seagreen")
    axes[0, 1].set_title("Boxplot — AFTER capping")
    axes[0, 1].set_xlabel("BalanceTurnoverNextThreeMonths")

    # Row 1: Hist + KDE (use same x-limits for direct comparison)
    all_min = min(s_before.min(), s_after.min())
    all_max = max(s_before.max(), s_after.max())
    bins = 30

    sns.histplot(s_before, kde=True, bins=bins, ax=axes[1, 0], color="steelblue")
    axes[1, 0].set_title("Distribución + KDE — BEFORE")
    axes[1, 0].set_xlim(all_min, all_max)

    sns.histplot(s_after, kde=True, bins=bins, ax=axes[1, 1], color="seagreen")
    axes[1, 1].set_title("Distribución + KDE — AFTER")
    axes[1, 1].set_xlim(all_min, all_max)

    # Row 2: QQ-plots
    probplot(s_before, plot=axes[2, 0])
    axes[2, 0].set_title("QQ-Plot — BEFORE")

    probplot(s_after, plot=axes[2, 1])
    axes[2, 1].set_title("QQ-Plot — AFTER")

    # Ajustes finales y renderizado
    for ax in axes.flatten():
        ax.tick_params(axis="x", rotation=30)

    st.pyplot(fig)
    plt.clf()


    decomp = seasonal_decompose(
        df_master.set_index("Periods")["BalanceTurnoverNextThreeMonths"],
        model="additive",   
        period=4
    )
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Descomposición estacional")
        fig, axes = plt.subplots(4, 1, figsize=(12, 10))
        decomp.observed.plot(ax=axes[0], title="Observado")
        decomp.trend.plot(ax=axes[1], title="Tendencia")
        decomp.seasonal.plot(ax=axes[2], title="Estacionalidad")
        decomp.resid.plot(ax=axes[3], title="Residuos")
        plt.tight_layout()
        st.pyplot(fig)
        plt.clf()
    with col2:
        st.subheader("Evolución temporal (después de capping)")
        plot_quarterly_trend(
            df_master,
            "BalanceTurnoverNextThreeMonths",
            "Evolución trimestral (después de capping)",
    )
        
    # Visualizacion de las diferentes graficas y charts despues de tratar los outliers
    # Chart distribucion BalanceTurnoverNextThreeMonths vs BalanceWorkforceLastThreeMonths




    # -------------------------
    # Lags
    # -------------------------
    st.subheader("Autocorrelación y lags")
    plt.figure(figsize=(10, 5))
    autocorrelation_plot(df_master["BalanceTurnoverNextThreeMonths"].dropna())
    plt.title("Autocorrelación de BalanceTurnoverNextThreeMonths")
    st.pyplot(plt)
    plt.clf()

    TARGET = "BalanceTurnoverNextThreeMonths"

    EXOG_VARS = [
    "BalanceWorkforceLastThreeMonths",
    "BalanceWorkforceNextThreeMonths",
    "BalancePurchaseOrders",
    "BalanceTurnoverLastThreeMonths",
    "BalanceBusinessClimateLastMonths",
    "BalanceEconomicClimateNextMonths",
    "BalanceProfitabilityLastMonths",
    ]


    df = prepare_time_index(df_master)

    df = add_lag_features(df, TARGET)
    df = add_rolling_features(df, TARGET)

    df["Sector_TE"] = target_encoding(df, TARGET, "SectorBranches")
    df["Region_TE"] = target_encoding(df, TARGET, "Regions")

    df = final_cleanup(df)

    # Mostrar primeras filas del dataset con nuevas features
    st.markdown("### Dataset con features de lags, rolling y target encoding")
    st.dataframe(df.head(), use_container_width=True)


    st.subheader("Relación entre variables clave y el resto de variables numéricas")

    # Mostrar en filas de 3 columnas, rellenando secuencialmente con las gráficas
    for i in range(0, len(EXOG_VARS), 3):
        row_vars = EXOG_VARS[i : i + 3]
        cols = st.columns(3)
        for col, var in zip(cols, row_vars):
            with col:
                plot_scatter(df, var, TARGET, f"{var} vs {TARGET}")



    # -------------------------
    # Regiones
    # -------------------------
    plot_quarterly_trend(
        df_master[df_master["Regions"] != "All"],
        "BalanceTurnoverNextThreeMonths",
        "Evolución trimestral por Región (excluyendo 'All')",
    )

    top_regions = (
        df_master[df_master["Regions"] != "All"]
        .groupby("Regions")["BalanceTurnoverNextThreeMonths"]
        .mean()
        .nlargest(10)
    )
    st.dataframe(top_regions)

    # Plot BalanceTurnoverNextThreeMonths vs BalanceWorkforceLastThreeMonths por Región ordenado en Quarters
    df_plot = df_master[df_master["Regions"] != "All"].copy()
    # Asegurarse de tener la columna Quarter
    df_plot["Quarter"] = df_plot["Periods"].dt.to_period("Q").astype(str)

    # Limitar a las top regiones para evitar demasiadas facetas (usar las calculadas arriba si existen)
    top_regions_list = top_regions.index.tolist()[:6] if "top_regions" in locals() else df_plot["Regions"].unique().tolist()[:6]

    # Poner las dos series en formato long para plotearlas juntas y marcar puntos por Quarter
    df_melt = df_plot.melt(
        id_vars=["Periods", "Regions", "Quarter"],
        value_vars=["BalanceWorkforceLastThreeMonths"],
        var_name="Metric",
        value_name="Value",
    )

    fig = px.line(
        df_melt[df_melt["Regions"].isin(top_regions_list)],
        x="Periods",
        y="Value",
        color="Metric",
        symbol="Quarter",
        facet_col="Regions",
        markers=True,
        title="BalanceWorkforceLastThreeMonths por Región (Top regiones) — dividido por Quarter",
    )
    st.plotly_chart(fig, use_container_width=True)


    st.caption(
        f"Uso de memoria: {df_master.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
    )

    # -------------------------------------------------------------
    # EXPORTACIÓN FINAL PARA MODELADO
    # -------------------------------------------------------------

    df = df.sort_values("Date")

    df.to_csv("data/ML_data/final_dataset.csv", index=False)

    st.info(
        "Se ha exportado el dataset final a data/ML_data/final_dataset.csv para su uso en Azure ML."
    )

if __name__ == "__main__":
    main()
