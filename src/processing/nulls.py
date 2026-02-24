import pandas as pd
import streamlit as st


def show_null_analysis(df: pd.DataFrame, table_name: str):
    with st.expander(f"Valores nulos por columna – {table_name}"):
        total_rows = len(df)
        if total_rows == 0:
            st.warning("Tabla vacía")
            return

        null_counts = df.isnull().sum()
        null_ratio = (null_counts / total_rows).round(4)

        null_df = (
            pd.DataFrame(
                {"null_count": null_counts, "null_ratio": null_ratio}
            )
            .query("null_count > 0")
            .sort_values("null_ratio", ascending=False)
        )

        st.metric("Filas totales", total_rows)
        st.dataframe(null_df, use_container_width=True)


def get_high_null_columns(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    null_ratio = df.isnull().mean()
    high_nulls = null_ratio[null_ratio > threshold]

    return high_nulls.reset_index().rename(
        columns={"index": "column", 0: "null_ratio"}
    )


def drop_high_null_columns(
    df: pd.DataFrame, high_nulls_df: pd.DataFrame
) -> pd.DataFrame:
    return df.drop(columns=high_nulls_df["column"].tolist())
