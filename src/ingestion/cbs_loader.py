import os
import io
import zipfile
import pandas as pd
import cbsodata
import streamlit as st


DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# --------------------------------------------------
# FUNCIONES CACHEADAS
# --------------------------------------------------

@st.cache_data(show_spinner="Cargando lista de tablas CBS...")
def load_table_list() -> pd.DataFrame:
    return pd.DataFrame(cbsodata.get_table_list())


@st.cache_data(show_spinner="Descargando datos de CBS...")
def load_cbs_table(table_id: str) -> pd.DataFrame:
    return pd.DataFrame(cbsodata.get_data(table_id))


@st.cache_data(show_spinner="Cargando datos desde disco...")
def load_or_cache_table(table_id: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{table_id}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    df = load_cbs_table(table_id)
    df.to_parquet(path)
    return df

@st.cache_data
def read_csv(path: str) -> pd.DataFrame:
    """Lectura cacheada de CSV."""
    return pd.read_csv(path)



def get_table_data(table_id: str) -> pd.DataFrame:
    return load_or_cache_table(table_id)
