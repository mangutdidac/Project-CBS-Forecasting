import pandas as pd
import numpy as np
import streamlit as st
import seaborn as sns
from src.processing.renaming import normalize_sector_columns
from src.config.tables import TABLE_CONFIG
from src.processing.nulls import (
    show_null_analysis,
    get_high_null_columns,
    drop_high_null_columns,
)
from src.processing.selection import select_available_columns
from src.processing.renaming import rename_columns_remove_numbers
from src.processing.aggregation import aggregate_business_surveys
from src.export.exporter import compress_files
from src.ingestion.cbs_loader import load_table_list, get_table_data

st.header("Inspeccion de tablas CBS para Forecasting")
st.subheader("Visualización de tablas disponibles en CBS.")
table_list = load_table_list()
st.dataframe(table_list, use_container_width=True)

st.subheader("Selección de tabla para análisis.")
table_ids = TABLE_CONFIG.keys()
selected_table_id = st.selectbox("Selecciona una tabla CBS", table_ids)
cfg = TABLE_CONFIG[selected_table_id]
df_raw = get_table_data(selected_table_id)

st.markdown("### Vista previa")
st.dataframe(df_raw.head(20), use_container_width=True)

# NULL ANALYSIS
st.divider()
st.subheader("Análisis de valores nulos")
col_nulls, col_diag = st.columns([6, 4])

with col_nulls:
    show_null_analysis(df_raw, selected_table_id)

with col_diag:
    high_nulls_df = get_high_null_columns(df_raw, cfg["null_threshold"])
    st.markdown("### Columnas con exceso de nulos")
    st.dataframe(high_nulls_df, use_container_width=True)
    st.write("Total columnas eliminables:", len(high_nulls_df))

st.divider()
st.subheader("Limpieza automática por nulos")
df_no_high_nulls = drop_high_null_columns(df_raw, high_nulls_df)

col_clean, col_remaining = st.columns(2)
with col_clean:
    st.markdown("### Resultado de la limpieza")
    st.write("Columnas originales:", df_raw.shape[1])
    st.write("Columnas tras limpieza:", df_no_high_nulls.shape[1])

with col_remaining:
    with st.expander("Ver columnas restantes"):
        st.write(df_no_high_nulls.columns.tolist())

st.divider()
st.subheader("Selección de variables relevantes")
df_selected, selected_columns = select_available_columns(df_no_high_nulls, cfg["columns"])
missing_columns = list(set(cfg["columns"]) - set(selected_columns))

col_sel, col_missing = st.columns(2)
with col_sel:
    st.markdown("### Columnas seleccionadas")
    st.write(missing_columns if missing_columns else "Ninguna")
    df_selected = normalize_sector_columns(df_selected)
    df_final = rename_columns_remove_numbers(df_selected)

with col_missing:
    st.markdown("### Columnas finaleas renombradas")
    st.dataframe(df_final.head(20), use_container_width=True)

st.divider()
st.subheader("Eliminamos todas las filas donde el valor de la columna Periods no esté contenida entre 2015 y 2025")
df_final = df_final[df_final["Periods"].between("2015-01-01", "2025-12-31")]

st.subheader("Dataset final listo para modelado")

# -------------------------
# Dataset combinado
# -------------------------

# Hacemos el merge de los 3 datasets para tener un dataset maestro combinado,
# sumando las columnas numéricas por Periods, SectorBranches y Regions,
# y sin tener en cuenta Years, si es que existe

# Seleccionamos hasta 3 tablas desde la configuración (ajustable)
table_ids_to_merge = list(TABLE_CONFIG.keys())[:3]

dfs_to_merge = []
for tid in table_ids_to_merge:
    cfg_i = TABLE_CONFIG[tid]
    df_i = get_table_data(tid)

    # Limpieza por nulos y selección de columnas según configuración
    high_nulls_i = get_high_null_columns(df_i, cfg_i["null_threshold"])
    df_i = drop_high_null_columns(df_i, high_nulls_i)
    df_i, _ = select_available_columns(df_i, cfg_i["columns"])
    df_i = rename_columns_remove_numbers(df_i)
    # Filtramos el rango de Periods
    df_i = df_i[df_i["Periods"].between("2015-01-01", "2025-12-31")]

    dfs_to_merge.append(df_i)

# Concatenamos
if dfs_to_merge:
    df_combined = pd.concat(dfs_to_merge, ignore_index=True, sort=False)
else:
    df_combined = pd.DataFrame()

# Eliminamos columna Year si existe (no la consideramos para el agrupamiento)
if "Year" in df_combined.columns:
    df_combined = df_combined.drop(columns=["Year"])

# Columnas por las que agruparemos (siempre que existan)
group_cols = [c for c in ["Periods", "SectorBranches", "Regions"] if c in df_combined.columns]

# Columnas numéricas a sumar
numeric_cols = df_combined.select_dtypes(include=[np.number]).columns.tolist()

# Aseguramos que exista la columna Regions y que no tenga NaN (usar 'All' como valor por defecto)
if "Regions" not in df_combined.columns:
    df_combined["Regions"] = "All"
else:
    df_combined["Regions"] = df_combined["Regions"].fillna("All")

# Rellenamos también otras columnas de agrupamiento para evitar grupos con NaN
for col in ["Periods", "SectorBranches"]:
    if col in df_combined.columns:
        df_combined[col] = df_combined[col].fillna("All")

# Recomputamos columnas de agrupamiento y columnas numéricas tras los cambios
group_cols = [c for c in ["Periods", "SectorBranches", "Regions"] if c in df_combined.columns]
numeric_cols = df_combined.select_dtypes(include=[np.number]).columns.tolist()

# Si no hay columnas de agrupamiento, dejamos el combinado tal cual
if not group_cols:
    df_final = df_combined.copy()
else:
    if numeric_cols:
        df_final = (
            df_combined
            .groupby(group_cols, dropna=False)[numeric_cols]
            .sum()
            .reset_index()
        )
    else:
        # Si no hay columnas numéricas, devolvemos los grupos únicos
        df_final = df_combined[group_cols].drop_duplicates().reset_index(drop=True)

# Aseguramos que las columnas esperadas para la agregación existan para evitar KeyError
expected_cols = ["Periods", "SectorBranches", "Regions"]
for col in expected_cols:
    if col not in df_final.columns:
        # Rellenamos con un valor por defecto para que la agregación no falle
        df_final[col] = "All"
    # Aseguramos que no queden NaN tras cualquier operación
    df_final[col] = df_final[col].fillna("All")

# Normalizamos Periods a tipo datetime si es posible (aggregate_business_surveys puede esperar fechas)
if "Periods" in df_final.columns:
    if not pd.api.types.is_datetime64_any_dtype(df_final["Periods"]):
        df_final["Periods"] = pd.to_datetime(df_final["Periods"], errors="coerce")

df_master = aggregate_business_surveys([df_final])

# Unique values and % of each column
unique_values = df_master.nunique()


st.write("Valores únicos por columna:")
st.dataframe(unique_values, use_container_width=True)

st.write("Porcentaje de cada valor por columna:")
st.dataframe(unique_values / unique_values.sum() * 100, use_container_width=True)

st.subheader("Dataset maestro (master table)")

# Safely extract Year from Periods handling different dtypes (datetime, string, or others)
if "Periods" in df_master.columns:
    if pd.api.types.is_datetime64_any_dtype(df_master["Periods"]):
        # Periods already datetime-like
        df_master["Year"] = df_master["Periods"].dt.year
    else:
        # Try to parse as datetime and extract year; if parsing fails, fall back to first 4 chars
        parsed_year = pd.to_datetime(df_master["Periods"], errors="coerce").dt.year
        fallback_year = df_master["Periods"].astype(str).str[:4]
        df_master["Year"] = pd.to_numeric(parsed_year.fillna(fallback_year), errors="coerce")
else:
    df_master["Year"] = np.nan

st.write("Reorganizamos columnas para mejor visualización")
cols = df_final.columns.tolist()
cols = ["Periods", "Year", "SectorBranches", "Regions"] + [
    col for col in cols if col not in ["Periods", "Year", "SectorBranches", "Regions"]
]
df_master = df_master[cols]

st.dataframe(df_master, use_container_width=True)



st.divider()
st.subheader("Exportación")
clean_tables = {selected_table_id: df_final}
col1,col2,col3 = st.columns(3)
with col1:
    st.write("Descargar ZIP con el dataset seleccionado limpio")
    if st.button("Descargar ZIP"):
        zip_bytes = compress_files(clean_tables)
        st.download_button(
            label="Descargar ZIP",
            data=zip_bytes,
            file_name="cbs_clean_datasets.zip",
            mime="application/zip",
        )
with col2:
        st.write("Exportar a CSV en data/")
        if st.button("Exportar"):
            for table_id, df in clean_tables.items():
                df.to_csv(f"data/{table_id}_clean.csv", index=False)
            st.success("Datasets exportados a la carpeta data/")
with col3:  
    st.write("Guardar df_master en /data para uso local")
    if st.button("Guardar"):
        df_master.to_csv("data/cbs_master_dataset.csv", index=False)
        st.success("Dataset guardado en data/")
    st.write("El dataset maestro se ha guardado en la carpeta `data/` del proyecto para su uso local. Puedes cargar este archivo directamente desde tu entorno de desarrollo para análisis o modelado posterior.")