import streamlit as st

# =============================================================
# 00_Home.py
# Página de Inicio — Proyecto Final
# Dídac Mangut Soria
# =============================================================



st.set_page_config(
    page_title="Proyecto Final | Forecasting Económico",
    page_icon="📊",
    layout="wide"
)

# -------------------------------------------------------------
# HEADER
# -------------------------------------------------------------

st.markdown("""
# 📊 Proyecto Final — Análisis y Forecasting Económico

## Dídac Mangut Soria  
**Analista de Datos**
""")

st.markdown("---")

# -------------------------------------------------------------
# INTRODUCCIÓN
# -------------------------------------------------------------

st.markdown("""
### 🎯 Objetivo del Proyecto

Este proyecto desarrolla un pipeline completo de análisis y modelado predictivo aplicado a datos económicos sectoriales.  
El objetivo principal es predecir el indicador:

> **🎯 Target:** `BalanceTurnoverNextThreeMonths`

Se trata de un problema de **forecasting con variables exógenas**, donde se modela la evolución futura del balance de facturación utilizando información histórica y variables económicas complementarias.

El proyecto ha sido desarrollado siguiendo un enfoque estructurado y profesional:
- Exploratory Data Analysis (EDA)
- Tratamiento estadístico de outliers
- Feature Engineering temporal
- Preparación de dataset para Machine Learning
- Entrenamiento de modelo en entorno cloud (Azure ML)
""")

# -------------------------------------------------------------
# DATASET Y VARIABLES
# -------------------------------------------------------------

st.markdown("---")
st.markdown("## 📂 Dataset y Variables")

st.markdown("""
El dataset maestro contiene información trimestral por sector y región, incluyendo indicadores económicos clave.

### 🎯 Variable Target
- `BalanceTurnoverNextThreeMonths`

### 📈 Variables Exógenas (Features principales)
- `BalanceWorkforceLastThreeMonths`
- `BalanceWorkforceNextThreeMonths`
- `BalancePurchaseOrders`
- `BalanceTurnoverLastThreeMonths`
- `BalanceBusinessClimateLastMonths`
- `BalanceEconomicClimateNextMonths`
- `BalanceProfitabilityLastMonths`
- SectorBranches (codificada)
- Regions (codificada)

### ⏳ Features Temporales Generadas
- Lags: t-1, t-2, t-4
- Rolling Means: ventana 2Q y 4Q
- Target Encoding para variables categóricas
""")

# -------------------------------------------------------------
# METODOLOGÍA
# -------------------------------------------------------------

st.markdown("---")
st.markdown("## 🧠 Metodología Aplicada")

st.markdown("""
### 1️⃣ Exploratory Data Analysis (EDA)
- Análisis de distribuciones
- Mapas de correlación
- Análisis de autocorrelación
- Descomposición estacional
- Evaluación visual y estadística de normalidad

### 2️⃣ Tratamiento de Outliers
- Capping mediante método IQR
- Validación comparativa antes/después (boxplot, KDE, QQ-Plot)
- Evaluación del impacto en métricas descriptivas

### 3️⃣ Feature Engineering
- Generación de lags por sector y región
- Cálculo de medias móviles
- Codificación de variables categóricas
- Preparación estructurada para modelado supervisado

### 4️⃣ Split Temporal
- División 70% entrenamiento / 30% test
- Separación cronológica para evitar data leakage
- Evaluación out-of-sample
""")

# -------------------------------------------------------------
# TECNOLOGÍAS UTILIZADAS
# -------------------------------------------------------------

st.markdown("---")
st.markdown("## 🛠 Tecnologías Utilizadas")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
### 📊 Análisis y Procesamiento
- Python
- Pandas
- NumPy
- SciPy
- Statsmodels

### 📈 Visualización
- Matplotlib
- Seaborn
- Plotly
- Streamlit
""")

with col2:
    st.markdown("""
### 🤖 Machine Learning
- Modelos de regresión supervisada
- Evaluación con MAE / RMSE
- Forecasting con variables exógenas

### ☁ Cloud & Data
- Microsoft Azure
- Azure Data Lake
- Azure Machine Learning
- SQL
""")

# -------------------------------------------------------------
# ENFOQUE PROFESIONAL
# -------------------------------------------------------------

st.markdown("---")
st.markdown("## 🔎 Enfoque Profesional del Proyecto")

st.markdown("""
Este proyecto no se ha desarrollado como un simple notebook exploratorio, sino como una solución estructurada y escalable:

- Código modular organizado por capas (EDA, procesamiento, ML)
- Separación clara entre datos brutos, dataset maestro y dataset preparado
- Validación estadística antes de modelar
- Diseño consciente para evitar fuga de información
- Integración con entorno cloud para entrenamiento profesional

El enfoque combina análisis estadístico riguroso con orientación a negocio, traduciendo indicadores económicos en modelos predictivos accionables.
""")

# -------------------------------------------------------------
# VALOR APORTADO
# -------------------------------------------------------------

st.markdown("---")
st.markdown("## 🚀 Valor Añadido")

st.markdown("""
✔ Desarrollo end-to-end de un pipeline de análisis y forecasting  
✔ Integración de herramientas locales y cloud  
✔ Aplicación de técnicas estadísticas reales  
✔ Estructuración profesional del proyecto  
✔ Preparación para entornos empresariales de BI y Data Analytics  

Este proyecto demuestra capacidad técnica, pensamiento analítico estructurado y comprensión práctica de problemas reales de datos.
""")

st.markdown("---")

st.markdown("""
📩 **Dídac Mangut Soria**  
Analista de Datos | +34 611 44 37 71 | mangutdidac@gmail.com | [LinkedIn](https://www.linkedin.com/in/dídac-mangut-soria/)  
""")



from src.ingestion.cbs_loader import load_table_list, get_table_data
from src.processing.nulls import (
    show_null_analysis,
    get_high_null_columns,
    drop_high_null_columns,
)
from src.processing.selection import select_available_columns
from src.processing.renaming import rename_columns_remove_numbers
from src.export.exporter import compress_files
from src.config.tables import TABLE_CONFIG
