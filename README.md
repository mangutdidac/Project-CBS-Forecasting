<h1>📊 Análisis y Forecasting de Indicadores Económicos</h1>
<h2>Pipeline End-to-End de Análisis de Datos y Preparación para Machine Learning</h2>

<p><strong>Autor:</strong> Dídac Mangut Soria<br>
<strong>Perfil:</strong> Analista de Datos</p>

<hr>

<h2>🧠 Descripción General del Proyecto</h2>

<p>
Este proyecto desarrolla un pipeline completo de análisis de datos y preparación para modelos de Machine Learning aplicado a indicadores económicos trimestrales.
El objetivo principal es analizar, transformar y modelizar datos de sentimiento empresarial para predecir expectativas de facturación a corto plazo.
</p>

<p>
No se trata únicamente de un dashboard visual, sino de una solución estructurada que integra:
</p>

<ul>
<li>Análisis exploratorio avanzado (EDA)</li>
<li>Tratamiento estadístico de outliers</li>
<li>Descomposición temporal</li>
<li>Ingeniería de variables (feature engineering)</li>
<li>Split temporal para forecasting</li>
<li>Preparación para despliegue en Azure Machine Learning</li>
</ul>

<hr>

<h2>🎯 Objetivo Analítico</h2>

<p>
La variable objetivo (target) del modelo es:
</p>

<pre><code>BalanceTurnoverNextThreeMonths</code></pre>

<p>
Esta variable representa las expectativas de facturación para los próximos tres meses.
El objetivo es capturar patrones temporales, dinámicas sectoriales y relaciones económicas que permitan modelizar su comportamiento futuro.
</p>

<hr>

<h2>🏗 Arquitectura del Proyecto</h2>

<pre><code>
project CBS Forecasting/
│
├── data/
│   └── ML_data/
│       
│
├── pages/
|   └── 01_Extracción_de_datos_y_tratamiento_de_nulos.py
│   └── 02_Análisis_exploratorio_y_tratamiento_de_outliers.py
│
├── images/
|
|
├── src/
│   └── utils/
│   └── config/
│   └── export/
│   └── ingestion/
│   └── processing/
│
├── Inicio.py
├── requirements.txt
├── README.md
└── .gitignore
</code></pre>

<p>
El proyecto está estructurado siguiendo principios modulares para facilitar escalabilidad y mantenimiento.
</p>

<hr>

<h2>🔎 Proceso Analítico Paso a Paso</h2>

<h3>1️⃣ Carga y Validación de Datos</h3>

<ul>
<li>Lectura del dataset con Pandas</li>
<li>Conversión de columnas temporales a datetime</li>
<li>Validación de tipos numéricos</li>
<li>Control de memoria y estructura</li>
</ul>

<p><strong>Tecnologías:</strong> Python, Pandas, NumPy</p>

<hr>

<h3>2️⃣ Análisis Exploratorio de Datos (EDA)</h3>

<h4>Estadística Descriptiva</h4>
<ul>
<li>Resumen estadístico general</li>
<li>Identificación de valores únicos</li>
<li>Cálculo de KPIs principales</li>
</ul>

<h4>Análisis de Distribución</h4>
<ul>
<li>Boxplots</li>
<li>Histogramas con KDE</li>
<li>QQ-Plots</li>
<li>Validación de normalidad</li>
</ul>

<h4>Correlación</h4>
<ul>
<li>Matriz de correlaciones</li>
<li>Mapa de calor (heatmap)</li>
</ul>

<p><strong>Librerías utilizadas:</strong> Matplotlib, Seaborn, SciPy</p>

<hr>

<h3>3️⃣ Tratamiento de Outliers (Capping por IQR)</h3>

<p>
Se aplica el método del rango intercuartílico (IQR):
</p>

<pre><code>
Lower Bound = Q1 - 1.5 * IQR
Upper Bound = Q3 + 1.5 * IQR
</code></pre>

<p>
En lugar de eliminar registros, se aplica capping para preservar la estructura económica del dataset.
Se valida el impacto comparando:
</p>

<ul>
<li>Distribución antes y después</li>
<li>Desviación estándar</li>
<li>QQ-Plots</li>
<li>Estadísticos descriptivos</li>
</ul>

<hr>

<h3>4️⃣ Descomposición Temporal</h3>

<p>
Se realiza una descomposición estacional aditiva para identificar:
</p>

<ul>
<li>Componente observada</li>
<li>Tendencia</li>
<li>Estacionalidad trimestral</li>
<li>Residuos</li>
</ul>

<p>
Esto permite validar la existencia de patrones temporales estructurados.
</p>

<hr>

<h3>5️⃣ Autocorrelación</h3>

<p>
Se analiza la autocorrelación de la variable objetivo para justificar la creación de variables retardadas (lags).
Los resultados muestran persistencia temporal significativa.
</p>

<hr>

<h2>⚙ Ingeniería de Variables (Feature Engineering)</h2>

<h3>🎯 Variable Target</h3>

<pre><code>BalanceTurnoverNextThreeMonths</code></pre>

<h3>📌 Variables Exógenas</h3>

<ul>
<li>BalanceWorkforceLastThreeMonths</li>
<li>BalanceWorkforceNextThreeMonths</li>
<li>BalancePurchaseOrders</li>
<li>BalanceTurnoverLastThreeMonths</li>
<li>BalanceBusinessClimateLastMonths</li>
<li>BalanceEconomicClimateNextMonths</li>
<li>BalanceProfitabilityLastMonths</li>
</ul>

<hr>

<h3>⏳ Lags Temporales</h3>

<ul>
<li>Lag 1 trimestre</li>
<li>Lag 2 trimestres</li>
<li>Lag 4 trimestres (estacionalidad anual)</li>
</ul>

<p>
Permiten capturar persistencia económica y memoria temporal.
Se implementan con <code>shift()</code> para evitar data leakage.
</p>

<hr>

<h3>📈 Rolling Means</h3>

<ul>
<li>Media móvil 2 trimestres</li>
<li>Media móvil 4 trimestres</li>
</ul>

<p>
Capturan tendencia suavizada y reducen ruido.
Se aplican tras un desplazamiento temporal para mantener integridad predictiva.
</p>

<hr>

<h3>🏷 Target Encoding</h3>

<ul>
<li>Codificación por media del sector</li>
<li>Codificación por media de la región</li>
</ul>

<p>
Introduce información estructural económica en el modelo.
</p>

<hr>

<h2>🔀 Train / Test Split Temporal</h2>

<p>
Se realiza una división cronológica:
</p>

<ul>
<li>70% entrenamiento (pasado)</li>
<li>30% test (futuro)</li>
</ul>

<p>
Esto simula condiciones reales de forecasting y evita fuga de información.
</p>

<hr>

<h2>🤖 Preparación para Machine Learning</h2>

<p>
El dataset queda preparado para:
</p>

<ul>
<li>Random Forest</li>
<li>Gradient Boosting</li>
<li>XGBoost / LightGBM</li>
<li>Modelos lineales</li>
<li>Redes neuronales</li>
</ul>

<p>
Los datos se exportan para su uso en Azure Machine Learning.
</p>

<hr>

<h2>📊 Dashboard Interactivo</h2>

<p>
La aplicación interactiva está desarrollada con:
</p>

<ul>
<li>Streamlit</li>
<li>Plotly</li>
<li>Matplotlib</li>
<li>Seaborn</li>
</ul>

<p>
Permite:
</p>

<ul>
<li>Exploración dinámica de KPIs</li>
<li>Análisis visual sectorial y regional</li>
<li>Validación de transformaciones</li>
<li>Inspección de relaciones entre variables</li>
</ul>

<hr>

<h2>☁ Integración con Azure ML</h2>

<p>
El pipeline genera datasets estructurados listos para entrenamiento en entornos cloud.
Se mantiene coherencia temporal y consistencia de features.
</p>

<hr>

<h2>💡 Valor Añadido del Proyecto</h2>

<ul>
<li>Aplicación rigurosa de técnicas de análisis temporal</li>
<li>Correcta prevención de data leakage</li>
<li>Enfoque estructurado orientado a negocio</li>
<li>Preparación real para producción</li>
<li>Arquitectura modular escalable</li>
</ul>

<p>
Este proyecto demuestra capacidad para desarrollar soluciones analíticas completas, no únicamente visualizaciones.
</p>

<hr>

<h2>🛠 Tecnologías Utilizadas</h2>

<h3>Lenguaje y Procesamiento</h3>
<ul>
<li>Python</li>
<li>Pandas</li>
<li>NumPy</li>
</ul>

<h3>Visualización</h3>
<ul>
<li>Matplotlib</li>
<li>Seaborn</li>
<li>Plotly</li>
<li>Streamlit</li>
</ul>

<h3>Análisis Estadístico</h3>
<ul>
<li>SciPy</li>
<li>statsmodels</li>
</ul>

<h3>Machine Learning</h3>
<ul>
<li>scikit-learn</li>
<li>Azure Machine Learning</li>
</ul>

<h3>Control de Versiones</h3>
<ul>
<li>Git</li>
<li>GitHub</li>
</ul>

<hr>

<h2>👤 Perfil Profesional</h2>

<p>
Proyecto desarrollado por <strong>Dídac Mangut Soria</strong>, Analista de Datos con enfoque práctico en análisis económico, ingeniería de variables y preparación de modelos predictivos.
</p>

<hr>

<h2>📬 Contacto</h2>

<p>
Dídac Mangut Soria | +34611443771 | mangutdidac@gmail.com | https://www.linkedin.com/in/dídac-mangut-soria/
</p>
