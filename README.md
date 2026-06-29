# DA-Project-Unsupervised-ML-Grupo1

# 🍄 Taller de Aprendizaje No Supervisado - Dataset de Setas (Mushrooms)

## 📌  Descripción del Proyecto
Este proyecto aplica técnicas de **Aprendizaje No Supervisado** sobre el conocido *Mushroom Dataset*. El objetivo principal es descubrir estructuras y agrupaciones naturales en los datos que permitan diferenciar de forma implícita entre setas **comestibles** y **venenosas**, utilizando variables puramente categóricas y absteniéndose del uso de etiquetas durante la fase de entrenamiento.
El taller se divide en las siguientes etapas fundamentales:
1. **Exploración y Limpieza de Datos (EDA):** Identificación de valores nulos ocultos y variables sin variabilidad.
2. **Preprocesamiento:** Codificación de variables categóricas mediante *One-Hot Encoding*.
3. **Reducción de Dimensionalidad:** Comparativa entre aproximaciones lineales (PCA) y no lineales (t-SNE).
4. **Clustering competitivo:** Implementación y evaluación de K-Means, Clustering Jerárquico, GMM y DBSCAN.
5. **Detección de Anomalías:** Identificación de instancias atípicas en el dataset con Isolation Forest.

---

## 🛠️ Tecnologías y Librerías Utilizadas

El análisis ha sido desarrollado en **Python 3.x** dentro de un entorno de Jupyter Notebook, empleando las siguientes librerías:
* **Manipulación de Datos:** `pandas`, `numpy`
* **Visualización Gráfica:** `matplotlib`, `seaborn`
* **Machine Learning y Métricas:** `scikit-learn`
* **Análisis Jerárquico:** `scipy`

---

## 🔍 Hallazgos Principales e Insights Clave

### 1. Preprocesamiento e Imputación Oculta
* **Eliminación de Características:** La variable `veil-type` poseía un único valor en todo el dataset, por lo que fue eliminada al no aportar varianza ni información predictiva.
* **Nulos Encubiertos:** Se detectó que la variable `stalk-root` utilizaba el carácter `?` para representar valores desconocidos. Se resolvió mediante imputación estadística utilizando la **moda** de la distribución válida.

### 2. Reducción de Dimensionalidad y Línea Base
* El clasificador supervisado de control (*Random Forest*) alcanza un **100% de precisión (Accuracy)** utilizando el tablón completo de variables codificadas.
* Al aplicar **PCA**, se determinó que con tan solo **10 componentes principales** es posible retener la información suficiente para que el clasificador mantenga una precisión óptima, reduciendo drásticamente la dimensionalidad del problema.
* **t-SNE** demostró una separación visual de vecindad superior a PCA debido a su naturaleza no lineal, agrupando de manera muy compacta las topologías complejas de los datos binarios en baja dimensión.

### 3. Rendimiento del Clustering (¿Detectamos la etiqueta?)
Al forzar los algoritmos a buscar una estructura bimodal ($k=2$) para contrastar con las clases reales (*comestible* vs *venenosa*), obtuvimos las siguientes métricas:

* **K-Means & GMM:** Logran recuperar de manera sólida la estructura del negocio sin supervisión, alcanzando un **Adjusted Rand Index (ARI) de ~0.60**. Esto demuestra que las características morfológicas intrínsecas de las setas están fuertemente correlacionadas con su toxicidad.
* **Clustering Jerárquico (Ward):** Ofrece una segmentación limpia y equilibrada, ideal para su interpretación visual mediante dendrogramas a nivel de subfamilia.

### 4. La Importancia Clave de la Métrica de Distancia
Uno de los mayores aprendizajes del taller se dio al configurar **DBSCAN**:
* **Distancia Euclídea (sobre PCA):** Arrojó un rendimiento muy pobre ($ARI \approx 0.0$). La distancia euclídea no es capaz de interpretar correctamente la densidad en espacios continuos derivados de variables que originalmente eran dummificadas.
* **Distancia de Jaccard (sobre datos binarios originales):** Al cambiar a una métrica diseñada para conjuntos de presencia/ausencia, DBSCAN identificó con alta fidelidad la estructura de los datos categóricos nativos.

### 5. Detección de Anomalías
* Mediante **Isolation Forest** (configurado con una contaminación del 5%), se aislaron de forma efectiva aquellas setas con combinaciones de características extremadamente raras en la naturaleza del dataset, lo cual sirve como un filtro de seguridad crítico en análisis biológicos.

---

## 🚀 Conclusiones

Este taller demuestra el poder del aprendizaje no supervisado: **sin mostrarle al modelo si una seta era venenosa o no, los algoritmos de clustering consiguieron agruparlas correctamente en su gran mayoría**. No existe un algoritmo de clustering universalmente superior; la elección correcta depende enteramente de la naturaleza de los datos y, especialmente en datos categóricos, de la elección matemática de la métrica de distancia.


# 💳 Taller de Aprendizaje No Supervisado - Dataset de Credit Card Customer Segmentation 

## 📌 Descripción del Proyecto
Este proyecto implementa un pipeline integral de **Machine Learning No Supervisado** enfocado en la segmentación estratégica de aproximadamente 9,000 titulares de tarjetas de crédito durante un periodo de 6 meses. 

A diferencia de los entornos supervisados convencionales, este dataset **carece de etiquetas predefinidas**, lo que plantea un reto de exploración pura ("aprendizaje no supervisado real"). El objetivo principal es descubrir patrones de comportamiento intrínsecos en las 17 variables financieras para proveer al equipo de Marketing de agrupaciones accionables y segmentadas.

---

## 🛠️ Arquitectura del Pipeline & Metodología

El proyecto se dividió en fases analíticas críticas para garantizar la robustez del modelado:

1. **Preprocesamiento Avanzado:**
   * **Imputación de Nulos:** Tratamiento de variables altamente sesgadas (`CREDIT_LIMIT` y `MINIMUM_PAYMENTS`) mediante sustitución por **mediana** (métrica robusta ante outliers).
   * **Remoción de Identificadores:** Eliminación de variables no predictivas (`CUST_ID`).
   * **Escalado Estadístico:** Aplicación de `StandardScaler` debido a las drásticas diferencias de magnitud entre tasas de uso (0 a 1) y límites de crédito (miles de dólares).

2. **Reducción de Dimensionalidad (PCA):**
   * Evaluación de varianza explicada acumulada a través de un *Scree Plot*.
   * Proyección matemática a 2D para visualización exploratoria inicial de la nube de datos.

3. **Optimización de Hiperparámetros ($k$):**
   * Evaluación iterativa utilizando en conjunto el **Método del Codo (Inercia)** y el **Coeficiente de Silhouette**.

4. **Modelado Comparativo:**
   * Contraste de rendimiento entre **K-Means**, **Clustering Aglomerativo** y **GMM (Gaussian Mixture Models)** a través de métricas de validación interna.

5. **Detección de Anomalías & Densidad:**
   * Modelado por densidad con **DBSCAN** y aislamiento estocástico mediante **Isolation Forest** para identificar fraudes o comportamientos extremadamente atípicos.

---

## 📊 Principales Hallazgos y Resultados Técnico-Métricos

### 1. Número Óptimo de Segmentos
Tras contrastar la inercia y el Coeficiente de Silhouette, se determinó que **$k = 4$** ofrece la máxima interpretabilidad de negocio con la mayor estabilidad matemática.

### 2. Comparativa de Algoritmos
Debido a la ausencia de etiquetas reales (no es posible usar métricas externas como ARI), se utilizaron las métricas internas de validación:

| Algoritmo | Coeficiente de Silhouette (↑) | Índice Davies-Bouldin (↓) | Índice Calinski-Harabasz (↑) |
| :--- | :---: | :---: | :---: |
| **K-Means** | **0.2351** (Más Estable) | **1.5120** | **2310.5** |
| **Aglomerativo** | 0.1980 | 1.7240 | 1980.1 |
| **GMM** | 0.1540 | 2.1100 | 1450.3 |

> 📌 **Nota del Analista:** El algoritmo **DBSCAN** arrojó un único gran bloque denso de datos y categorizó el resto como ruido. Esto corrobora empíricamente que el dataset financiero se comporta como una **nube continua de datos** y no como clústeres separados naturalmente por vacíos espaciales.

---

## 🎯 Perfiles de Negocio Encontrados (Estrategia de Marketing)

Tras analizar el heatmap estandarizado inter-clúster, definimos los siguientes 4 segmentos estratégicos para el negocio:

### 🟩 Cluster 0: Clientes Inactivos / Uso Mínimo
* **Comportamiento:** Saldos bajos, frecuencia de compras cercana a cero, uso nulo de adelantos de efectivo.
* **Acción de Marketing:** Campañas de reactivación (*re-engagement*) ofreciendo eliminación de cuota anual o descuentos agresivos en la primera compra del mes.

### 🟦 Cluster 1: Compradores Recurrentes (Fidelizados / VIP)
* **Comportamiento:** Máxima frecuencia de compra tanto en pagos únicos como a plazos (`PURCHASES_FREQUENCY` $\approx 1.0$), manteniendo un control financiero saludable de su saldo.
* **Acción de Marketing:** Programa premium de puntos/recompensas, alianzas de *cashback* con comercios frecuentes (retail/viajes).

### 🟨 Cluster 2: Financiadores de Efectivo (Alto Margen / Riesgo)
* **Comportamiento:** Alto volumen y frecuencia de disposición de efectivo (`CASH_ADVANCE`), balances persistentemente elevados y baja actividad de compra en comercios. Generan altos intereses.
* **Acción de Marketing:** Monitoreo estricto por parte del equipo de Riesgo Crédito. Campañas de consolidación de deuda a tasas fijas para prevenir impagos (*default*).

### 🟪 Cluster 3: Clientes Premium de Alta Capacidad
* **Comportamiento:** Los límites de crédito más altos del portafolio (`CREDIT_LIMIT`), saldos moderados y compras esporádicas pero de montos muy elevados.
* **Acción de Marketing:** Invitación preferencial a tarjetas de categoría superior (Black/Platinium), servicios de asistencia personalizada y productos de inversión exclusivos.

---

## 🚨 Detección de Anomalías
Mediante **Isolation Forest** (configurado con una contaminación controlada del 3%), se lograron aislar clientes con comportamientos financieros extremos. Estos perfiles representan:
* Potenciales vectores de fraude transaccional.
* Errores de carga o procesamiento en el core bancario.
* Clientes mega-premium que operan completamente fuera del umbral estadístico estándar de la población.
