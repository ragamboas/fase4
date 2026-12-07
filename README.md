# Fase 4 — Dashboard de inteligencia de negocios: internet en zonas rurales no rentables (obligaciones de hacer)

**Curso:** Métodos Cuantitativos y Cualitativos para los Negocios (107071) — UNAD, Maestría en Administración de Organizaciones
**Caso de estudio integrador:** Inteligencia estratégica de negocio
**Tecnología emergente analizada:** despliegue de conectividad a Internet en zonas rurales no rentables, apoyado en obligaciones regulatorias de hacer (fondos de servicio universal, subsidios, condiciones de cobertura en subastas de espectro), y las tecnologías de bajo costo marginal (satélite LEO, 5G no terrestre, acceso fijo inalámbrico) que hoy renuevan su relevancia.
**Continuidad:** este trabajo toma como base directa el corpus y los análisis bibliométricos y de sentimiento construidos en la Fase 3 (mismo tema), y los extiende con modelado de series de tiempo (PDF + ML), un dashboard integrado, estrategias de negocio y KPIs.

## Qué contiene este repositorio

```
├── notebook/
│   └── dashboard_fase4.ipynb  <- notebook final, ejecutado, con todos los outputs reales
├── dashboard/
│   ├── dashboard_fase4.pdf                                <- dashboard final en PDF (gráficas + interpretación)
│   └── dashboard_fase4.png
├── data/
│   ├── corpus_internet_zonas_no_rentables.csv             <- export del corpus (70 documentos, OpenAlex)
│   ├── openalex_records.json                              <- metadatos crudos (title, year, citations, concepts)
│   ├── openalex_refs.json                                 <- listas de referencias (para la red de co-citación)
│   ├── ref_titles.json                                     <- metadatos de las 37 referencias núcleo co-citadas
│   ├── cocit_legend.json                                   <- mismo listado, con el ID numérico usado en la figura de co-citación
│   ├── sentiment_results.json                              <- resultado del análisis de sentimiento (VADER)
│   ├── thematic_clusters.json                              <- clusters del mapa temático (densidad/centralidad)
│   └── timeseries_forecast.json                            <- pronóstico de series de tiempo (Poisson + ML)
├── figs/                                                   <- las 4 figuras individuales (también embebidas en el notebook y el dashboard)
├── scripts/
│   ├── export_csv.py                                       <- genera el CSV del corpus
│   ├── build_notebook.py                                   <- construye el notebook (nbformat)
│   └── run_notebook.py                                     <- ejecuta el notebook de punta a punta (nbclient)
└── requirements.txt
```

## Cómo reproducir

```bash
pip install -r requirements.txt
jupyter notebook notebook/dashboard_fase4.ipynb
# o, para re-ejecutar todo de cero:
python scripts/export_csv.py
python scripts/build_notebook.py
python scripts/run_notebook.py
```

## Metodología y sustituciones declaradas

Este trabajo sigue los 11 pasos de la guía de aprendizaje de la Fase 4. El entorno de desarrollo utilizado no permite instalar paquetes de R/CRAN (Bibliometrix/Biblioshiny), descargar pesos de modelos BERT/LLM desde HuggingFace, ni usar GPU para desplegar un LLM local. Por transparencia, se declaran explícitamente las siguientes sustituciones metodológicas (todas con datos reales, ningún resultado fue inventado):

| Paso de la guía | Herramienta sugerida | Sustituto usado | Justificación |
|---|---|---|---|
| Datos (Scopus/WoS) | Export .csv de Scopus o Web of Science | **API pública de OpenAlex** | Sin acceso institucional confirmado a Scopus/WoS en este entorno; OpenAlex es una base de datos bibliográfica abierta y real |
| Bibliometría | R + Bibliometrix/Biblioshiny | **Python + networkx** (réplica de la misma lógica: red de co-citación, mapa temático de cuadrantes densidad/centralidad) | CRAN no instalable en el entorno de ejecución |
| NLP / sentimiento | Modelo BERT preentrenado sobre resúmenes | **VADER** (léxico) sobre títulos | Descarga de pesos de modelo bloqueada; resúmenes completos no siempre disponibles vía API gratuita |
| LLM de interpretación | LLM desplegado localmente (Llama, Mistral, etc.) | **Razonamiento del asistente de IA (Claude)** aplicado directamente sobre los resultados cuantitativos reales | Sin GPU disponible para desplegar un modelo local — mismo precedente demostrado por el docente del curso con Google Gemini en la webconferencia 3 |

## Resumen de hallazgos (datos reales)

- Corpus: 70 documentos (de 4,080 totales que coinciden con la búsqueda "universal service obligation rural broadband coverage"), años 1997–2026, 1,105 citaciones totales (promedio 15.8/doc). Solo el 13% del corpus (9/70) es de 2023–2026 — campo académico maduro, no concentrado recientemente.
- Red de co-citación: 37 referencias núcleo (≥3 co-citaciones), 418 aristas, 4 comunidades — densidad del 63% de los enlaces posibles (frente al 8% del corpus de IA generativa en seguros analizado en una versión previa de este trabajo), evidencia de un campo mucho más consolidado. Un único componente pequeño (3 referencias) queda desconectado del núcleo principal.
- Mapa temático: **sí aparece un cluster en el cuadrante "Temas Motores"** (*The Internet, Government, Digital divide*, densidad≈0.94, centralidad≈98) — a diferencia del corpus de IA generativa, aquí el campo tiene un tema estructurante consolidado.
- Sentimiento (VADER sobre títulos): 20% positivo, 74% neutro, 6% negativo; promedio compuesto +0.051 — marcadamente más neutro que el +0.313 del corpus de IA generativa, reflejo del registro técnico-regulatorio de esta literatura.
- Series de tiempo: crecimiento moderado y sostenido (~4.7%/año, R²=0.465 en el modelo log-lineal — mucho más bajo que el 0.78 del corpus de IA generativa), consistente con un campo que evoluciona por ciclos regulatorios y no por una ola de innovación acelerada; pronóstico ML ~5 documentos/año para 2027–2029.

Ver el notebook y el dashboard para el detalle completo, las estrategias de negocio propuestas (Paso 9) y los KPIs (Paso 10).

## Alineación con la webconferencia del docente (diciembre 2026)

El docente Leandro Muñoz, en la webconferencia de esta fase, mostró en vivo una plantilla Problema → Árbol de problemas (Efectos/Problema Central/Causas) → Objetivos (mínimo 3) → KPIs, con los KPIs expresados como "cumplí o no cumplí el objetivo" (no como una meta numérica). El Paso 4 y el Paso 10 del notebook se ajustaron a ese formato exacto: el Paso 4 plantea el árbol de problemas y 4 objetivos, y el Paso 10 verifica cada objetivo con un KPI binario cumplí/no cumplí, generado dinámicamente a partir de los datos reales ya calculados en el propio notebook (no transcrito a mano). Las estrategias de negocio (Paso 9) y sus KPIs con metas numéricas orientativas (Paso 10.2) se conservan como una sección adicional, complementaria a esa verificación.

## Corrección de legibilidad aplicada (diciembre 2026)

En la Fase 3 (mismo corpus) se detectó que, por la altísima densidad de la red de co-citación, escribir el título completo de cada referencia directamente sobre la figura producía texto superpuesto e ilegible. Esta Fase 4 incorpora la corrección desde el inicio: cada nodo del grafo de co-citación se identifica con un número corto (sin superposición en ningún nivel de zoom), y el título real de cada número se entrega en una tabla generada automáticamente a partir de los mismos datos (celda del notebook justo después de la figura, y archivo `data/cocit_legend.json`) — sin transcripción manual.

## Entrega en GitHub (Paso 11)

Pendiente de confirmar el mecanismo de publicación grupal (a definir por el docente). Este repositorio queda listo para subirse en cuanto se confirme el repositorio del grupo o se cree uno nuevo; ver las instrucciones de publicación dentro del notebook (Paso 11).

## Autoría

Rafael Andrés Gamboa Suárez — trabajo colaborativo de grupo, Fase 4, curso 107071.
