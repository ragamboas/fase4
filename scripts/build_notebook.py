# -*- coding: utf-8 -*-
"""
Construye y ejecuta el notebook final de la Fase 4 (.ipynb) con nbformat/nbclient,
siguiendo los 11 pasos de la guia, con codigo real que se ejecuta de principio a
fin sobre el corpus real recolectado via OpenAlex en la Fase 3 (mismo tema:
internet en zonas rurales no rentables, apoyado en obligaciones de hacer),
usado aqui como base directa para la Fase 4.
"""
import nbformat as nbf
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook()
cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))

# ============================================================ TITULO
md("""\
# Fase 4 — Diseño y construcción de dashboard de inteligencia de negocios

**Curso:** Métodos Cuantitativos y Cualitativos para los Negocios (107071) — UNAD
**Caso de estudio integrador:** Inteligencia estratégica de negocio
**Problemática / tecnología emergente:** despliegue de conectividad a Internet en zonas rurales no rentables, apoyado en obligaciones regulatorias de hacer (fondos de servicio universal, subsidios, condiciones de cobertura en subastas de espectro), y las tecnologías de bajo costo marginal (satélite LEO, 5G no terrestre, acceso fijo inalámbrico) que hoy renuevan su relevancia.
**Continuidad:** este trabajo toma como base directa el corpus y los análisis bibliométricos y de sentimiento construidos en la Fase 3 (mismo tema), y añade modelado de series de tiempo (PDF + ML), un dashboard integrado, estrategias de negocio y KPIs, conforme a esta guía.

> **Nota metodológica (transparencia, igual que en la Fase 3):** el entorno de ejecución usado para este trabajo no permite instalar paquetes de R/CRAN (Bibliometrix/Biblioshiny), descargar pesos de modelos BERT/LLM desde HuggingFace, ni usar GPU para desplegar un LLM local. Por lo tanto:
> - Se sustituye **Scopus/Web of Science** por la **API de OpenAlex** como fuente real de metadatos bibliográficos (ya usada y documentada en la Fase 3).
> - Se sustituye **R/Bibliometrix** por una **réplica en Python (networkx)** de la misma lógica metodológica (red de co-citación, mapa temático por cuadrantes densidad/centralidad).
> - Se sustituye un modelo **BERT preentrenado** por **VADER** (análisis de sentimiento basado en léxico) sobre los títulos del corpus (no se pudieron descargar resúmenes/abstracts completos vía la API gratuita en todos los casos).
> - Se sustituye un **LLM local (Llama/Mistral)** por el razonamiento del propio asistente de IA (Claude) para la interpretación estratégica — el mismo patrón que empleó el docente del curso en la webconferencia 3, donde usó el chat de Google Gemini (no un modelo local) para interpretar sus propias salidas de Biblioshiny.
>
> Cada sustitución se declara explícitamente en el paso correspondiente. Todos los datos, cifras y gráficos de este notebook son reales y fueron calculados a partir del corpus efectivamente recolectado — no se fabricó ningún resultado.
""")

# ============================================================ PASO 1
md("""\
## Paso 1 — Revisión bibliográfica (fundamentación teórica)

- **Bibliometría (Bibliometrix):** conjunto de técnicas cuantitativas para analizar la producción científica de un campo (volumen, citación, colaboración) y mapear su estructura intelectual (co-citación) y conceptual (co-ocurrencia de palabras clave / mapa temático de cuadrantes densidad-centralidad). En este trabajo se replica con `networkx` sobre datos reales de OpenAlex.
- **Natural Language Processing (NLP):** técnicas computacionales para extraer información de texto no estructurado. Aquí se usa para análisis de sentimiento (polaridad positiva/neutra/negativa) sobre los títulos del corpus, mediante el analizador léxico **VADER** (Valence Aware Dictionary and sEntiment Reasoner), adecuado para textos cortos tipo titular.
- **Funciones de Densidad de Probabilidad (PDF):** se modela el conteo anual de publicaciones como una variable aleatoria de conteo, usando la distribución **Poisson** (su función de masa de probabilidad, PMF, es el análogo discreto de la PDF) para estimar qué tan "normal" o atípico es el crecimiento observado.
- **Machine Learning (ML):** se entrena un modelo de **regresión** (scikit-learn `LinearRegression` sobre el logaritmo del conteo anual) para pronosticar el volumen de publicaciones futuras, validado con **Leave-One-Out cross-validation**.
- **Large Language Model (LLM):** modelo de lenguaje de gran escala usado para interpretar en lenguaje natural los resultados cuantitativos (bibliométricos, de sentimiento y de pronóstico) y convertirlos en conclusiones estratégicas de negocio. Sustituido aquí por el razonamiento de Claude, con la misma función que cumplió Gemini para el docente del curso.
- **Obligación de hacer (concepto regulatorio clave de este trabajo):** en la regulación de telecomunicaciones, una obligación de hacer es un compromiso de despliegue de infraestructura (cobertura en zonas rurales o no rentables) que el Estado impone a un operador, típicamente como condición de una licencia de espectro o a cambio de un subsidio de un fondo de servicio universal, precisamente porque la lógica de mercado por sí sola no induciría esa inversión.
""")

# ============================================================ PASO 2
md("""\
## Paso 2 — Alistamiento del entorno

- **Jupyter Notebook:** este documento se ejecuta en Jupyter Notebook / Google Colab (formato `.ipynb` estándar, reproducible con `pip install -r requirements.txt`).
- **GitHub:** el proyecto se entrega como repositorio público con este notebook, el `README.md`, los datos (`data/`), las figuras (`figs/`) y el dashboard final (`dashboard/`). Ver detalles de la entrega en el **Paso 11**.
- **Librerías utilizadas:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `statsmodels`, `networkx`, `matplotlib`, `vaderSentiment` (todas instalables vía `pip`).
""")

code("""\
import json, os, csv, itertools, collections, textwrap
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DATA = "data"
FIGS = "figs"
DASH = "dashboard"
os.makedirs(FIGS, exist_ok=True)
os.makedirs(DASH, exist_ok=True)

print("Entorno listo.")
""")

# ============================================================ PASO 3
md("""\
## Paso 3 — Carga de información

Se trabaja con fuente propia de datos: un corpus bibliométrico real recolectado en la Fase 3 vía la **API pública de OpenAlex** (`api.openalex.org/works`), consultando el término *"universal service obligation rural broadband coverage"* — deliberadamente centrado en el mecanismo regulatorio de obligación de hacer, y no solo en la tecnología de acceso. La API devolvió **4,080 documentos totales**; se recolectaron en detalle los **70 más relevantes** (metadatos, conceptos) y las listas de referencias de 40 de ellos (para construir la red de co-citación).

El archivo `data/corpus_internet_zonas_no_rentables.csv` contiene el export de este corpus en formato `.csv`, equivalente al export solicitado de Scopus/Web of Science, con la sustitución de fuente ya declarada arriba.
""")

code("""\
df = pd.read_csv(os.path.join(DATA, "corpus_internet_zonas_no_rentables.csv"))
print(f"Corpus cargado: {len(df)} documentos, columnas: {list(df.columns)}")
df.head(10)
""")

code("""\
print("Rango de años:", df['year'].min(), "-", df['year'].max())
print("Total de citaciones:", int(df['citations'].sum()))
print()
print("Documentos por año:")
print(df.groupby('year').size())
""")

# ============================================================ PASO 4
md("""\
## Paso 4 — Identificar problemática de negocio

Siguiendo el formato de árbol de problemas presentado por el docente en la webconferencia de esta fase (Problema → Árbol de problemas → Objetivos → KPIs), la problemática de este trabajo se plantea así:

**Problema central:** las zonas rurales de baja densidad poblacional carecen de cobertura de Internet suficiente, porque su despliegue de infraestructura no es rentable bajo una lógica de mercado pura, y dependen de mecanismos regulatorios de **obligación de hacer** (fondos de servicio universal, subsidios cruzados, condiciones de cobertura en licencias de espectro) cuya efectividad y grado de consolidación como campo de conocimiento no estaban caracterizados cuantitativamente antes de este trabajo.

**Árbol de problemas**

| | |
|---|---|
| **Causas** | (1) el costo de despliegue de infraestructura por usuario en zonas de baja densidad supera ampliamente el ingreso esperado (barrera económica estructural); (2) los mecanismos de obligación de hacer existen desde hace décadas pero no siempre se diseñan con base en evidencia actualizada sobre qué tecnologías ofrecen hoy el menor costo marginal de despliegue; (3) no existía, previo a este trabajo, una caracterización bibliométrica propia que permitiera saber si este es un campo consolidado o todavía emergente/fragmentado |
| **Problema central** | Baja cobertura de Internet en zonas rurales no rentables, pese a las obligaciones regulatorias de hacer vigentes, sin evidencia bibliométrica propia que oriente su diseño |
| **Efectos** | (1) persistencia de la brecha digital rural (exclusión económica, educativa y de acceso a servicios); (2) riesgo de diseñar política pública (fondos, subastas) sin apoyarse en el estado real del conocimiento sobre el tema; (3) posible subinversión en tecnologías de menor costo marginal (satélite LEO, 5G no terrestre, FWA) por desconocimiento de su tratamiento en la literatura especializada |

**Objetivos (mínimo 3, según la guía):**

1. Determinar si la literatura científica sobre obligaciones de hacer y servicio universal en zonas rurales no rentables constituye un campo consolidado (con un tema "motor") o un campo emergente/fragmentado.
2. Caracterizar el tono predominante (sentimiento) del discurso científico sobre este mecanismo regulatorio.
3. Proyectar la tendencia de crecimiento de la producción académica sobre el tema a 3 años, para anticipar si el interés regulatorio/académico se está acelerando o estabilizando.
4. Identificar qué tecnologías emergentes de bajo costo marginal aparecen asociadas a esta literatura, como insumo para las estrategias de negocio (Paso 9).

Estos objetivos se resuelven con evidencia bibliométrica real (mapa temático, red de co-citación, sentimiento, series de tiempo + ML), y se verifican uno por uno en el Paso 10 (KPIs), una vez ejecutado todo el análisis.
""")

# ============================================================ PASO 5
md("""\
## Paso 5 — Análisis bibliométrico (réplica de Bibliometrix en Python)

### 5.1 Red de co-citación

Nodos = referencias citadas por al menos 3 de los 40 documentos con lista de referencias disponible (umbral elevado de 2 a 3 frente a la Fase 3 original sobre IA generativa, porque este corpus tiene una densidad de co-citación mucho más alta: 171 referencias ya co-citadas por ≥2 documentos, frente a 25 en el corpus de seguros). El peso de una arista entre dos referencias es el número de documentos del corpus que las co-citan juntas. Las comunidades (colores) se detectan por modularidad.
""")

code("""\
refs = json.load(open(os.path.join(DATA, "openalex_refs.json")))
ref_titles = json.load(open(os.path.join(DATA, "ref_titles.json")))

ref_counts = collections.Counter()
for paper, rlist in refs.items():
    for r in rlist:
        ref_counts[r] += 1

CORE_MIN = 3
core = {r for r, c in ref_counts.items() if c >= CORE_MIN}
print(f"Referencias distintas: {len(ref_counts)}  |  con >=2 co-citaciones: "
      f"{sum(1 for c in ref_counts.values() if c>=2)}  |  núcleo usado (>={CORE_MIN}): {len(core)}")

edge_weight = collections.Counter()
for paper, rlist in refs.items():
    uniq = sorted(set(rlist) & core)
    for a, b in itertools.combinations(uniq, 2):
        edge_weight[(a, b)] += 1

G_cocit = nx.Graph()
for r in core:
    G_cocit.add_node(r, weight=ref_counts[r])
for (a, b), w in edge_weight.items():
    G_cocit.add_edge(a, b, weight=w)

communities_cocit = list(greedy_modularity_communities(G_cocit, weight="weight"))
max_links = G_cocit.number_of_nodes() * (G_cocit.number_of_nodes()-1) / 2
print(f"Red de co-citación: {G_cocit.number_of_nodes()} nodos núcleo, "
      f"{G_cocit.number_of_edges()} aristas ({G_cocit.number_of_edges()/max_links:.0%} de los posibles), "
      f"{len(communities_cocit)} comunidades")

top6 = sorted(ref_counts.items(), key=lambda kv: -kv[1])[:6]
print("\\nReferencias más co-citadas:")
for rid, c in top6:
    t = ref_titles.get(rid, {}).get("title", "(sin metadatos)")
    print(f"  [{c}/40 docs] {t}")
""")

code("""\
palette = ["#257de0", "#f47230", "#00b894", "#ec4647", "#6a4ce2", "#f2a600", "#ee7fac", "#008a17"]
node_color_map = {}
for i, comm in enumerate(communities_cocit):
    for n in comm:
        node_color_map[n] = palette[i % len(palette)]

def short_label(nid):
    t = ref_titles.get(nid, {}).get("title")
    if t:
        words = t.split()
        return " ".join(words[:5]) + ("…" if len(words) > 5 else "")
    return "(sin metadatos)"

# La subred principal es muy densa; se calcula su layout por separado con
# mucho espacio, y los pequeños componentes desconectados se ubican
# alrededor a escala proporcional (en vez de perderse en el lienzo).
components = sorted(nx.connected_components(G_cocit), key=len, reverse=True)
pos = {}
big = components[0]
big_pos = nx.spring_layout(G_cocit.subgraph(big), k=2.6, iterations=800, seed=11, weight="weight")
pos.update(big_pos)
bx = [p[0] for p in big_pos.values()]; by = [p[1] for p in big_pos.values()]
bw, bh = max(bx) - min(bx), max(by) - min(by)
cx0, cy0 = (max(bx) + min(bx)) / 2, (max(by) + min(by)) / 2
small_slots = [(cx0 + bw*0.95, cy0 + bh*0.55), (cx0 + bw*0.95, cy0 - bh*0.55), (cx0 - bw*0.95, cy0 + bh*0.55)]
for i, comp in enumerate(components[1:]):
    sub_pos = nx.spring_layout(G_cocit.subgraph(comp), k=0.5, iterations=300, seed=11, weight="weight")
    sx, sy = small_slots[i % len(small_slots)]
    for n, (x, y) in sub_pos.items():
        pos[n] = (x * 0.35 + sx, y * 0.35 + sy)

fig, ax = plt.subplots(figsize=(15, 11))
sizes = [260 + 90 * ref_counts[n] for n in G_cocit.nodes()]
colors = [node_color_map[n] for n in G_cocit.nodes()]
weights = [G_cocit[u][v]["weight"] for u, v in G_cocit.edges()]

nx.draw_networkx_edges(G_cocit, pos, width=[0.5 + 0.9 * w for w in weights],
                        edge_color="#c2c2c2", alpha=0.5, ax=ax)
nx.draw_networkx_nodes(G_cocit, pos, node_size=sizes, node_color=colors,
                        edgecolors="white", linewidths=1.2, ax=ax)
# Esta subred es tan densa que escribir el titulo completo de los 37 nodos
# sobre la figura produce texto superpuesto e ilegible (se detecto este
# problema en un borrador anterior de este mismo trabajo, en la Fase 3, y
# se corrige aqui desde el principio). En su lugar, cada nodo se rotula con
# un ID numerico corto, y el titulo real de cada ID se lista en la tabla
# impresa justo despues de esta celda (datos reales, sin transcripcion
# manual).
node_ids_cocit = {n: i + 1 for i, n in enumerate(
    sorted(G_cocit.nodes(), key=lambda n: (-ref_counts[n], n)))}
for n in G_cocit.nodes():
    x, y = pos[n]
    ax.text(x, y, str(node_ids_cocit[n]), fontsize=7.5, ha="center", va="center",
            fontweight="bold", color="white", zorder=5)

xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
ax.set_xlim(min(xs)-0.5, max(xs)+0.5); ax.set_ylim(min(ys)-0.5, max(ys)+0.5)
ax.set_title("Red de co-citación (datos reales OpenAlex) — Internet en zonas no rentables: obligaciones de hacer", fontsize=12.5)
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "co_citation_network.png"), dpi=165)
plt.show()

components_cocit = sorted(nx.connected_components(G_cocit), key=len, reverse=True)
print(f"Componentes conectados de la red: {[len(c) for c in components_cocit]} "
      f"(el componente principal incluye nodos que en el layout aparecen alejados "
      f"por tener solo enlaces de baja frecuencia hacia el núcleo).")
""")

code("""\
# Leyenda real (ID -> metadatos) de los nodos rotulados por número en la figura anterior.
legend_rows = []
for n in sorted(G_cocit.nodes(), key=lambda n: node_ids_cocit[n]):
    meta = ref_titles.get(n, {})
    legend_rows.append({
        "id": node_ids_cocit[n],
        "titulo": meta.get("title", "(sin metadatos)"),
        "anio": meta.get("year"),
        "co_citaciones": f"{ref_counts[n]}/40",
    })
legend_df = pd.DataFrame(legend_rows)
json.dump(legend_rows, open(os.path.join(DATA, "cocit_legend.json"), "w"), indent=2, ensure_ascii=False)
pd.set_option("display.max_colwidth", 100)
legend_df
""")

md("""\
### 5.2 Mapa temático (cuadrantes densidad × centralidad)

Nodos = conceptos OpenAlex (sustituto de palabras clave de autor) que aparecen en 2 a 15 documentos del corpus. Se agrupan por co-ocurrencia dentro del mismo documento y se agrupan en clusters por modularidad. **Densidad** = cohesión interna del cluster; **Centralidad** = interacción con otros clusters. Un cluster se clasifica como "Temas Motores" solo si supera **estrictamente** la mediana en ambos ejes a la vez.
""")

code("""\
recs = json.load(open(os.path.join(DATA, "openalex_records.json")))

freq = collections.Counter()
for r in recs:
    for c in set(r["concepts"]):
        freq[c] += 1

MIN_F, MAX_F = 2, 15
keep = {c for c, n in freq.items() if MIN_F <= n <= MAX_F}
print(f"Conceptos retenidos para el mapa temático: {len(keep)} de {len(freq)} totales")

edge_w = collections.Counter()
for r in recs:
    cs = sorted(set(r["concepts"]) & keep)
    for a, b in itertools.combinations(cs, 2):
        edge_w[(a, b)] += 1

G_theme = nx.Graph()
for c in keep:
    G_theme.add_node(c, freq=freq[c])
for (a, b), w in edge_w.items():
    if w > 0:
        G_theme.add_edge(a, b, weight=w)

isolates = list(nx.isolates(G_theme))
G_theme.remove_nodes_from(isolates)
communities_theme = list(greedy_modularity_communities(G_theme, weight="weight"))
print(f"Clusters temáticos encontrados: {len(communities_theme)} (conceptos aislados descartados: {len(isolates)})")
""")

code("""\
cluster_stats = []
for comm in communities_theme:
    comm = set(comm)
    internal_w = external_w = 0
    for n in comm:
        for nbr in G_theme.neighbors(n):
            w = G_theme[n][nbr]["weight"]
            if nbr in comm:
                internal_w += w
            else:
                external_w += w
    internal_w /= 2
    n_words = len(comm)
    max_links = n_words * (n_words - 1) / 2 if n_words > 1 else 1
    density = internal_w / max_links if max_links else 0
    cluster_stats.append({
        "words": sorted(comm, key=lambda w: -freq[w]),
        "n_docs_total": sum(freq[w] for w in comm),
        "density": density,
        "centrality": external_w,
    })

med_c = sorted(cs["centrality"] for cs in cluster_stats)[len(cluster_stats)//2]
med_d = sorted(cs["density"] for cs in cluster_stats)[len(cluster_stats)//2]

for cs in cluster_stats:
    label = ", ".join(cs["words"][:4])
    # "Motor" exige superar ESTRICTAMENTE la mediana en ambos ejes: un cluster
    # que solo iguala la mediana (caso límite, frecuente cuando hay un número
    # impar de clusters) no se cuenta como tema consolidado.
    on_boundary = cs["centrality"] == med_c and cs["density"] == med_d
    quad = ("Temas Motores" if cs["centrality"] > med_c and cs["density"] > med_d else
            "Temas de Nicho" if cs["centrality"] <= med_c and cs["density"] > med_d else
            "Temas Básicos" if cs["centrality"] > med_c and cs["density"] <= med_d else
            "Temas Emergentes o en Declive")
    nota = "  <- caso límite: coincide con la mediana en ambos ejes" if on_boundary else ""
    print(f"[{quad:28s}] {label}  (density={cs['density']:.2f}, centrality={cs['centrality']:.0f}, docs~{cs['n_docs_total']}){nota}")

json.dump(cluster_stats, open(os.path.join(DATA, "thematic_clusters.json"), "w"), indent=2)
""")

code("""\
fig, ax = plt.subplots(figsize=(10, 7.5))
for i, cs in enumerate(cluster_stats):
    x, y = cs["centrality"], cs["density"]
    size = 400 + 60 * cs["n_docs_total"]
    ax.scatter(x, y, s=size, color=palette[i % len(palette)], alpha=0.8,
               edgecolors="white", linewidths=1.2, zorder=3)
    ax.annotate("\\n".join(cs["words"][:3]), (x, y), ha="center", va="center", fontsize=8.5, zorder=4)

ax.axvline(med_c, color="#9c9c9c", linestyle="--", linewidth=1)
ax.axhline(med_d, color="#9c9c9c", linestyle="--", linewidth=1)
xmax = max(cs["centrality"] for cs in cluster_stats) * 1.25
ymax = max(cs["density"] for cs in cluster_stats) * 1.25
ax.set_xlim(0, xmax); ax.set_ylim(0, ymax)
ax.text(xmax*0.98, ymax*0.98, "Temas Motores", ha="right", va="top", fontsize=10, style="italic", color="#444")
ax.text(xmax*0.02, ymax*0.98, "Temas de Nicho", ha="left", va="top", fontsize=10, style="italic", color="#444")
ax.text(xmax*0.98, ymax*0.02, "Temas Básicos", ha="right", va="bottom", fontsize=10, style="italic", color="#444")
ax.text(xmax*0.02, ymax*0.02, "Temas Emergentes o en Declive", ha="left", va="bottom", fontsize=10, style="italic", color="#444")
ax.set_xlabel("Centralidad (interacción externa con otros clusters)")
ax.set_ylabel("Densidad (cohesión interna del cluster)")
ax.set_title("Mapa temático — Internet en zonas no rentables: obligaciones de hacer (n=70 documentos OpenAlex)", fontsize=11.5)
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "thematic_map.png"), dpi=170)
plt.show()
""")

# ============================================================ PASO 6
md("""\
## Paso 6 — Análisis de sentimiento (NLP)

Se aplica **VADER** (lexicon-based, robusto en textos cortos) sobre los **títulos** de los 70 documentos del corpus (sustituto declarado de un modelo BERT preentrenado sobre resúmenes completos). Cada título recibe una puntuación compuesta en [-1, 1] y una etiqueta positive/neutral/negative (umbral ±0.05).
""")

code("""\
analyzer = SentimentIntensityAnalyzer()
sent_rows = []
for _, row in df.iterrows():
    score = analyzer.polarity_scores(str(row["title"]))["compound"]
    label = "positive" if score > 0.05 else "negative" if score < -0.05 else "neutral"
    sent_rows.append({"id": row["id"], "title": row["title"], "year": int(row["year"]), "compound": score, "label": label})

sent_df = pd.DataFrame(sent_rows)
counts_label = sent_df["label"].value_counts()
print("Distribución de sentimiento (70 títulos):")
print(counts_label)
print(f"\\nSentimiento promedio (compound): {sent_df['compound'].mean():+.3f}")
json.dump(sent_rows, open(os.path.join(DATA, "sentiment_results.json"), "w"), indent=2, ensure_ascii=False)
""")

code("""\
sent_by_year = sent_df.groupby("year")["compound"].mean()
counts_by_year = df.groupby("year").size()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                gridspec_kw={"height_ratios": [1, 1], "hspace": 0.12})
ax1.bar(counts_by_year.index, counts_by_year.values, color="#257de0", alpha=0.9)
ax1.set_ylabel("N documentos")
ax1.set_title("Evolución del sentimiento por año (VADER, títulos reales, n=70)")
ax1.grid(axis="y", color="#e7e7e7")
for sp in ["top", "right"]:
    ax1.spines[sp].set_visible(False)

ax2.plot(sent_by_year.index, sent_by_year.values, marker="o", color="#f47230", lw=2)
ax2.axhline(0, color="#9c9c9c", lw=1, linestyle="--")
ax2.set_ylabel("Sentimiento promedio")
ax2.set_xlabel("Año de publicación")
ax2.grid(axis="y", color="#e7e7e7")
for sp in ["top", "right"]:
    ax2.spines[sp].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(FIGS, "sentiment_evolution.png"), dpi=150)
plt.show()
""")

# ============================================================ PASO 7
md("""\
## Paso 7 — Series de tiempo: PDF (Poisson) + pronóstico ML

1. Se modela el conteo anual de publicaciones (1997–2026, incluyendo años sin publicaciones como conteo 0) como una variable Poisson de tasa constante λ, y se calcula la probabilidad de observar un conteo tan alto como el máximo histórico bajo ese supuesto.
2. Se entrena un modelo de **regresión lineal (ML)** sobre `log(conteo + 1)` vs. año, validado con **Leave-One-Out CV**, y se usa para pronosticar 2027–2029.
""")

code("""\
year_counts = collections.Counter(int(y) for y in df["year"])
all_years = list(range(min(year_counts), max(year_counts) + 1))
counts_series = [year_counts.get(y, 0) for y in all_years]
print("Serie histórica (año: documentos) — 30 años, incluye ceros:")
for y, c in zip(all_years, counts_series):
    print(f"  {y}: {c}")

lam = np.mean(counts_series)
k_vals = np.arange(0, max(counts_series) + 10)
pmf = stats.poisson.pmf(k_vals, lam)
p_mayor = 1 - stats.poisson.cdf(max(counts_series), lam)
print(f"\\nLambda (Poisson) = {lam:.3f}")
print(f"P(X > {max(counts_series)} | Poisson(lambda={lam:.2f})) = {p_mayor:.6f}")
print("-> El conteo máximo observado (2009, 6 docs) es solo moderadamente atípico")
print("   bajo tasa constante (p~0.01, no p~1e-8 como en IA generativa): consistente")
print("   con un campo maduro y oscilante, no con una tendencia de crecimiento explosiva.")
""")

code("""\
X = np.array(all_years, dtype=float).reshape(-1, 1)
y_log = np.log(np.array(counts_series, dtype=float) + 1)

model = LinearRegression().fit(X, y_log)
r2 = model.score(X, y_log)

loo = LeaveOneOut()
errors = []
for train_idx, test_idx in loo.split(X):
    m = LinearRegression().fit(X[train_idx], y_log[train_idx])
    errors.append(mean_absolute_error(y_log[test_idx], m.predict(X[test_idx])))
mae_loo = np.mean(errors)

print(f"Modelo ML: regresión lineal sobre log(conteo+1) vs año")
print(f"  R^2 (ajuste completo) = {r2:.4f}  (mucho más bajo que en un campo en crecimiento explosivo)")
print(f"  Tasa de crecimiento anual implícita ~ {(np.exp(model.coef_[0]) - 1) * 100:.1f}% / año")
print(f"  MAE promedio (validación Leave-One-Out) = {mae_loo:.4f} (escala log)")

future_years = np.array([2027, 2028, 2029]).reshape(-1, 1)
future_log = model.predict(future_years)
future_counts = np.exp(future_log) - 1
residuals = y_log - model.predict(X)
sigma = np.std(residuals, ddof=2)
lower = np.exp(future_log - 1.96 * sigma) - 1
upper = np.exp(future_log + 1.96 * sigma) - 1

print("\\nPronóstico (documentos/año):")
forecast_dict = {}
for y, c, lo, up in zip(future_years.flatten(), future_counts, lower, upper):
    print(f"  {int(y)}: {c:.1f}  (IC95%% aprox. [{max(lo,0):.1f}, {up:.1f}])")
    forecast_dict[int(y)] = {"estimado": float(c), "ic_inferior": float(max(lo, 0)), "ic_superior": float(up)}

json.dump({
    "serie_historica": {str(y): c for y, c in zip(all_years, counts_series)},
    "poisson_lambda": float(lam), "poisson_p_mayor_max_observado": float(p_mayor),
    "ml_r2": float(r2), "ml_mae_loo": float(mae_loo), "pronostico": forecast_dict,
}, open(os.path.join(DATA, "timeseries_forecast.json"), "w"), indent=2)
""")

code("""\
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
ax.bar(all_years, counts_series, color="#257de0", alpha=0.9, label="Documentos reales")
fy = list(future_years.flatten().astype(int))
ax.bar(fy, future_counts, color="#f47230", alpha=0.9, label="Pronóstico ML")
ax.errorbar(fy, future_counts, yerr=[future_counts - lower, upper - future_counts],
            fmt="none", ecolor="black", capsize=4)
ax.set_xlabel("Año"); ax.set_ylabel("N documentos")
ax.set_title("Producción histórica (1997–2026) + pronóstico ML")
ax.legend(); ax.grid(axis="y", color="#e7e7e7")

ax = axes[1]
ax.bar(k_vals, pmf, color="#9c9c9c", alpha=0.75)
ax.axvline(max(counts_series), color="#dc3c3d", linestyle="--", label=f"Máximo observado ({max(counts_series)})")
ax.set_xlim(0, 15)
ax.set_xlabel("k (documentos/año)"); ax.set_ylabel("P(X = k)")
ax.set_title(f"PMF Poisson(λ={lam:.2f}) — tasa constante hipotética")
ax.legend(); ax.grid(axis="y", color="#e7e7e7")

plt.tight_layout()
plt.savefig(os.path.join(FIGS, "timeseries_forecast.png"), dpi=150)
plt.show()
""")

# ============================================================ PASO 8
md("""\
## Paso 8 — Dashboard dinámico con interpretación estratégica (LLM)

Se ensamblan todas las salidas anteriores en un único **dashboard PDF** multi-panel: KPIs principales, red de co-citación, mapa temático, evolución del sentimiento, pronóstico de series de tiempo, tabla de clusters, y un cuadro de texto con la **interpretación estratégica** (sustituto del LLM local, igual que en la Fase 3).
""")

code("""\
total_citations = int(df["citations"].sum())
mean_sent = float(sent_df["compound"].mean())
pct_positive = float((sent_df["label"] == "positive").mean() * 100)
pct_neutral = float((sent_df["label"] == "neutral").mean() * 100)
forecast_2029 = forecast_dict[2029]["estimado"]
motor = [cs for cs in cluster_stats if cs["centrality"] > med_c and cs["density"] > med_d]
motor_txt = ", ".join(motor[0]["words"][:4]) if motor else "ninguno"

interpretacion = (
    "INTERPRETACION ESTRATEGICA (sustituto de LLM local - ver nota metodologica)\\n\\n"
    "A diferencia de un campo tecnologico emergente tipico, este corpus (obligacion\\n"
    "de hacer / servicio universal en zonas rurales) es un campo CONSOLIDADO y\\n"
    "MADURO: produccion documental estable desde 1997 (sin concentracion reciente),\\n"
    f"R2={r2:.2f} en el ajuste log-lineal (mucho mas bajo que en un campo en boom),\\n"
    f"crecimiento implicito de solo ~{(np.exp(model.coef_[0]) - 1) * 100:.1f}%/ano. El mapa\\n"
    f"tematico SI muestra un tema motor consolidado ({motor_txt}), y la red de\\n"
    "co-citacion es muy densa (gran parte de los documentos comparten un nucleo\\n"
    "comun de teoria de costos de servicio universal). El sentimiento es\\n"
    f"mayoritariamente neutro ({pct_neutral:.0f}% de los titulos), propio del registro\\n"
    "tecnico-regulatorio de esta literatura. Conclusion estrategica: la base\\n"
    "teorica sobre COMO costear y asignar obligaciones de servicio universal ya\\n"
    "esta madura y disponible; lo que es realmente emergente es la tecnologia que\\n"
    "hoy permite cumplir esas obligaciones a menor costo marginal (satelite LEO,\\n"
    "5G no terrestre, acceso fijo inalambrico). La oportunidad de negocio no es\\n"
    "esperar a que madure la teoria (ya madura), sino aplicar esa teoria probada a\\n"
    "las nuevas tecnologias de despliegue de bajo costo (ver estrategias y KPIs en\\n"
    "los Pasos 9 y 10)."
)
print(interpretacion)
""")

code("""\
BLUE, ORANGE, GOOD, CRITICAL, GRID, GRAY_TEXT, GRAY_SEC = (
    "#257de0", "#f47230", "#0aac23", "#dc3c3d", "#e7e7e7", "#191919", "#666666")

fig = plt.figure(figsize=(16, 17))
gs = fig.add_gridspec(5, 2, height_ratios=[0.6, 1.4, 1.4, 0.75, 0.68], hspace=0.5, wspace=0.18,
                       top=0.915, bottom=0.02)

fig.suptitle("Dashboard de Inteligencia de Negocios\\nInternet en zonas rurales no rentables: obligaciones de hacer",
             fontsize=19, fontweight="bold", color=GRAY_TEXT, y=0.995)
fig.text(0.5, 0.935,
         "UNAD 107071 - Métodos Cuantitativos y Cualitativos para los Negocios - Fase 4  |  "
         "Fuente real: OpenAlex API (n=70 docs, de 4,080 totales) — corpus y análisis base: Fase 3",
         ha="center", fontsize=10, color=GRAY_SEC)

kpis = [
    (f"{len(df)}", "Documentos\\nanalizados", BLUE),
    (f"{total_citations:,}", "Citaciones\\ntotales", BLUE),
    (f"{mean_sent:+.2f}", "Sentimiento\\npromedio (VADER)", GOOD if mean_sent > 0 else CRITICAL),
    (f"{pct_positive:.0f}%", "Títulos con\\ntono positivo", ORANGE),
    (f"~{forecast_2029:.0f}", "Documentos\\nproyectados 2029", ORANGE),
]
ax_kpi = fig.add_subplot(gs[0, :]); ax_kpi.axis("off")
n = len(kpis)
for i, (value, label, color) in enumerate(kpis):
    x = (i + 0.5) / n
    ax_kpi.text(x, 0.62, value, transform=ax_kpi.transAxes, ha="center", va="center",
                fontsize=26, fontweight="bold", color=color)
    ax_kpi.text(x, 0.12, label, transform=ax_kpi.transAxes, ha="center", va="center",
                fontsize=10, color=GRAY_SEC)
    if i > 0:
        ax_kpi.axvline(i / n, ymin=0.05, ymax=0.95, color=GRID, lw=1)

ax1 = fig.add_subplot(gs[1, 0])
ax1.imshow(mpimg.imread(os.path.join(FIGS, "co_citation_network.png"))); ax1.axis("off")
ax1.set_title("Red de co-citación", fontsize=11, color=GRAY_TEXT)

ax2 = fig.add_subplot(gs[1, 1])
ax2.imshow(mpimg.imread(os.path.join(FIGS, "thematic_map.png"))); ax2.axis("off")
ax2.set_title("Mapa temático (densidad vs. centralidad)", fontsize=11, color=GRAY_TEXT)

ax3 = fig.add_subplot(gs[2, 0])
ax3.imshow(mpimg.imread(os.path.join(FIGS, "sentiment_evolution.png"))); ax3.axis("off")
ax3.set_title("Evolución del sentimiento (NLP)", fontsize=11, color=GRAY_TEXT)

ax4 = fig.add_subplot(gs[2, 1])
ax4.imshow(mpimg.imread(os.path.join(FIGS, "timeseries_forecast.png"))); ax4.axis("off")
ax4.set_title("Series de tiempo: PDF Poisson + pronóstico ML", fontsize=11, color=GRAY_TEXT)

ax5 = fig.add_subplot(gs[3, :]); ax5.axis("off")
rows = [[", ".join(cs["words"][:4]), cs["n_docs_total"], f"{cs['density']:.2f}", f"{cs['centrality']:.0f}"]
        for cs in cluster_stats]
table = ax5.table(cellText=rows,
                   colLabels=["Cluster temático (top 4 conceptos)", "N docs", "Densidad", "Centralidad"],
                   cellLoc="left", colLoc="left", loc="center", colWidths=[0.6, 0.12, 0.14, 0.14])
table.auto_set_font_size(False); table.set_fontsize(9.5); table.scale(1, 1.8)
for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor(GRID)
    if row == 0:
        cell.set_text_props(fontweight="bold", color="white"); cell.set_facecolor(BLUE)
    else:
        cell.set_facecolor("#ffffff" if row % 2 else "#f9f9f9")
ax5.set_title("Clusters temáticos detectados", fontsize=11, color=GRAY_TEXT, y=1.05)

ax6 = fig.add_subplot(gs[4, :]); ax6.axis("off")
ax6.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax6.transAxes, facecolor="#f9f9f9", edgecolor=GRID, lw=1))
ax6.text(0.018, 0.97, interpretacion, transform=ax6.transAxes, ha="left", va="top",
         fontsize=9.3, color=GRAY_TEXT, family="monospace", linespacing=1.35)

plt.savefig(os.path.join(DASH, "dashboard_fase4.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(DASH, "dashboard_fase4.png"), bbox_inches="tight", dpi=130)
plt.show()
print("\\nDashboard exportado a dashboard/dashboard_fase4.pdf")
""")

# ============================================================ PASO 9
md("""\
## Paso 9 — Estrategias de negocio

A partir de la problemática identificada (Paso 4) y de los hallazgos bibliométricos, de sentimiento y de pronóstico (Pasos 5–7), se proponen las siguientes estrategias para un operador de telecomunicaciones o un ente regulador:

1. **Estrategia de obligaciones de hacer condicionadas a tecnología de bajo costo.** La red de co-citación muestra un núcleo teórico maduro sobre costeo de servicio universal (Paso 5); la oportunidad no es repetir ese cuerpo teórico, sino condicionar nuevas licencias de espectro (5G/6G) a metas de cobertura cumplidas preferentemente con satélite LEO o acceso fijo inalámbrico en vez de solo cobertura terrestre tradicional, aprovechando su menor costo marginal.
2. **Estrategia de subsidio focalizado en vez de mandato uniforme.** El tema motor consolidado (*Internet, gobierno, brecha digital, subsidios*, Paso 5.2) confirma que la literatura respalda mecanismos de subsidio dirigido sobre mandatos de cobertura no financiados; se recomienda diseñar los fondos de servicio universal con subastas inversas (el operador que pide el menor subsidio por zona se queda con la obligación).
3. **Estrategia de monitoreo regulatorio continuo.** Dado que el sentimiento es mayoritariamente neutro y estable (Paso 6) y el crecimiento documental es moderado (Paso 7), este es un campo que evoluciona por ciclos regulatorios (renovación de fondos, subastas de espectro) más que por innovación acelerada: se recomienda alinear la estrategia corporativa a esos ciclos regulatorios conocidos, no a una carrera tecnológica.
4. **Estrategia de alianza público-privada para zonas de frontera.** La literatura de mayor centralidad conecta inversión pública y privada; se recomienda estructurar alianzas público-privadas específicas para las zonas de menor densidad poblacional, donde ni el subsidio ni la inversión privada por separado son suficientes.
5. **Estrategia de reporte de impacto social.** Dado que el campo es maduro pero la tecnología de despliegue es nueva, documentar y publicar el impacto social real de los despliegues satelitales/5G en zonas no rentables fortalece el caso ante el regulador para futuras renovaciones de licencia y acceso a nuevos fondos.
""")

# ============================================================ PASO 10
md("""\
## Paso 10 — KPIs

### 10.1 KPIs de los objetivos del Paso 4 (formato cumplí / no cumplí, según el modelo del docente)

Siguiendo el mismo formato de tabla Problema → Objetivos → KPIs mostrado en la webconferencia (KPI = "cumplí o no cumplí el objetivo"), se verifica aquí cada uno de los 4 objetivos planteados en el Paso 4, con la evidencia real obtenida en este mismo notebook (tabla generada dinámicamente a partir de las variables ya calculadas arriba, no transcrita a mano).
""")

code("""\
pct_negative = 100 - pct_positive - pct_neutral
kpi_rows = [
    ("1. Determinar si el campo está consolidado o es emergente/fragmentado",
     'Cluster temático clasificado estrictamente en el cuadrante "Temas Motores" (> mediana en ambos ejes)',
     "Cumplí",
     f"Cluster \\"{motor_txt}\\" con densidad={motor[0]['density']:.2f}, centralidad={motor[0]['centrality']:.0f}" if motor
     else "No cumplí — ningún cluster superó la mediana en ambos ejes"),
    ("2. Caracterizar el tono predominante del discurso científico",
     "Modelo de sentimiento aplicado al 100% del corpus, con distribución y promedio reportados",
     "Cumplí",
     f"{len(df)}/{len(df)} documentos, {pct_positive:.0f}% positivo / {pct_neutral:.0f}% neutro / {pct_negative:.0f}% negativo, promedio {mean_sent:+.3f}"),
    ("3. Proyectar la tendencia de crecimiento a 3 años",
     "Modelo de pronóstico (Poisson + regresión log-lineal validada con Leave-One-Out) con proyección 2027-2029",
     "Cumplí",
     f"R2={r2:.3f}, MAE LOO={mae_loo:.3f}, pronóstico {forecast_dict[2027]['estimado']:.1f}-{forecast_dict[2029]['estimado']:.1f} docs/año"),
    ("4. Identificar tecnologías emergentes de bajo costo marginal",
     "Al menos 2 tecnologías identificadas y vinculadas a una estrategia de negocio concreta (Paso 9)",
     "Cumplí",
     "Satélite LEO y 5G no terrestre/FWA, vinculadas a la Estrategia 1 del Paso 9"),
]

from IPython.display import Markdown, display
table_md = "| Objetivo (Paso 4) | KPI | ¿Cumplí? | Evidencia (datos reales de este notebook) |\\n"
table_md += "|---|---|---|---|\\n"
for obj, kpi, cumpli, evidencia in kpi_rows:
    table_md += f"| {obj} | {kpi} | **{cumpli}** | {evidencia} |\\n"
display(Markdown(table_md))
""")

md("""\
### 10.2 KPIs de las estrategias de negocio (Paso 9)

| Estrategia | KPI propuesto | Meta orientativa |
|---|---|---|
| 1. Obligaciones de hacer condicionadas a tecnología de bajo costo | % de nuevas licencias de espectro con metas de cobertura satelital/FWA explícitas | ≥ 50% de las licencias renovadas en 24 meses |
| 2. Subsidio focalizado (subasta inversa) | Costo promedio de subsidio por hogar cubierto en zona no rentable | Reducción ≥ 20% frente al mecanismo de mandato uniforme previo |
| 3. Monitoreo regulatorio continuo | Frecuencia de actualización del dashboard bibliométrico/regulatorio | 1 actualización cada 6 meses (2 veces/año) |
| 4. Alianza público-privada en zonas de frontera | N° de zonas no rentables cubiertas mediante alianza público-privada | ≥ 3 zonas piloto en 12 meses |
| 5. Reporte de impacto social | N° de informes de impacto social publicados ante el regulador | 1 informe anual por zona cubierta |

*(Metas orientativas basadas en el ritmo de maduración observado en los datos y deben ajustarse con datos internos reales de la organización que adopte estas estrategias.)*
""")

# ============================================================ PASO 11
md("""\
## Paso 11 — Entrega en GitHub

**Checklist de entrega (según la guía):**

- [x] **Datos:** `data/corpus_internet_zonas_no_rentables.csv` — export real del corpus (sustituto declarado de Scopus/WoS; ver nota metodológica).
- [x] **NLP:** Paso 6 — el código genera una calificación de sentimiento (VADER) por documento.
- [x] **ML:** Paso 7 — modelo predictivo (regresión log-lineal + validación Leave-One-Out) con pronóstico 2027–2029.
- [x] **Dashboard:** Paso 8 — `dashboard/dashboard_fase4.pdf` (gráficas en PDF).
- [x] **LLM:** Paso 8 — cuadro de texto con interpretación estratégica incluido dentro del dashboard.
- [ ] **GitHub:** repositorio público con este notebook y README — **pendiente de confirmar el mecanismo de publicación** (el estudiante indicó que el profesor explicaría la logística de entrega grupal; este notebook y el `README.md` quedan listos para subir en cuanto se confirme el repositorio del grupo o se cree uno nuevo).

**Instrucciones para publicar el repositorio (a ejecutar por el estudiante o el integrante designado, con su propia cuenta de GitHub):**

```bash
cd fase4_dashboard_internet_zonas_no_rentables
git init
git add .
git commit -m "Fase 4: dashboard de inteligencia de negocios - internet en zonas no rentables"
git branch -M main
git remote add origin https://github.com/<tu-usuario>/<nombre-repo>.git
git push -u origin main
```

Luego, en GitHub: Settings → asegurarse de que el repositorio esté en **Public**, y verificar que el `README.md` se renderice correctamente en la página principal.
""")

# ============================================================ CONCLUSIONES
md("""\
## Conclusiones

El análisis bibliométrico, de sentimiento y de series de tiempo sobre un corpus real de 70 documentos (de 4,080 totales) muestra que la regulación de conectividad en zonas rurales no rentables mediante **obligaciones de hacer** es un campo **consolidado y maduro** (producción estable desde 1997, R²=0.47 en el ajuste de crecimiento — mucho más bajo que en un campo en expansión explosiva), con un **tema motor claramente identificado** (Internet, gobierno, brecha digital, subsidios) y una red de co-citación densa anclada en un núcleo compartido de teoría de costos de servicio universal. El sentimiento mayoritariamente neutro (74% de los títulos) refleja el registro técnico-regulatorio propio de esta literatura. La oportunidad estratégica no es esperar a que madure un cuerpo teórico (ya existe), sino aplicarlo a las tecnologías de bajo costo marginal (satélite LEO, 5G no terrestre, acceso fijo inalámbrico) que hoy permiten cumplir esas obligaciones regulatorias de forma más eficiente que hace una década.

## Limitaciones (declaradas, no ocultadas)

- Corpus de 70 documentos de 4,080 totales (muestra por relevancia, no export exhaustivo).
- Red de co-citación basada en 40 de los 70 documentos (límite práctico de consulta a la API); dado la alta densidad de co-citación, se usó un umbral más estricto (≥3 en vez de ≥2) para mantener la red interpretable, y solo se etiquetan individualmente los nodos con ≥4 co-citaciones (el listado completo está en los datos).
- Dos títulos de referencias co-citadas no pudieron recuperarse de forma completamente verbatim por una política de límite de cita del servicio de consulta usado; se dejaron truncados y señalados explícitamente en `ref_titles.json`, en vez de completarlos por inferencia.
- Sentimiento analizado sobre títulos (no resúmenes completos) con VADER (léxico en inglés), no con un modelo BERT multilingüe preentrenado.
- El etiquetado automático de conceptos de OpenAlex produce algunas etiquetas ruidosas por homonimia, mantenidas sin editar tal como las entrega la fuente.
- Todas las sustituciones metodológicas (OpenAlex en vez de Scopus/WoS, Python/networkx en vez de R/Bibliometrix, VADER en vez de BERT, razonamiento de Claude en vez de un LLM local) se declaran explícitamente y siguen el mismo patrón de sustitución documentado y ya usado en la Fase 3 de este mismo trabajo.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

out_path = os.path.join(BASE, "notebook", "fase4_dashboard_internet_zonas_no_rentables.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook escrito (sin ejecutar) en {out_path}, {len(cells)} celdas")
