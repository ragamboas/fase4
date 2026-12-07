"""
Paso 3 - Carga de informacion.
Exporta el corpus bibliometrico (recolectado en la Fase 3 via API de OpenAlex,
como sustituto real y declarado de un export de Scopus/Web of Science) a un
archivo .csv, tal como lo pide la lista de chequeo de esta fase.
Tema: internet en zonas rurales no rentables, apoyado en obligaciones de
hacer (mismo tema y corpus de la Fase 3, usado aqui como base de la Fase 4).
"""
import json
import csv
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
records = json.load(open(os.path.join(BASE, "data", "openalex_records.json")))

out_path = os.path.join(BASE, "data", "corpus_internet_zonas_no_rentables.csv")
fieldnames = ["id", "title", "year", "citations", "concepts"]

with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for r in records:
        writer.writerow({
            "id": r["id"],
            "title": r["title"],
            "year": r["year"],
            "citations": r["citations"],
            "concepts": "; ".join(r.get("concepts", [])),
        })

print(f"Escrito {out_path} con {len(records)} filas")
