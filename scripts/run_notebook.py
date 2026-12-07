import os
import nbformat as nbf
from nbclient import NotebookClient

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb_path = os.path.join(BASE, "notebook", "fase4_dashboard_internet_zonas_no_rentables.ipynb")

nb = nbf.read(nb_path, as_version=4)
client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": BASE}})
client.execute()
nbf.write(nb, nb_path)
print("Notebook ejecutado y guardado con outputs reales:", nb_path)

# chequeo rapido de errores
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                print(f"ERROR en celda {i}: {out.get('ename')}: {out.get('evalue')}")
