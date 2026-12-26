"""Comprueba que las imágenes, el paquete de Copernicus EMS y las huellas de la v1 siguen disponibles.
Uso: python scripts/verificar_datos.py (desde la raíz del repositorio)."""
import csv, sys, urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
urls = [(f["uso"] + " " + f["titulo_oam"], f["url_cog"]) for f in csv.DictReader(open(RAIZ / "data/imagenes_oam.csv", encoding="utf-8"))]
for f in csv.DictReader(open(RAIZ / "data/referencias.csv", encoding="utf-8")):
    if f["acceso"].startswith("http"):
        urls.append((f["dato"], f["acceso"]))
urls.append(("v1 huellas", "https://raw.githubusercontent.com/rodrigopell/edificios-samgeo-guatemala/main/outputs/vectores/edificios_pre_san_miguel_los_lotes.geojson"))
fallas = 0
for nombre, url in urls:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            tam = int(r.headers.get("Content-Length", 0)) / 1e6
            print(f"OK   {nombre}: HTTP {r.status}, {tam:,.1f} MB")
    except Exception as e:
        fallas += 1
        print(f"FALLA {nombre}: {e}")
sys.exit(1 if fallas else 0)
