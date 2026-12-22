"""Descarga GFS (o IFS) con Herbie y guarda un NetCDF recortado por plazo.

Uso:
    python descargar.py                    # última corrida, plazos de config.toml
    python descargar.py --corrida "2026-12-21 06:00"
    python descargar.py --plazos 0 24 3    # inicio fin paso (h)

Herbie baja solo los campos pedidos (por rangos de bytes del .idx), no el
GRIB global completo. Luego se recorta al dominio y se borra el GRIB.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

import comun

warnings.filterwarnings("ignore", category=FutureWarning)


def buscar_corrida(cfg: dict, fxx_max: int) -> pd.Timestamp:
    """Última corrida que ya tiene publicado el último plazo pedido."""
    from herbie import HerbieLatest

    m = cfg["modelo"]
    kw = {"product": m["producto"], "fxx": fxx_max, "priority": m["fuentes"], "verbose": False}
    if m["nombre"].lower() == "ifs":
        kw["priority"] = ["google", "aws", "ecmwf", "azure"]
    H = HerbieLatest(model=m["nombre"], periods=8, **kw)
    return pd.Timestamp(H.date)


def bajar_plazo(cfg: dict, corrida: pd.Timestamp, fxx: int) -> str:
    """Descarga el plazo sin cargarlo en memoria (ver comun.descargar_plazo)."""
    _, msg = comun.descargar_plazo(cfg, corrida, fxx, cargar_existente=False)
    return msg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--modelo", choices=["gfs", "ifs"], help="cambia el modelo de config.toml")
    ap.add_argument("--corrida", default=None, help='UTC, p. ej. "2026-12-21 06:00"')
    ap.add_argument("--plazos", nargs=3, type=int, metavar=("INI", "FIN", "PASO"))
    a = ap.parse_args()

    cfg = comun.aplicar_modelo(comun.cargar_config(a.config), a.modelo)
    if a.plazos:
        cfg["modelo"]["plazos_h"] = dict(zip(("inicio", "fin", "paso"), a.plazos))
    lista = comun.plazos(cfg)
    corrida_txt = a.corrida or cfg["modelo"]["corrida"]

    t0 = time.time()
    if corrida_txt == "ultima":
        corrida = buscar_corrida(cfg, max(lista))
    else:
        corrida = pd.Timestamp(corrida_txt)
    print(f"Modelo {cfg['modelo']['nombre'].upper()} corrida {corrida:%Y-%m-%d %HZ}, plazos {lista[0]}-{lista[-1]} h")

    n = max(1, int(cfg["modelo"].get("procesos", 3)))
    with ProcessPoolExecutor(max_workers=n) as ex:
        fut = {ex.submit(bajar_plazo, cfg, corrida, f): f for f in lista}
        for f in as_completed(fut):
            try:
                print(" ", f.result())
            except Exception as e:  # sigue con los demás plazos
                print(f"  f{fut[f]:03d} ERROR: {e}", file=sys.stderr)
    shutil.rmtree(comun.carpeta_corrida(cfg, corrida) / "grib", ignore_errors=True)
    print(f"Listo en {time.time() - t0:.0f} s -> {comun.carpeta_corrida(cfg, corrida)}")
    print("Si algún plazo falló, vuelve a correr el mismo comando: solo baja lo que falta.")


if __name__ == "__main__":
    main()
