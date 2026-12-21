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
    from herbie import Herbie

    m = cfg["modelo"]
    destino = comun.carpeta_corrida(cfg, corrida) / f"f{fxx:03d}.nc"
    if destino.exists():
        return f"f{fxx:03d} ya estaba"
    prioridad = m["fuentes"] if m["nombre"].lower() == "gfs" else ["google", "aws", "ecmwf", "azure"]
    partes = []
    for grupo, b in comun.busquedas(cfg).items():
        H = Herbie(
            corrida,
            model=m["nombre"],
            product=m["producto"],
            fxx=fxx,
            priority=prioridad,
            save_dir=comun.carpeta_corrida(cfg, corrida) / "grib",
            verbose=False,
            **b["kwargs"],
        )
        if H.grib is None:
            return f"f{fxx:03d} NO DISPONIBLE ({grupo})"
        try:
            ds = H.xarray(b["search"], remove_grib=True)
        except ValueError as e:  # nada coincide (p. ej. nubes en f000)
            print(f"  aviso f{fxx:03d} {grupo}: {e}", file=sys.stderr)
            continue
        except Exception:
            # no dejar un GRIB a medias: Herbie lo reusaría en el próximo intento
            parcial = H.get_localFilePath(b["search"])
            if parcial.exists():
                parcial.unlink()
            raise
        partes.append(comun.aplanar(ds, cfg["dominio"]))
    if not partes:
        return f"f{fxx:03d} SIN DATOS (ninguna búsqueda coincidió)"
    import xarray as xr

    out = xr.merge(partes, compat="override", join="outer")
    out.attrs.update(
        modelo=m["nombre"],
        corrida=f"{corrida:%Y-%m-%d %H:%M} UTC",
        plazo_h=fxx,
        valida=f"{corrida + pd.Timedelta(hours=fxx):%Y-%m-%d %H:%M} UTC",
    )
    for v in out.data_vars:  # atributos GRIB no siempre son serializables
        out[v].attrs = {k: val for k, val in out[v].attrs.items() if isinstance(val, (str, int, float))}
    destino.parent.mkdir(parents=True, exist_ok=True)
    try:  # compresión si está netCDF4; si no, NetCDF simple
        import netCDF4  # noqa: F401

        enc = {v: {"zlib": True, "complevel": 4} for v in out.data_vars}
    except ImportError:
        enc = {}
    out.to_netcdf(destino, encoding=enc)
    return f"f{fxx:03d} ok ({len(out.data_vars)} variables)"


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
