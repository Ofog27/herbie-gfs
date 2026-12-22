"""Descarga y genera mapas, corte FIR y datos de aeródromos en una sola pasada
por plazo, sin pasar por un NetCDF intermedio que otro proceso vuelva a abrir.

Reemplaza, para el modelo que genera productos (el "productor" en
correr_todo.sh), la secuencia:
    descargar.py -> mapas.py -> meteogramas.py (serie) -> corte_fir.py
Cada plazo se descarga, se recorta (igual que antes) y en el mismo proceso
se generan sus mapas y su corte FIR; el punto interpolado a cada aeródromo
se junta en memoria y al final arma meteogramas/Skew-T/CSV sin volver a leer
ningún archivo. El NetCDF por plazo se sigue guardando: permite reanudar una
corrida que falló a mitad de camino y correr mapas.py / corte_fir.py sueltos
después si hace falta regenerar algo.

set_fir.py sigue siendo un paso aparte: compara con el IFS ya descargado y
agrega por sector a través de todos los plazos.

Uso:
    python procesar.py                       # última corrida, config.toml
    python procesar.py --modelo ifs
    python procesar.py --tipos sup fl vort    # solo esos tipos de mapa
    python procesar.py --plazos 0 24 3
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import xarray as xr

import comun
import corte_fir
import mapas
import meteogramas
from descargar import buscar_corrida

warnings.filterwarnings("ignore", category=FutureWarning)


def procesar_plazo(cfg, corrida, fxx, tipos, ruta_corte, raiz_mapas, raiz_setfir, aerodromos):
    ds, msg = comun.descargar_plazo(cfg, corrida, fxx, cargar_existente=True)
    if ds is None:
        return msg, {}

    out_mapas = raiz_mapas / f"f{fxx:03d}"
    out_mapas.mkdir(parents=True, exist_ok=True)
    for t in tipos:
        try:
            mapas.FUNCS[t](ds, cfg, out_mapas)
        except Exception as e:  # un mapa fallido no frena el resto
            print(f"  f{fxx:03d} {t}: ERROR {e}", file=sys.stderr)

    lat, lon, dist, etiquetas = ruta_corte
    try:
        raiz_setfir.mkdir(parents=True, exist_ok=True)
        corte_fir.corte(ds, cfg, lat, lon, dist, etiquetas, raiz_setfir)
    except Exception as e:
        print(f"  f{fxx:03d} corte FIR: ERROR {e}", file=sys.stderr)

    puntos = meteogramas.punto_de_ds(ds, cfg, aerodromos)
    return f"{msg} | mapas+corte listos", puntos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--modelo", choices=["gfs", "ifs"], help="cambia el modelo de config.toml")
    ap.add_argument("--corrida", default=None, help='UTC, p. ej. "2026-12-21 06:00"')
    ap.add_argument("--plazos", nargs=3, type=int, metavar=("INI", "FIN", "PASO"))
    ap.add_argument("--tipos", nargs="*", choices=mapas.TIPOS, default=mapas.TIPOS)
    ap.add_argument("--icao", nargs="*")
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

    carpeta = comun.carpeta_corrida(cfg, corrida)
    raiz_mapas = Path(cfg["salida"]["mapas"]) / carpeta.name
    raiz_setfir = raiz_mapas / "set_fir"
    aerodromos = [x for x in cfg["aerodromos"] if not a.icao or x["icao"] in a.icao]
    ruta_corte = corte_fir.ruta(cfg)

    n = max(1, int(cfg["modelo"].get("procesos", 3)))
    puntos_por_icao = {x["icao"]: [] for x in aerodromos}
    with ProcessPoolExecutor(max_workers=n) as ex:
        fut = {
            ex.submit(procesar_plazo, cfg, corrida, f, a.tipos, ruta_corte, raiz_mapas, raiz_setfir, aerodromos): f
            for f in lista
        }
        for f in as_completed(fut):
            try:
                msg, puntos = f.result()
                print(" ", msg)
                for icao, p in puntos.items():
                    puntos_por_icao[icao].append(p)
            except Exception as e:
                print(f"  f{fut[f]:03d} ERROR: {e}", file=sys.stderr)
    shutil.rmtree(carpeta / "grib", ignore_errors=True)

    out_aero = raiz_mapas / "aerodromos"
    out_aero.mkdir(parents=True, exist_ok=True)
    series = {
        icao: xr.concat(sorted(lst, key=lambda d: int(d.plazo.values[0])), "valid_time")
        for icao, lst in puntos_por_icao.items() if lst
    }
    attrs_corrida = {"modelo": cfg["modelo"]["nombre"], "corrida": f"{corrida:%Y-%m-%d %H:%M} UTC"}
    for x in aerodromos:
        icao = x["icao"]
        if icao not in series:
            print(f"  {icao}: sin datos (todos los plazos fallaron)")
            continue
        s = series[icao]
        for nombre, fn in (("meteograma", meteogramas.meteograma), ("corte", meteogramas.corte)):
            try:
                fn(s, x, attrs_corrida, out_aero)
            except Exception as e:
                print(f"  {icao} {nombre}: ERROR {e}")
        for h in cfg["salida"].get("skewt_plazos_h", []):
            try:
                meteogramas.skewt(s, x, attrs_corrida, out_aero, h)
            except Exception as e:
                print(f"  {icao} skewt f{h:03d}: ERROR {e}")
            try:
                meteogramas.skewt_bajo_nivel(s, x, attrs_corrida, out_aero, h)
            except Exception as e:
                print(f"  {icao} skewt_bn f{h:03d}: ERROR {e}")
        try:
            (out_aero / f"taf_{icao}.txt").write_text(
                meteogramas.taf_propuesto(s, x, cfg, attrs_corrida), encoding="utf-8"
            )
        except Exception as e:
            print(f"  {icao} taf: ERROR {e}")
        meteogramas.csv(s, x, out_aero)
        print(f"{icao}: listo")

    print(f"Listo en {time.time() - t0:.0f} s -> {raiz_mapas}")
    print("Si algún plazo falló, vuelve a correr el mismo comando: solo baja lo que falta.")


if __name__ == "__main__":
    main()
