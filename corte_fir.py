"""Corte vertical FIR SCCZ: SCHR - SCNT - SCCI - SCGZ - lat 60 (estilo WINGRIDDS/GAMET).

Un corte distancia-altura a lo largo del eje norte-sur de la FIR (Cochrane,
Natales, Punta Arenas, Puerto Williams, hasta el punto WT60 ~lat 60), con
humedad/nubosidad, isotermas, engelamiento y turbulencia por capa (mismas
categorías que set_fir.py) y viento por nivel.

Uso:
    python corte_fir.py                     # última corrida GFS + mapas/set_fir ya corridos
    python corte_fir.py --plazos 0 12 24
    python corte_fir.py --carpeta datos/gfs_2026122106

Salida en salida/<corrida>/set_fir/corte_fir_fXXX.png.

Igual que en set_fir.py, ICE y TURB son proxies del modelo: calibrar con
PIREP/SIGMET y observación.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

import comun
from comun import FT, KT
from set_fir import diagnosticar, ordenar, sobre_suelo

warnings.filterwarnings("ignore")
R_TIERRA_KM = 6371.0


def puntos_eje(cfg) -> list[tuple[str, float, float]]:
    """(nombre, lat, lon) de SCHR, SCNT, SCCI, SCGZ y el punto WT60 (~lat 60)."""
    aero = {a["icao"]: a for a in cfg["aerodromos"]}
    wt = {w["nombre"]: w for w in cfg["set_fir"]["puntos_wt"]}
    orden = ["SCHR", "SCNT", "SCCI", "SCGZ"]
    pts = [(icao, aero[icao]["lat"], aero[icao]["lon"]) for icao in orden if icao in aero]
    if "WT60" in wt:
        pts.append(("LAT60", wt["WT60"]["lat"], wt["WT60"]["lon"]))
    return pts


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_TIERRA_KM * np.arcsin(np.sqrt(a))


def ruta(cfg, n_por_tramo: int = 15):
    """Devuelve (lat, lon, distancia_km, [(nombre, distancia_km)]) a lo largo del eje."""
    pts = puntos_eje(cfg)
    lats, lons, dist = [], [], []
    etiquetas = []
    acum = 0.0
    for i, (nombre, lat, lon) in enumerate(pts):
        if i == 0:
            lats.append(lat)
            lons.append(lon)
            dist.append(0.0)
        else:
            lat0, lon0 = pts[i - 1][1], pts[i - 1][2]
            for k in range(1, n_por_tramo + 1):
                f = k / n_por_tramo
                la = lat0 + f * (lat - lat0)
                lo = lon0 + f * (lon - lon0)
                lats.append(la)
                lons.append(lo)
                dist.append(acum + haversine_km(lat0, lon0, la, lo))
            acum = dist[-1]
        etiquetas.append((nombre, dist[-1]))
    dist_nm = np.array(dist) * 0.539957  # km -> NM
    etiquetas = [(n, d * 0.539957) for n, d in etiquetas]
    return np.array(lats), np.array(lons), dist_nm, etiquetas


def interp_lineal(ds: xr.Dataset, lat_da: xr.DataArray, lon_da: xr.DataArray) -> xr.Dataset:
    return ds.interp(latitude=lat_da, longitude=lon_da, method="linear")


def interp_campo(arr: np.ndarray, dims_extra: tuple, ds: xr.Dataset, lat_da, lon_da, metodo="linear"):
    """Interpola un array numpy (dims_extra..., lat, lon) de un diagnóstico de set_fir a la ruta."""
    da = xr.DataArray(
        arr, dims=(*dims_extra, "latitude", "longitude"),
        coords={"latitude": ds.latitude, "longitude": ds.longitude},
    )
    return da.interp(latitude=lat_da, longitude=lon_da, method=metodo).values


def corte(ds, cfg, lat, lon, dist, etiquetas, out, p_tope=250):
    lat_da = xr.DataArray(lat, dims="punto")
    lon_da = xr.DataArray(lon, dims="punto")

    dg = diagnosticar(ds, cfg)

    perfil = ordenar(interp_lineal(ds, lat_da, lon_da))
    perfil = perfil.sel(isobaricInhPa=perfil.isobaricInhPa[perfil.isobaricInhPa >= p_tope])
    p = perfil.isobaricInhPa.values
    bajo_suelo = (~sobre_suelo(perfil)).transpose("isobaricInhPa", "punto").values
    fl_niveles = np.where(bajo_suelo, np.nan, perfil["gh"].values * FT / 100)
    dist2d = np.tile(dist, (len(p), 1))

    fig, (axp, axs) = plt.subplots(2, 1, figsize=(16, 9), height_ratios=[4, 1], sharex=True)

    r = np.where(bajo_suelo, np.nan, perfil["r"].values)
    cf = axp.contourf(dist2d, fl_niveles, r, levels=[70, 80, 90, 95, 100], cmap="Greens")
    fig.colorbar(cf, ax=axp, pad=0.01, shrink=0.85, label="HR (%)")
    if "tcc" in perfil:
        nube = np.where(bajo_suelo, np.nan, perfil["tcc"].values)
        axp.contour(dist2d, fl_niveles, nube, levels=[50], colors="gray", linewidths=1.3)
    tc = np.where(bajo_suelo, np.nan, perfil["t"].values - 273.15)
    ci = axp.contour(dist2d, fl_niveles, tc, levels=np.arange(-60, 21, 5), colors="red", linewidths=0.5)
    axp.clabel(ci, fmt="%d", fontsize=6)
    axp.contour(dist2d, fl_niveles, tc, levels=[0], colors="red", linewidths=2.2)
    axp.contour(dist2d, fl_niveles, tc, levels=[-15], colors="blue", linewidths=1.3, linestyles="--")

    ice_cat = interp_campo(dg["ice_cat"][: len(p)], ("nivel",), ds, lat_da, lon_da, "nearest")
    axp.contourf(dist2d, fl_niveles, np.where(ice_cat >= 1, ice_cat, np.nan), levels=[0.5, 1.5, 2.5],
                 hatches=["...", "xxx"], colors="none", edgecolor="darkorange", linewidths=0.4)

    tb = interp_campo(dg["turb_bot"], ("capa",), ds, lat_da, lon_da, "linear")
    tt = interp_campo(dg["turb_top"], ("capa",), ds, lat_da, lon_da, "linear")
    tcat = interp_campo(dg["turb_cat"], ("capa",), ds, lat_da, lon_da, "nearest")
    fl_medio = (tb + tt) / 2
    dist_capas = np.tile(dist, (tcat.shape[0], 1))
    axp.contourf(dist_capas, fl_medio, np.where(tcat >= 2, tcat, np.nan), levels=[1.5, 2.5, 3.5],
                 hatches=["//", "\\\\"], colors="none", edgecolor="purple", linewidths=0.5)

    u = np.where(bajo_suelo, np.nan, perfil["u"].values) * KT
    v = np.where(bajo_suelo, np.nan, perfil["v"].values) * KT
    paso = max(1, len(dist) // 45)
    axp.barbs(dist2d[:, ::paso], fl_niveles[:, ::paso], u[:, ::paso], v[:, ::paso],
              length=5, linewidth=0.5, flip_barb=True)

    for nombre, d in etiquetas:
        axp.axvline(d, color="k", lw=0.5, ls=":")
        axp.text(d, 440, nombre, fontsize=8, ha="center", va="top", weight="bold",
                 bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1})
    axp.set_ylim(0, 450)
    axp.set_ylabel("FL (cientos de ft)")
    axp.set_title(
        "HR (verde), nube ≥50 % (gris), T (rojo, grueso 0 °C, azul -15 °C), "
        "engelamiento (naranjo: ... LGT, xxx MOD), turbulencia (morado: // MOD, \\\\ SEV), viento",
        fontsize=8.5, loc="left",
    )

    techo = interp_campo(dg["techo_ft"], (), ds, lat_da, lon_da, "linear") if dg["techo_ft"] is not None else np.full_like(dist, np.nan)
    vis = interp_campo(dg["vis"], (), ds, lat_da, lon_da, "linear") if dg["vis"] is not None else np.full_like(dist, np.nan)
    axs.plot(dist, techo, "m^-", ms=4, label="Techo (ft)")
    axs.set_ylabel("Techo (ft)", color="m")
    axs.set_ylim(0, 6000)
    axs2 = axs.twinx()
    axs2.plot(dist, vis, "k.-", ms=3, label="Vis (m)")
    axs2.axhline(cfg["set_fir"]["sfc_vis_m"], color="k", lw=0.4, ls=":")
    axs2.set_ylabel("Vis (m)", color="k")
    for nombre_f, campo, col, mk in (
        ("SH/TCU", dg["sh"], "#2ca02c", "s"), ("TS/CB", dg["ts"], "#d62728", "^"),
        ("Nieve", dg["nieve"], "c", "*"), ("FZ", dg["fz"], "#7b0099", "x"),
    ):
        flag = interp_campo(campo.astype(float), (), ds, lat_da, lon_da, "nearest") >= 0.5
        if flag.any():
            axs.scatter(dist[flag], np.full(flag.sum(), 200), marker=mk, color=col, s=25, label=nombre_f, zorder=5)
    for nombre, d in etiquetas:
        axs.axvline(d, color="k", lw=0.5, ls=":")
    axs.set_xlabel("Distancia a lo largo del eje SCHR-SCNT-SCCI-SCGZ-lat60 (NM)")
    axs.legend(loc="upper right", fontsize=6.5, ncol=6)

    corr = pd.Timestamp(ds.attrs["corrida"].replace(" UTC", ""))
    h = int(ds.attrs["plazo_h"])
    fig.suptitle(
        f"{ds.attrs['modelo'].upper()} | Corte FIR SCCZ | corrida {corr:%d/%m %HZ}  H+{h:02d}  "
        f"válido {corr + pd.Timedelta(hours=h):%a %d/%m %HZ}",
        fontsize=10, x=0.01, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / f"corte_fir_f{h:03d}.png", dpi=cfg["salida"]["dpi"])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--modelo", choices=["gfs", "ifs"], help="cambia el modelo de config.toml")
    ap.add_argument("--carpeta", default=None, help="carpeta de datos de una corrida")
    ap.add_argument("--plazos", nargs="*", type=int)
    a = ap.parse_args()

    cfg = comun.aplicar_modelo(comun.cargar_config(a.config), a.modelo)
    carpeta = Path(a.carpeta) if a.carpeta else comun.ultima_corrida_local(cfg)
    archivos = sorted(carpeta.glob("f*.nc"))
    if a.plazos is not None:
        archivos = [f for f in archivos if int(f.stem[1:]) in a.plazos]
    if not archivos:
        raise SystemExit(f"No hay archivos f*.nc en {carpeta}. Corre primero descargar.py")

    out = Path(cfg["salida"]["mapas"]) / carpeta.name / "set_fir"
    out.mkdir(parents=True, exist_ok=True)
    lat, lon, dist, etiquetas = ruta(cfg)

    for f in archivos:
        ds = xr.open_dataset(f).load()
        try:
            corte(ds, cfg, lat, lon, dist, etiquetas, out)
            print(f"{f.stem}: corte FIR listo")
        except Exception as e:
            print(f"  {f.stem}: ERROR {e}")
    print(f"Salida en {out}")


if __name__ == "__main__":
    main()
