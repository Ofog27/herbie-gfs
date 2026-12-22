"""Mapas aeronáuticos para la FIR SCCZ a partir de los NetCDF de descargar.py.

Uso:
    python mapas.py                         # última corrida descargada, todos los plazos y tipos
    python mapas.py --plazos 0 12 24        # solo esos plazos
    python mapas.py --tipos sup fl hielo    # solo esos tipos
    python mapas.py --carpeta datos/gfs_2026122106

Tipos:
    sup      PNM, viento 10 m y rachas (kt). Contorno 30 kt (umbral GAMET SFC WSPD)
    fl       viento (isotacas, barbas), temperatura y geopotencial por nivel (FL aprox.)
    nubes    nubosidad baja/media, techo (miles de ft) y visibilidad (categorías TAF)
    hielo    potencial de engelamiento (proxy T/HR) e isoterma 0 °C en ft
    cizalle  cizalle de bajo nivel (10 m vs 2000 ft AGL) y turbulencia Ellrod TI1 300-250 hPa
    precip   tasa de precipitación, nieve, lluvia engelante y CAPE
    humedad  HR 850 y 700 hPa con movimiento vertical en 700 hPa
    vort     vorticidad relativa 500 hPa (MetPy) y geopotencial, apoyo a ciclogénesis/vaguada
    niebla   HR 2 m, viento 10 m, razón de mezcla 2 m y potencial de niebla combinado (proxy)
    ts       potencial de TS/CB (CAPE + tasa de precipitación, mismo criterio que set_fir.py) y SH/TCU
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage

import comun
from comun import FT, KT
from set_fir import precip_flags

warnings.filterwarnings("ignore")
PC = ccrs.PlateCarree()
TIPOS = ["sup", "fl", "nubes", "hielo", "cizalle", "precip", "humedad", "frente", "vort", "niebla", "ts"]


# ------------------------------------------------------------- base


def base(cfg, n=1, figsize=(10, 6.8)):
    filas, cols = {1: (1, 1), 2: (1, 2), 4: (2, 2)}[n]
    fig, axs = plt.subplots(filas, cols, figsize=figsize, subplot_kw={"projection": PC}, squeeze=False)
    d = cfg["dominio"]
    for ax in axs.flat:
        ax.set_extent([d["lon_oeste"], d["lon_este"], d["lat_sur"], d["lat_norte"]], crs=PC)
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.4, linestyle=":")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5)
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 7}
        for a in cfg["aerodromos"]:
            ax.plot(a["lon"], a["lat"], "k^", ms=4, transform=PC)
            ax.text(a["lon"] + 0.3, a["lat"] + 0.2, a["icao"], fontsize=7, transform=PC, weight="bold")
    return fig, axs.flat


def titulo(fig, ds, texto):
    corr = pd.Timestamp(ds.attrs["corrida"].replace(" UTC", ""))
    h = int(ds.attrs["plazo_h"])
    val = corr + pd.Timedelta(hours=h)
    fig.suptitle(
        f"{ds.attrs['modelo'].upper()} | {texto}\n"
        f"Corrida {corr:%d/%m %HZ}  H+{h:02d}  Válido {val:%a %d/%m %HZ}",
        fontsize=10,
        x=0.02,
        ha="left",
    )


def barbas(ax, lon, lat, u, v, sep_grados=1.5, **kw):
    """Barbas cada ~sep_grados, sirve igual para GFS 0.25° e IFS 0.1°."""
    paso = max(1, int(round(sep_grados / abs(float(lat[1] - lat[0])))))
    s = slice(None, None, paso)
    ax.barbs(
        lon[s], lat[s], (u * KT)[s, s], (v * KT)[s, s],
        length=5, linewidth=0.5, transform=PC, flip_barb=True, **kw,
    )


def guardar(fig, ruta, dpi):
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ruta, dpi=dpi)
    plt.close(fig)


# ------------------------------------------------------------- mapas


def mapa_sup(ds, cfg, out):
    fig, (ax,) = base(cfg)
    lon, lat = ds.longitude.values, ds.latitude.values
    racha = ds["racha"] * KT if "racha" in ds else comun.viento_kt(ds.u10, ds.v10)
    cf = ax.contourf(lon, lat, racha, levels=np.arange(15, 85, 5), cmap="YlOrRd", extend="max", transform=PC)
    fig.colorbar(cf, ax=ax, shrink=0.7, label="Racha superficie (kt)")
    ff = comun.viento_kt(ds.u10, ds.v10)
    ax.contour(lon, lat, ff, levels=[30], colors="purple", linewidths=1.2, transform=PC)
    pnm = ds["pnm"] / 100
    cs = ax.contour(lon, lat, pnm, levels=np.arange(940, 1052, 2), colors="k", linewidths=0.7, transform=PC)
    ax.clabel(cs, fmt="%d", fontsize=7)
    barbas(ax, lon, lat, ds.u10.values, ds.v10.values)
    titulo(fig, ds, "PNM (hPa), viento 10 m (kt), rachas; morado = viento medio 30 kt")
    guardar(fig, out / "sup.png", cfg["salida"]["dpi"])


def mapa_fl(ds, cfg, out):
    lon, lat = ds.longitude.values, ds.latitude.values
    for p in cfg["niveles"]["mapas"]:
        if p not in ds.isobaricInhPa.values:
            continue
        d = ds.sel(isobaricInhPa=p)
        fl = comun.pres_a_fl(p)
        fig, (ax,) = base(cfg)
        ff = comun.viento_kt(d.u, d.v)
        tope = 200 if p <= 300 else 120
        cf = ax.contourf(lon, lat, ff, levels=np.arange(20, tope + 1, 10), cmap="BuPu", extend="max", transform=PC)
        fig.colorbar(cf, ax=ax, shrink=0.7, label="Viento (kt)")
        tc = d.t - 273.15
        paso_t = 2 if p >= 500 else 5
        ini = np.floor(float(tc.min()) / paso_t) * paso_t
        lv = np.arange(ini, np.ceil(float(tc.max())) + 1, paso_t)
        ct = ax.contour(lon, lat, tc, levels=lv, colors="red", linewidths=0.6, transform=PC)
        ax.clabel(ct, fmt="%d", fontsize=6)
        if p >= 500:
            ax.contour(lon, lat, tc, levels=[0], colors="red", linewidths=1.6, transform=PC)
        cz = ax.contour(lon, lat, d.gh / 10, levels=np.arange(0, 1300, 3 if p >= 700 else 6),
                        colors="k", linewidths=0.8, transform=PC)
        ax.clabel(cz, fmt="%d", fontsize=6)
        barbas(ax, lon, lat, d.u.values, d.v.values)
        titulo(fig, ds, f"{p} hPa (~FL{fl:03d}): viento (kt), T (°C, rojo), geopotencial (dam)")
        guardar(fig, out / f"fl{fl:03d}_{p}hPa.png", cfg["salida"]["dpi"])


def mapa_nubes(ds, cfg, out):
    lon, lat = ds.longitude.values, ds.latitude.values
    fig, axs = base(cfg, n=4, figsize=(15, 9.5))
    axs = list(axs)
    pct = np.arange(10, 101, 10)
    for ax, v, txt in ((axs[0], "nube_baja", "Nubosidad baja (%)"), (axs[1], "nube_media", "Nubosidad media (%)")):
        if v in ds:
            cf = ax.contourf(lon, lat, ds[v], levels=pct, cmap="Greys", transform=PC)
            fig.colorbar(cf, ax=ax, shrink=0.7, label=txt)
        else:
            ax.set_title(f"{txt}: sin dato en este plazo", fontsize=8)
    cats_techo = [0, 0.2, 0.5, 1, 1.5, 3, 5]
    cmap = mcolors.ListedColormap(["#7b0099", "#d7191c", "#fdae61", "#ffff80", "#a6d96a", "#d0f0d0"])
    if "techo" in ds:
        techo_ft = ds["techo"] * FT
        techo = (techo_ft / 1000).where(techo_ft < 20000)
        cf = axs[2].contourf(lon, lat, techo, levels=cats_techo, cmap=cmap, transform=PC)
        fig.colorbar(cf, ax=axs[2], shrink=0.7, label="Techo (miles de ft)")
    cats_vis = [0, 800, 1500, 3000, 5000, 8000]
    cmapv = mcolors.ListedColormap(["#7b0099", "#d7191c", "#fdae61", "#ffff80", "#d0f0d0"])
    if "vis" in ds:
        cf = axs[3].contourf(lon, lat, ds["vis"].where(ds["vis"] < 8000), levels=cats_vis, cmap=cmapv, transform=PC)
        fig.colorbar(cf, ax=axs[3], shrink=0.7, label="Visibilidad (m)")
    titulo(fig, ds, "Nubosidad baja y media, techo (miles de ft) y visibilidad (m), categorías TAF")
    guardar(fig, out / "nubes_vis.png", cfg["salida"]["dpi"])


def mapa_hielo(ds, cfg, out):
    e = cfg["engelamiento"]
    lon, lat = ds.longitude.values, ds.latitude.values
    fig, (ax,) = base(cfg)
    hr, lev = comun.potencial_engelamiento(ds, e["t_max_c"], e["t_min_c"], e["hr_min"], e.get("nube_min", 50.0))
    cf = ax.contourf(lon, lat, hr, levels=np.arange(e["hr_min"], 101, 2.5), cmap="Blues", transform=PC)
    fig.colorbar(cf, ax=ax, shrink=0.7, label=f"HR máx. con {e['t_min_c']:.0f}≤T≤{e['t_max_c']:.0f} °C (%)")
    if "iso0" in ds:
        iso = ds["iso0"] * FT
        ci = ax.contour(lon, lat, iso, levels=np.arange(0, 16001, 1000), colors="darkorange",
                        linewidths=0.9, transform=PC)
        ax.clabel(ci, fmt=lambda x: f"{x/100:.0f}", fontsize=6)
    if "cfrzr" in ds and float(ds["cfrzr"].max()) > 0:
        ax.contourf(lon, lat, ds["cfrzr"], levels=[0.5, 1.5], colors="none", hatches=["xxx"], transform=PC)
    titulo(fig, ds, "Potencial de engelamiento (nube + T/HR) e isoterma 0 °C (FL, naranjo); xxx = lluvia engelante")
    guardar(fig, out / "engelamiento.png", cfg["salida"]["dpi"])


def mapa_cizalle(ds, cfg, out):
    c = cfg["cizalle"]
    lon, lat = ds.longitude.values, ds.latitude.values
    fig, axs = base(cfg, n=2, figsize=(17, 5.6))
    axs = list(axs)
    ws = comun.cizalle_bajo_nivel(ds, c["altura_llws_ft"])
    if ws is not None:
        cf = axs[0].contourf(lon, lat, ws, levels=np.arange(5, 61, 5), cmap="magma_r", extend="max", transform=PC)
        fig.colorbar(cf, ax=axs[0], shrink=0.7, label=f"|ΔV| 10 m - {c['altura_llws_ft']} ft AGL (kt)")
        axs[0].contour(lon, lat, ws, levels=[c["umbral_llws_kt"]], colors="cyan", linewidths=1.2, transform=PC)
    axs[0].set_title(f"Cizalle bajo nivel (cian = {c['umbral_llws_kt']} kt)", fontsize=9)
    ti = comun.ellrod_ti1(ds, 300, 250)
    if ti is not None:
        cf = axs[1].contourf(lon, lat, ti, levels=[4, 8, 12, 16, 24], cmap="OrRd", extend="max", transform=PC)
        fig.colorbar(cf, ax=axs[1], shrink=0.7, label="Ellrod TI1 (x1e-7 s⁻²)")
        d = ds.sel(isobaricInhPa=250)
        axs[1].contour(lon, lat, comun.viento_kt(d.u, d.v), levels=[80, 100, 120, 140], colors="k",
                       linewidths=0.5, transform=PC)
    axs[1].set_title("Turbulencia CAT 300-250 hPa (~FL300-340); negro = isotacas 250 hPa", fontsize=9)
    titulo(fig, ds, "Cizalle y turbulencia")
    guardar(fig, out / "cizalle_turb.png", cfg["salida"]["dpi"])


def mapa_precip(ds, cfg, out):
    lon, lat = ds.longitude.values, ds.latitude.values
    fig, (ax,) = base(cfg)
    if "prate" in ds:
        mmh = ds["prate"] * 3600
        cf = ax.contourf(lon, lat, mmh, levels=[0.1, 0.5, 1, 2, 4, 8, 16], cmap="GnBu", extend="max", transform=PC)
        fig.colorbar(cf, ax=ax, shrink=0.7, label="Precipitación (mm/h)")
    if "csnow" in ds and float(ds["csnow"].max()) > 0:
        ax.contourf(lon, lat, ds["csnow"], levels=[0.5, 1.5], colors="none", hatches=["..."], transform=PC)
    if "cfrzr" in ds and float(ds["cfrzr"].max()) > 0:
        ax.contourf(lon, lat, ds["cfrzr"], levels=[0.5, 1.5], colors="none", hatches=["xxx"], transform=PC)
    if "cape" in ds:
        cc = ax.contour(lon, lat, ds["cape"], levels=[100, 250, 500, 1000], colors="red", linewidths=0.8, transform=PC)
        ax.clabel(cc, fmt="%d", fontsize=6)
    titulo(fig, ds, "Precipitación (mm/h), ... = nieve, xxx = lluvia engelante, CAPE (J/kg, rojo)")
    guardar(fig, out / "precip_cape.png", cfg["salida"]["dpi"])


def mapa_humedad(ds, cfg, out):
    lon, lat = ds.longitude.values, ds.latitude.values
    fig, axs = base(cfg, n=2, figsize=(17, 5.6))
    for ax, p in zip(axs, (850, 700)):
        if p not in ds.isobaricInhPa.values:
            continue
        d = ds.sel(isobaricInhPa=p)
        cf = ax.contourf(lon, lat, d.r, levels=[50, 70, 80, 90, 95, 100], cmap="Greens", transform=PC)
        fig.colorbar(cf, ax=ax, shrink=0.7, label="HR (%)")
        if "w" in d:
            ax.contour(lon, lat, d.w, levels=[-1.0, -0.6, -0.3], colors="blue", linewidths=0.7, transform=PC)
        ax.set_title(f"HR {p} hPa (~FL{comun.pres_a_fl(p):03d}); azul = ascenso (Pa/s)", fontsize=9)
    titulo(fig, ds, "Humedad en niveles bajos y medios")
    guardar(fig, out / "humedad.png", cfg["salida"]["dpi"])


def mapa_frente(ds, cfg, out):
    lon, lat = ds.longitude.values, ds.latitude.values
    fig, (ax,) = base(cfg)
    if "gh" in ds and {500, 1000}.issubset(set(ds.isobaricInhPa.values.astype(int))):
        esp = (ds["gh"].sel(isobaricInhPa=500) - ds["gh"].sel(isobaricInhPa=1000)) / 10.0  # dam
        for n in np.arange(468, 601, 6):
            if n == 540:
                continue
            ce = ax.contour(lon, lat, esp, levels=[n], colors="red" if n >= 540 else "blue",
                             linewidths=0.6, linestyles="--", transform=PC)
            ax.clabel(ce, fmt="%d", fontsize=5.5)
        c540 = ax.contour(lon, lat, esp, levels=[540], colors="k", linewidths=1.6, transform=PC)
        ax.clabel(c540, fmt="%d", fontsize=6.5)
    tipos = [("crain", "Lluvia", "#2ca02c"), ("csnow", "Nieve", "#7fd1f0"),
             ("cicep", "Granizo/aguanieve", "#9b59b6"), ("cfrzr", "Lluvia engelante", "#d62728")]
    parches = []
    if "prate" in ds:
        mmh = ds["prate"] * 3600
        for v, nombre, col in tipos:
            if v in ds and float(ds[v].max()) > 0:
                campo = mmh.where(ds[v] > 0.5)
                ax.contourf(lon, lat, campo, levels=[0.1, 1, 2, 4, 8, 16],
                            colors=[col] * 5, alpha=0.75, extend="max", transform=PC)
                parches.append(mpatches.Patch(color=col, label=nombre))
    if parches:
        ax.legend(handles=parches, loc="lower left", fontsize=6.5)
    if "pnm" in ds:
        pnm = ds["pnm"] / 100
        cs = ax.contour(lon, lat, pnm, levels=np.arange(940, 1052, 4), colors="k", linewidths=0.6, transform=PC)
        ax.clabel(cs, fmt="%d", fontsize=6)
        tam = max(3, int(round(5.0 / abs(float(lat[1] - lat[0])))))
        p = pnm.values
        es_min, es_max = ndimage.minimum_filter(p, size=tam) == p, ndimage.maximum_filter(p, size=tam) == p
        d = cfg["dominio"]
        dentro = ((lat >= d["lat_sur"])[:, None] & (lat <= d["lat_norte"])[:, None]
                  & (lon >= d["lon_oeste"])[None, :] & (lon <= d["lon_este"])[None, :])
        for j in range(p.shape[0]):
            for i in range(p.shape[1]):
                if not dentro[j, i]:
                    continue
                if es_min[j, i]:
                    ax.text(lon[i], lat[j], "L", color="red", fontsize=13, weight="bold", ha="center",
                            transform=PC, clip_on=True)
                elif es_max[j, i]:
                    ax.text(lon[i], lat[j], "H", color="blue", fontsize=13, weight="bold", ha="center",
                            transform=PC, clip_on=True)
    titulo(fig, ds, "Espesor 1000-500 hPa (dam, negro=540), tipo de precipitación y PNM; paso de banda frontal (proxy)")
    guardar(fig, out / "frente.png", cfg["salida"]["dpi"])


def mapa_vort(ds, cfg, out, p=500):
    if p not in ds.isobaricInhPa.values:
        return
    vort = comun.vorticidad_rel(ds, p)
    if vort is None:
        return
    lon, lat = ds.longitude.values, ds.latitude.values
    fig, (ax,) = base(cfg)
    lv = np.arange(-24, 25, 4)
    cf = ax.contourf(lon, lat, vort, levels=lv, cmap="RdBu_r", extend="both", transform=PC)
    fig.colorbar(cf, ax=ax, shrink=0.7, label=f"Vorticidad relativa {p} hPa (x1e-5 s⁻¹)")
    d = ds.sel(isobaricInhPa=p)
    cz = ax.contour(lon, lat, d.gh / 10, levels=np.arange(0, 1300, 3), colors="k", linewidths=0.8, transform=PC)
    ax.clabel(cz, fmt="%d", fontsize=6)
    fl = comun.pres_a_fl(p)
    titulo(
        fig, ds,
        f"Vorticidad relativa {p} hPa (~FL{fl:03d}, x1e-5 s⁻¹; en HS ciclónico = negativo) y geopotencial (dam)",
    )
    guardar(fig, out / f"vort{p}hpa.png", cfg["salida"]["dpi"])


def mapa_ts(ds, cfg, out):
    c = cfg["set_fir"]
    lon, lat = ds.longitude.values, ds.latitude.values
    _nieve, _fz, sh, ts = precip_flags(ds, c)
    fig, (ax,) = base(cfg)
    if "cape" in ds:
        cf = ax.contourf(lon, lat, ds["cape"], levels=[0, 100, 250, 500, 1000, 2000, 4000],
                          cmap="YlOrRd", extend="max", transform=PC)
        fig.colorbar(cf, ax=ax, shrink=0.7, label="CAPE (J/kg)")
    if ts.any():
        ax.contourf(lon, lat, ts.astype(float), levels=[0.5, 1.5], colors=["#7b0099"], alpha=0.75, transform=PC)
    if (sh & ~ts).any():
        ax.contourf(lon, lat, (sh & ~ts).astype(float), levels=[0.5, 1.5], colors=["#2ca02c"], alpha=0.55, transform=PC)
    if "prate" in ds:
        mmh = ds["prate"] * 3600
        ax.contour(lon, lat, mmh, levels=[c["ts_mmh"]], colors="k", linewidths=0.7, linestyles="--", transform=PC)
    titulo(
        fig, ds,
        f"Potencial de TS/CB (morado: CAPE≥{c['ts_cape']} J/kg y precip≥{c['ts_mmh']} mm/h) y SH/TCU (verde); "
        "línea negra = umbral de precipitación; proxy, sin calibrar",
    )
    guardar(fig, out / "ts.png", cfg["salida"]["dpi"])


def mapa_niebla(ds, cfg, out):
    hr2m, mezcla2m = comun.humedad_mezcla_2m(ds)
    if hr2m is None:
        return
    lon, lat = ds.longitude.values, ds.latitude.values
    ff10 = comun.viento_kt(ds.u10, ds.v10) if "u10" in ds and "v10" in ds else None
    fig, axs = base(cfg, n=4, figsize=(15, 9.5))
    axs = list(axs)

    cf = axs[0].contourf(lon, lat, hr2m, levels=np.arange(50, 101, 5), cmap="GnBu", extend="min", transform=PC)
    fig.colorbar(cf, ax=axs[0], shrink=0.7, label="HR 2 m (%)")
    axs[0].contour(lon, lat, hr2m, levels=[95], colors="blue", linewidths=1.2, transform=PC)
    axs[0].set_title("Humedad relativa 2 m", fontsize=9)

    if ff10 is not None:
        cf1 = axs[1].contourf(lon, lat, ff10, levels=np.arange(0, 31, 3), cmap="YlGnBu_r", extend="max", transform=PC)
        fig.colorbar(cf1, ax=axs[1], shrink=0.7, label="Viento 10 m (kt)")
        axs[1].contour(lon, lat, ff10, levels=[8], colors="red", linewidths=1.2, transform=PC)
        barbas(axs[1], lon, lat, ds.u10.values, ds.v10.values)
    axs[1].set_title("Viento 10 m (calmo <8 kt favorece niebla de radiación)", fontsize=8)

    cf2 = axs[2].contourf(lon, lat, mezcla2m, levels=np.arange(0, 12.1, 1), cmap="BuGn", extend="max", transform=PC)
    fig.colorbar(cf2, ax=axs[2], shrink=0.7, label="Razón de mezcla 2 m (g/kg)")
    axs[2].set_title("Razón de mezcla 2 m", fontsize=9)

    viento_ok = ff10 <= 8 if ff10 is not None else xr.ones_like(hr2m, dtype=bool)
    pot = ((hr2m >= 95) & viento_ok & (mezcla2m >= 1.5)).astype(int)
    cmap_pot = mcolors.ListedColormap(["#ffffff", "#2b6cb0"])
    axs[3].contourf(lon, lat, pot, levels=[-0.5, 0.5, 1.5], cmap=cmap_pot, transform=PC)
    axs[3].set_title("Potencial de niebla (HR≥95%, viento≤8kt, mezcla≥1.5 g/kg)", fontsize=8)

    titulo(fig, ds, "Niebla: HR 2 m, viento 10 m, razón de mezcla 2 m y potencial combinado (proxy, sin calibrar)")
    guardar(fig, out / "niebla.png", cfg["salida"]["dpi"])


FUNCS = {
    "sup": mapa_sup, "fl": mapa_fl, "nubes": mapa_nubes, "hielo": mapa_hielo,
    "cizalle": mapa_cizalle, "precip": mapa_precip, "humedad": mapa_humedad,
    "frente": mapa_frente, "vort": mapa_vort, "niebla": mapa_niebla, "ts": mapa_ts,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--modelo", choices=["gfs", "ifs"], help="cambia el modelo de config.toml")
    ap.add_argument("--carpeta", default=None, help="carpeta de datos de una corrida")
    ap.add_argument("--plazos", nargs="*", type=int)
    ap.add_argument("--tipos", nargs="*", choices=TIPOS, default=TIPOS)
    a = ap.parse_args()

    cfg = comun.aplicar_modelo(comun.cargar_config(a.config), a.modelo)
    carpeta = Path(a.carpeta) if a.carpeta else comun.ultima_corrida_local(cfg)
    archivos = sorted(carpeta.glob("f*.nc"))
    if a.plazos is not None:
        archivos = [f for f in archivos if int(f.stem[1:]) in a.plazos]
    if not archivos:
        raise SystemExit(f"No hay archivos f*.nc en {carpeta}. Corre primero descargar.py")
    raiz = Path(cfg["salida"]["mapas"]) / carpeta.name
    for f in archivos:
        ds = xr.open_dataset(f).load()
        out = raiz / f.stem
        out.mkdir(parents=True, exist_ok=True)
        for t in a.tipos:
            try:
                FUNCS[t](ds, cfg, out)
            except Exception as e:  # un mapa fallido no detiene el resto
                print(f"  {f.stem} {t}: ERROR {e}")
        print(f"{f.stem}: mapas en {out}")


if __name__ == "__main__":
    main()
