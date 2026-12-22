"""Meteogramas, cortes tiempo-altura, Skew-T y CSV en SCCI, SCNT, SCFM y SCGZ.

Uso:
    python meteogramas.py                    # última corrida descargada
    python meteogramas.py --carpeta datos/gfs_2026122106
    python meteogramas.py --icao SCCI SCGZ

Salida en salida/<corrida>/aerodromos/:
    meteograma_<ICAO>.png   viento/racha, T/Td, iso 0 °C, nubes, techo, vis, precip, PNM, cizalle
    corte_<ICAO>.png        tiempo-altura: HR, nubosidad, isotermas y viento (tipo WINGRIDDS/BUFKIT)
    skewt_<ICAO>_fXXX.png   sondeo del modelo en los plazos de config (skewt_plazos_h)
    skewt_bn_<ICAO>_fXXX.png  mismo sondeo recortado a <5000 ft AGL (capa límite, niebla/inversión)
    taf_<ICAO>.txt          borrador de TAF simplificado (NO oficial, ver taf_propuesto())
    <ICAO>.csv              serie por plazo, lista para tu flujo de borradores TAF
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import metpy.calc as mpcalc
import numpy as np
import pandas as pd
import xarray as xr
from metpy.plots import SkewT
from metpy.units import units

import comun
from comun import FT, KT

warnings.filterwarnings("ignore")


def punto_de_ds(ds, cfg, aerodromos):
    """Interpola el Dataset de un solo plazo a cada aeródromo.

    Devuelve {ICAO: Dataset de 1 punto, dim valid_time}. No toca disco: la
    usan tanto serie() (modo standalone, leyendo NetCDF) como procesar.py
    (fusión descarga+mapas, con el Dataset ya en memoria).
    """
    c = cfg["cizalle"]
    metodo = cfg["salida"].get("metodo_punto", "linear")
    ws = comun.cizalle_bajo_nivel(ds, c["altura_llws_ft"])
    if ws is not None:
        ds = ds.copy()  # copia superficial: no pisa el Dataset del que viene (lo usan mapas/corte_fir)
        ds["llws"] = ws
    vt = pd.Timestamp(ds.attrs["valida"].replace(" UTC", ""))
    out = {}
    for a in aerodromos:
        p = comun.interp_punto(ds, a["lat"], a["lon"], metodo)
        p = p.drop_vars([c for c in ("time", "step", "valid_time", "latitude", "longitude") if c in p.coords])
        p = p.expand_dims(valid_time=[vt]).assign_coords(plazo=("valid_time", [int(ds.attrs["plazo_h"])]))
        out[a["icao"]] = p
    return out


def serie(archivos, cfg, aerodromos):
    """Devuelve {ICAO: Dataset con dim valid_time} interpolado al aeródromo.

    Lee los NetCDF del disco: para uso standalone de este script.
    """
    puntos = {a["icao"]: [] for a in aerodromos}
    for f in archivos:
        ds = xr.open_dataset(f).load()
        for icao, p in punto_de_ds(ds, cfg, aerodromos).items():
            puntos[icao].append(p)
    return {k: xr.concat(v, "valid_time") for k, v in puntos.items() if v}


def ejes_tiempo(ax):
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%HZ"))
    ax.grid(alpha=0.3)


def meteograma(s, a, attrs, out):
    t = s.valid_time.values
    fig, axs = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    # 1 viento
    ax = axs[0]
    ff = comun.viento_kt(s.u10, s.v10)
    ax.plot(t, ff, "b-o", ms=3, label="Viento 10 m")
    if "racha" in s:
        ax.plot(t, s.racha * KT, "r--", label="Racha")
    ax.axhline(25, color="gray", lw=0.6, ls=":")
    ymax = float(max(ff.max(), (s.racha * KT).max() if "racha" in s else 0)) + 12
    ax.set_ylim(0, ymax)
    ax.barbs(t, np.full(len(t), ymax - 5), s.u10 * KT, s.v10 * KT, length=6, flip_barb=True, lw=0.6)
    ax.set_ylabel("kt")
    ax.legend(loc="upper left", fontsize=8)
    # 2 temperatura
    ax = axs[1]
    ax.plot(t, s.t2m - 273.15, "r-", label="T 2 m")
    ax.plot(t, s.td2m - 273.15, "g-", label="Td 2 m")
    ax.set_ylabel("°C")
    ax.legend(loc="upper left", fontsize=8)
    if "iso0" in s:
        ax2 = ax.twinx()
        ax2.plot(t, s.iso0 * FT, color="darkorange", ls="--", label="Iso 0 °C")
        ax2.set_ylabel("Iso 0 °C (ft)", color="darkorange")
    # 3 nubes y techo
    ax = axs[2]
    for v, col, lab in (("nube_baja", "k", "Baja"), ("nube_media", "gray", "Media"), ("nube_alta", "lightblue", "Alta")):
        if v in s:
            ax.plot(t, s[v], color=col, marker="s", ms=3, label=lab)
    ax.set_ylim(-5, 105)
    ax.set_ylabel("Nubes (%)")
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    if "techo" in s:
        ax2 = ax.twinx()
        techo = (s.techo * FT).where(s.techo < 20000)
        ax2.plot(t, techo, "m^", ms=5)
        ax2.set_yscale("log")
        ax2.set_ylim(100, 20000)
        for y in (500, 1000, 1500, 3000):
            ax2.axhline(y, color="m", lw=0.4, ls=":")
        ax2.set_ylabel("Techo (ft)", color="m")
    # 4 visibilidad y precipitación
    ax = axs[3]
    if "prate" in s:
        mmh = s.prate * 3600
        col = np.where(s.csnow.values > 0.5, "c", "g") if "csnow" in s else "g"
        ax.bar(t, mmh, width=0.08, color=col)
    ax.set_ylabel("Precip (mm/h)\nverde lluvia, cian nieve")
    if "vis" in s:
        ax2 = ax.twinx()
        ax2.plot(t, s.vis.clip(max=10000), "k-", lw=1)
        ax2.set_ylim(0, 10500)
        ax2.axhline(5000, color="k", lw=0.4, ls=":")
        ax2.set_ylabel("Vis (m)")
    # 5 presión y cizalle
    ax = axs[4]
    ax.plot(t, s.pnm / 100, "k-")
    ax.set_ylabel("PNM (hPa)")
    if "llws" in s:
        ax2 = ax.twinx()
        ax2.plot(t, s.llws, color="purple", marker=".", label="Cizalle 10 m-2000 ft")
        ax2.set_ylabel("Cizalle (kt)", color="purple")
    for ax in axs:
        ejes_tiempo(ax)
    fig.suptitle(
        f"{a['icao']} {a['nombre']} | {attrs['modelo'].upper()} corrida {attrs['corrida']}",
        fontsize=11, x=0.02, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / f"meteograma_{a['icao']}.png", dpi=110)
    plt.close(fig)


def corte(s, a, attrs, out, p_tope=300):
    s = s.sel(isobaricInhPa=s.isobaricInhPa[s.isobaricInhPa >= p_tope])
    t = s.valid_time.values
    p = s.isobaricInhPa.values
    bajo_suelo = s.isobaricInhPa * 100 > s.psfc if "psfc" in s else xr.zeros_like(s.t, dtype=bool)
    r = s.r.where(~bajo_suelo).transpose("isobaricInhPa", "valid_time")
    tc = (s.t - 273.15).where(~bajo_suelo).transpose("isobaricInhPa", "valid_time")
    fig, ax = plt.subplots(figsize=(12, 6))
    cf = ax.contourf(t, p, r, levels=[70, 80, 90, 95, 100], cmap="Greens")
    fig.colorbar(cf, ax=ax, pad=0.08, label="HR (%)")
    if "tcc" in s:
        nub = s.tcc.where(~bajo_suelo).transpose("isobaricInhPa", "valid_time")
        ax.contour(t, p, nub, levels=[50], colors="gray", linewidths=1.2, linestyles="-")
    ci = ax.contour(t, p, tc, levels=np.arange(-60, 21, 5), colors="red", linewidths=0.6)
    ax.clabel(ci, fmt="%d", fontsize=7)
    ax.contour(t, p, tc, levels=[0], colors="red", linewidths=2)
    ax.contour(t, p, tc, levels=[-15], colors="blue", linewidths=1.2, linestyles="--")
    u = (s.u * KT).where(~bajo_suelo).transpose("isobaricInhPa", "valid_time")
    v = (s.v * KT).where(~bajo_suelo).transpose("isobaricInhPa", "valid_time")
    tt, pp = np.meshgrid(t, p)
    ax.barbs(tt, pp, u, v, length=5.5, lw=0.5, flip_barb=True)
    ax.set_yscale("log")
    ax.set_ylim(max(p) + 10, p_tope)
    ax.set_yticks(p)
    ax.set_yticklabels([str(int(x)) for x in p], fontsize=7)
    ax.set_ylabel("hPa")
    sec = ax.secondary_yaxis("right", functions=(lambda x: x, lambda x: x))
    sec.set_yticks(p)
    sec.set_yticklabels([f"FL{comun.pres_a_fl(x):03d}" for x in p], fontsize=7)
    ejes_tiempo(ax)
    ax.set_title(
        f"{a['icao']} {a['nombre']} | corte tiempo-altura {attrs['modelo'].upper()} {attrs['corrida']}\n"
        "verde HR, gris nube ≥50 %, rojo T (grueso 0 °C), azul -15 °C",
        fontsize=10, loc="left",
    )
    fig.tight_layout()
    fig.savefig(out / f"corte_{a['icao']}.png", dpi=110)
    plt.close(fig)


def skewt(s, a, attrs, out, plazo):
    sel = s.where(s.plazo == plazo, drop=True)
    if sel.sizes.get("valid_time", 0) == 0:
        return
    d = sel.isel(valid_time=0)
    sobre = (d.isobaricInhPa * 100 < d.psfc).values if "psfc" in d else np.ones(d.sizes["isobaricInhPa"], bool)
    p = d.isobaricInhPa.values[sobre] * units.hPa
    T = (d.t.values[sobre] * units.K).to("degC")
    Td = mpcalc.dewpoint_from_relative_humidity(T, d.r.values[sobre] * units.percent)
    fig = plt.figure(figsize=(7, 8))
    sk = SkewT(fig, rotation=45)
    sk.plot(p, T, "r", lw=2)
    sk.plot(p, Td, "g", lw=2)
    sk.plot_barbs(p, d.u.values[sobre] * KT * units.knot, d.v.values[sobre] * KT * units.knot, flip_barb=True)
    sk.plot_dry_adiabats(alpha=0.3)
    sk.plot_moist_adiabats(alpha=0.3)
    sk.plot_mixing_lines(alpha=0.3)
    sk.ax.axvline(0, color="c", ls="--", lw=1)
    sk.ax.axvline(-15, color="b", ls=":", lw=1)
    lcl_p, lcl_t = mpcalc.lcl(p[0], T[0], Td[0])
    perfil = mpcalc.parcel_profile(p, T[0], Td[0]).to("degC")
    sk.plot(p, perfil, "k", lw=1, ls="--")
    sk.plot(lcl_p, lcl_t, "ko", ms=5)
    sk.ax.set_ylim(1030, 250)
    sk.ax.set_xlabel("°C")
    sk.ax.set_ylabel("hPa")
    sk.ax.set_xlim(-40, 25)
    vt = pd.Timestamp(d.valid_time.values)
    cape = f"  CAPE modelo {float(d.cape):.0f} J/kg" if "cape" in d else ""
    sk.ax.set_title(
        f"{a['icao']} {a['nombre']} | {attrs['modelo'].upper()} {attrs['corrida']} H+{plazo:02d}\n"
        f"Válido {vt:%d/%m %HZ}. LCL {lcl_p.m:.0f} hPa.{cape}",
        fontsize=9, loc="left",
    )
    fig.savefig(out / f"skewt_{a['icao']}_f{plazo:03d}.png", dpi=110)
    plt.close(fig)


def skewt_bajo_nivel(s, a, attrs, out, plazo, techo_ft=5000.0):
    """Skew-T de bajo nivel (<techo_ft AGL): mismo sondeo, recortado y con ejes
    ampliados para ver mejor la capa límite (inversiones, saturación, niebla).
    """
    sel = s.where(s.plazo == plazo, drop=True)
    if sel.sizes.get("valid_time", 0) == 0:
        return
    d = sel.isel(valid_time=0)
    elev_m = a["elev_ft"] / FT
    agl_m = d.gh.values - elev_m
    sobre = (agl_m >= -10) & (agl_m <= techo_ft / FT)
    if sobre.sum() < 2:
        return
    orden = np.argsort(-d.isobaricInhPa.values[sobre])
    p = d.isobaricInhPa.values[sobre][orden] * units.hPa
    T = (d.t.values[sobre][orden] * units.K).to("degC")
    Td = mpcalc.dewpoint_from_relative_humidity(T, d.r.values[sobre][orden] * units.percent)
    u = d.u.values[sobre][orden] * KT * units.knot
    v = d.v.values[sobre][orden] * KT * units.knot
    fig = plt.figure(figsize=(5.5, 4.6))
    sk = SkewT(fig, rotation=20)
    sk.plot(p, T, "r", lw=2.2, marker="o", ms=4)
    sk.plot(p, Td, "g", lw=2.2, marker="o", ms=4)
    sk.plot_barbs(p, u, v, flip_barb=True)
    sk.plot_dry_adiabats(alpha=0.25)
    sk.plot_moist_adiabats(alpha=0.25)
    sk.ax.axvline(0, color="c", ls="--", lw=1)
    lcl_p, lcl_t = mpcalc.lcl(p[0], T[0], Td[0])
    sk.plot(lcl_p, lcl_t, "ko", ms=6)
    sk.ax.set_ylim(float(p[0].m) + 5, float(p[-1].m) - 5)
    tmin = float(min(T.m.min(), Td.m.min())) - 2
    tmax = float(T.m.max()) + 4
    sk.ax.set_xlim(tmin, tmax)
    sk.ax.set_xlabel("°C")
    sk.ax.set_ylabel("hPa")
    inversion = bool(len(T.m) > 1 and T.m[1] > T.m[0] + 0.5)
    vt = pd.Timestamp(d.valid_time.values)
    sk.ax.set_title(
        f"{a['icao']} {a['nombre']} | bajo nivel (<{techo_ft:.0f} ft AGL) | {attrs['modelo'].upper()} "
        f"{attrs['corrida']} H+{plazo:02d}\nVálido {vt:%d/%m %HZ}. LCL {lcl_p.m:.0f} hPa."
        + (" Inversión en superficie." if inversion else ""),
        fontsize=8.5, loc="left",
    )
    fig.savefig(out / f"skewt_bn_{a['icao']}_f{plazo:03d}.png", dpi=110)
    plt.close(fig)


# -------------------------------------------------------- TAF propuesto


def _categoria_vis(v):
    for limite in (800, 1500, 3000, 5000, 8000):
        if v < limite:
            return limite
    return 9999


def _categoria_techo(ft):
    if ft is None or not np.isfinite(ft):
        return None
    for limite in (200, 500, 1000, 1500, 3000, 5000):
        if ft < limite:
            return limite
    return None


def _cobertura(pct):
    if pct is None:
        return "FEW"
    if pct >= 85:
        return "OVC"
    if pct >= 50:
        return "BKN"
    if pct >= 25:
        return "SCT"
    return "FEW"


def _wx(precip_mmh, nieve, fz, ts, sh):
    if fz and precip_mmh >= 0.05:
        return "FZRA"
    if ts:
        return "TSRA"
    if nieve and precip_mmh >= 0.1:
        return "SN" if precip_mmh >= 1.0 else "-SN"
    if sh:
        return "SHRA"
    if precip_mmh >= 0.1:
        return "RA" if precip_mmh >= 1.0 else "-RA"
    return ""


def _fila_taf(d, c):
    ff_raw = float(comun.viento_kt(d.u10, d.v10))
    dir_raw = float(comun.direccion(d.u10, d.v10))
    racha_raw = float(d.racha * KT) if "racha" in d else None
    ff = int(round(ff_raw / 5.0) * 5)
    dir_ = int(round(dir_raw / 10.0) * 10) % 360 or 360
    racha = int(round(racha_raw / 5.0) * 5) if (racha_raw is not None and racha_raw - ff_raw >= 10) else None
    vis_raw = float(d.vis) if "vis" in d else 9999.0
    nube_baja = float(d.nube_baja) if "nube_baja" in d else None
    nube_media = float(d.nube_media) if "nube_media" in d else None
    nubes = [x for x in (nube_baja, nube_media) if x is not None]
    techo_raw = float(d.techo) if "techo" in d else np.nan
    techo_ft = techo_raw * FT if techo_raw < 20000 else np.nan
    precip = float(d.prate * 3600) if "prate" in d else 0.0
    nieve = bool(d.csnow > 0.5) if "csnow" in d else False
    fz = bool(d.cfrzr > 0.5) if "cfrzr" in d else False
    cape = float(d.cape) if "cape" in d else 0.0
    t500 = float(d.sel(isobaricInhPa=500).t) - 273.15 if 500 in d.isobaricInhPa.values else 99.0
    ts = (precip >= c["ts_mmh"]) and (cape >= c["ts_cape"])
    sh = (precip >= c["sh_mmh"]) and (cape >= c["sh_cape"]) and (t500 <= c["sh_t500"])
    return {
        "dir": dir_,
        "ff": ff,
        "racha": racha,
        "vis": _categoria_vis(vis_raw),
        "cobertura": _cobertura(max(nubes) if nubes else None),
        "techo": _categoria_techo(techo_ft),
        "wx": _wx(precip, nieve, fz, ts, sh),
        "ts": ts,
    }


def _igual(a, b):
    return all(a[k] == b[k] for k in ("dir", "ff", "racha", "vis", "cobertura", "techo", "wx"))


def _grupo_txt(f):
    dir_txt = f"{f['dir']:03d}" if f["ff"] >= 3 else "VRB"
    viento = f"{dir_txt}{f['ff']:02d}" + (f"G{f['racha']:02d}" if f["racha"] else "") + "KT"
    vis = f"{f['vis']:04d}" if f["vis"] < 9999 else "9999"
    if f["techo"] is not None:
        nube = f"{f['cobertura']}{int(round(f['techo'] / 100)):03d}"
    elif f["cobertura"] in ("SCT", "BKN", "OVC"):
        nube = f"{f['cobertura']}040"  # altura no resuelta por el modelo, nominal
    else:
        nube = "NSC"
    partes = [viento, vis]
    if f["wx"]:
        partes.append(f["wx"])
    partes.append(nube)
    return " ".join(partes)


def taf_propuesto(s, a, cfg, attrs, horas_max=24):
    """Borrador de TAF simplificado a partir de la serie del modelo en el punto (NO oficial).

    Grupo inicial + FM en cada cambio significativo de viento, visibilidad, techo/
    nubosidad baja-media o tiempo significativo (mismos criterios de set_fir.py:
    SH/TS por CAPE+tasa de precipitación). No distingue BECMG/TEMPO/PROB: esas son
    decisiones del pronosticador que un modelo determinista no puede dar solo.
    Validez 24 h (igual que los TAF reales de la FIR SCCZ).
    """
    c = cfg["set_fir"]
    sel = s.where(s.plazo <= horas_max, drop=True)
    n = sel.sizes.get("valid_time", 0)
    if n == 0:
        return "Sin datos suficientes para un TAF propuesto."
    filas = [(pd.Timestamp(sel.valid_time.values[i]), _fila_taf(sel.isel(valid_time=i), c)) for i in range(n)]
    corr = pd.Timestamp(attrs["corrida"].replace(" UTC", ""))
    fin_validez = filas[-1][0] + pd.Timedelta(hours=3)
    L = [
        f"TAF {a['icao']} {corr:%d%H%M}Z  {filas[0][0]:%d%H}00/{fin_validez:%d%H}00  "
        "(PROPUESTO, borrador automático, NO oficial)",
        f"  {_grupo_txt(filas[0][1])}",
    ]
    actual = filas[0][1]
    for t, f in filas[1:]:
        if not _igual(f, actual):
            L.append(f"  FM{t:%d%H%M}  {_grupo_txt(f)}")
            actual = f
    horas_ts = [f"{t:%d%HZ}" for t, f in filas if f["ts"]]
    if horas_ts:
        L.append(f"  Riesgo de TS/CB (proxy CAPE+precip) cerca de: {', '.join(horas_ts)}")
    L.append("  Criterios: igual que set_fir.py (config.toml [set_fir]); sin calibrar con METAR/obs.")
    return "\n".join(L)


def csv(s, a, out):
    df = pd.DataFrame(index=pd.DatetimeIndex(s.valid_time.values, name="valida_utc"))
    df["plazo_h"] = s.plazo.values
    df["dir10"] = comun.direccion(s.u10, s.v10).round(-1).astype(int).values
    df["ff10_kt"] = comun.viento_kt(s.u10, s.v10).round().values
    if "racha" in s:
        df["racha_kt"] = (s.racha * KT).round().values
    df["t2m_c"] = (s.t2m - 273.15).round(1).values
    df["td2m_c"] = (s.td2m - 273.15).round(1).values
    df["pnm_hpa"] = (s.pnm / 100).round(1).values
    for v in ("nube_baja", "nube_media", "nube_alta"):
        if v in s:
            df[v] = s[v].round().values
    if "techo" in s:
        df["techo_ft"] = (s.techo * FT).where(s.techo < 20000).round(-2).values
    if "vis" in s:
        df["vis_m"] = s.vis.round(-2).values
    if "prate" in s:
        df["precip_mmh"] = (s.prate * 3600).round(1).values
    if "csnow" in s:
        df["nieve"] = s.csnow.values.astype(int)
    if "iso0" in s:
        df["iso0_ft"] = (s.iso0 * FT).round(-2).values
    if "llws" in s:
        df["cizalle_2000ft_kt"] = s.llws.round().values
    for p in (850, 700, 500):
        if p in s.isobaricInhPa.values:
            d = s.sel(isobaricInhPa=p)
            df[f"dir{p}"] = comun.direccion(d.u, d.v).round(-1).astype(int).values
            df[f"ff{p}_kt"] = comun.viento_kt(d.u, d.v).round().values
            df[f"t{p}_c"] = (d.t - 273.15).round(1).values
    df.to_csv(out / f"{a['icao']}.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--modelo", choices=["gfs", "ifs"], help="cambia el modelo de config.toml")
    ap.add_argument("--carpeta", default=None)
    ap.add_argument("--icao", nargs="*")
    a = ap.parse_args()

    cfg = comun.aplicar_modelo(comun.cargar_config(a.config), a.modelo)
    carpeta = Path(a.carpeta) if a.carpeta else comun.ultima_corrida_local(cfg)
    archivos = sorted(carpeta.glob("f*.nc"))
    if not archivos:
        sys.exit(f"No hay archivos f*.nc en {carpeta}. Corre primero descargar.py")
    aer = [x for x in cfg["aerodromos"] if not a.icao or x["icao"] in a.icao]
    attrs = xr.open_dataset(archivos[0]).attrs
    out = Path(cfg["salida"]["mapas"]) / carpeta.name / "aerodromos"
    out.mkdir(parents=True, exist_ok=True)
    series = serie(archivos, cfg, aer)
    for x in aer:
        s = series[x["icao"]]
        for nombre, fn in (("meteograma", meteograma), ("corte", corte)):
            try:
                fn(s, x, attrs, out)
            except Exception as e:
                print(f"  {x['icao']} {nombre}: ERROR {e}")
        for h in cfg["salida"].get("skewt_plazos_h", []):
            try:
                skewt(s, x, attrs, out, h)
            except Exception as e:
                print(f"  {x['icao']} skewt f{h:03d}: ERROR {e}")
            try:
                skewt_bajo_nivel(s, x, attrs, out, h)
            except Exception as e:
                print(f"  {x['icao']} skewt_bn f{h:03d}: ERROR {e}")
        try:
            (out / f"taf_{x['icao']}.txt").write_text(taf_propuesto(s, x, cfg, attrs), encoding="utf-8")
        except Exception as e:
            print(f"  {x['icao']} taf: ERROR {e}")
        csv(s, x, out)
        print(f"{x['icao']}: listo")
    print(f"Salida en {out}")


if __name__ == "__main__":
    main()
