"""Set FIR SCCZ: lo significativo para GAMET, SIGMET y TAF en un panel por plazo.

Uso:
    python set_fir.py                       # última corrida GFS + IFS si está descargado
    python set_fir.py --sin-ifs
    python set_fir.py --carpeta datos/gfs_2026122106 --ifs datos/ifs_2026122100

Salida en salida/<corrida>/set_fir/:
    panel_fXXX.png        9 mapas: superficie, convección/nieve, FZLVL y QNH,
                          engelamiento FL000-100 y FL100-200, ondas de montaña,
                          turbulencia FL000-100, FL100-250 y FL250-450
    resumen_gamet.txt     por ventana GAMET y sector (NORTE, CENTRAL, SUR):
                          fenómenos, FL, % de área, FZLVL, MNM QNH y tabla WIND/TEMP
                          en WT47, WT51, WT55, WT60 (GFS e [IFS])
    resumen_FIR.png       evolución por sector (GFS continuo, IFS punteado)
    fenomenos_aerodromos.csv

Todo índice de turbulencia, engelamiento y ondas de montaña es un PROXY
del modelo. Los umbrales están en config.toml [set_fir] y hay que calibrarlos
con PIREP, SIGMET y observación de la FIR.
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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage

import comun
from comun import FT, KT

warnings.filterwarnings("ignore")
PC = ccrs.PlateCarree()
G = 9.80665
CAT = ["--", "LGT", "MOD", "SEV"]
CMAP_CAT = mcolors.ListedColormap(["#ffe066", "#ff9933", "#d7191c"])
NORM_CAT = mcolors.BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3)

# ======================================================== diagnósticos


def sobre_suelo(ds):
    if "psfc" in ds:
        return ds["isobaricInhPa"] * 100 < ds["psfc"]
    return xr.ones_like(ds["t"], dtype=bool)


def ordenar(ds):
    """Niveles de abajo hacia arriba (presión decreciente)."""
    return ds.sortby("isobaricInhPa", ascending=False)


def deformacion(ds):
    import metpy.calc as mpcalc

    sobra = ["time", "step", "valid_time"]
    u = ds["u"].drop_vars(sobra, errors="ignore").metpy.assign_crs(grid_mapping_name="latitude_longitude")
    v = ds["v"].drop_vars(sobra, errors="ignore").metpy.assign_crs(grid_mapping_name="latitude_longitude")
    u.attrs["units"] = v.attrs["units"] = "m/s"
    return mpcalc.total_deformation(u, v).metpy.dequantify().values


def turbulencia_pares(ds, c):
    """Categoría de turbulencia (0-3) por capa entre niveles estándar consecutivos.

    Capas: 1000-925-850-700-600-500-400-300-250-200 hPa (sirve igual para GFS e IFS
    y evita capas muy delgadas). Cizalle vertical (kt/1000 ft) en todas, con
    umbrales propios bajo ~FL100; Ellrod TI1 en capas con presión media
    <= ti1_desde_hpa. Devuelve dict con cat, fl_bot, fl_top [ncapas, y, x].
    """
    d = ordenar(ds)
    d = d.sel(isobaricInhPa=[p for p in d.isobaricInhPa.values if int(p) in c["niveles_turb_hpa"]])
    ok = sobre_suelo(d).values
    gh, u, v = d["gh"].values, d["u"].values, d["v"].values
    p = d["isobaricInhPa"].values
    defo = deformacion(d)
    cats, bot, top = [], [], []
    for k in range(len(p) - 1):
        dz = gh[k + 1] - gh[k]
        dv = np.hypot(u[k + 1] - u[k], v[k + 1] - v[k])
        vws_kft = dv * KT / np.where(dz > 0, dz * FT / 1000.0, np.nan)
        umbr = c["vws_bajo_kt_1000ft"] if (p[k] + p[k + 1]) / 2 > 700 else c["vws_kt_1000ft"]
        cat = np.digitize(np.nan_to_num(vws_kft), umbr)
        if (p[k] + p[k + 1]) / 2 <= c["ti1_desde_hpa"]:
            ti1 = (dv / np.where(dz > 0, dz, np.nan)) * (defo[k] + defo[k + 1]) / 2 * 1e7
            cat = np.maximum(cat, np.digitize(np.nan_to_num(ti1), c["ellrod_ti1"]))
        valido = ok[k] & ok[k + 1]
        cats.append(np.where(valido, cat, 0))
        bot.append(np.where(valido, gh[k] * FT / 100, np.nan))
        top.append(np.where(valido, gh[k + 1] * FT / 100, np.nan))
    return {"cat": np.array(cats), "fl_bot": np.array(bot), "fl_top": np.array(top)}


def turbulencia_mecanica(ds, c):
    """Viento medio de superficie fuerte sobre tierra (terreno > 20 m): LGT/MOD."""
    if "hsfc" not in ds:
        return np.zeros(ds["u10"].shape, int)
    ff = comun.viento_kt(ds["u10"], ds["v10"]).values
    cat = np.digitize(ff, c["mecanica_kt"])
    return np.where(ds["hsfc"].values > 20, cat, 0)


def ondas_montana(ds, c):
    """Proxy MTW: viento a través de la cordillera en 700 hPa, terreno alto y capa estable.

    MOD si el viento perpendicular al relieve >= mtw_kt[0] con terreno >= mtw_terreno_m
    cerca y N² (850-600 hPa) > 1e-4 s⁻²; SEV si >= mtw_kt[1]. Solo con modelos que
    traen altura del terreno (GFS).
    """
    req = {"hsfc", "u", "v", "t", "gh"}
    if not req.issubset(ds.data_vars):
        return None
    niveles = set(int(x) for x in ds.isobaricInhPa.values)
    if not {850, 700, 600}.issubset(niveles):
        return None
    lat = ds.latitude.values
    hs = ndimage.gaussian_filter(ds["hsfc"].values, 1.0)
    dlat = np.deg2rad(abs(lat[1] - lat[0])) * 6.371e6
    dlon = np.deg2rad(abs(float(ds.longitude[1] - ds.longitude[0]))) * 6.371e6 * np.cos(np.deg2rad(lat))[:, None]
    gy, gx = np.gradient(hs)
    gy = gy / dlat * (1 if lat[0] < lat[-1] else -1)
    gx = gx / dlon
    mod = np.hypot(gx, gy)
    pendiente = mod > c["mtw_pendiente"]
    nx, ny = gx / np.where(mod > 0, mod, 1), gy / np.where(mod > 0, mod, 1)
    d7 = ds.sel(isobaricInhPa=700)
    cruz = np.abs(d7["u"].values * nx + d7["v"].values * ny) * KT
    cruz = np.where(pendiente, cruz, 0)
    tam = max(3, int(round(1.0 / abs(lat[1] - lat[0]))))  # ~1° alrededor (incluye sotavento)
    cruz = ndimage.maximum_filter(cruz, size=tam)
    alto = ndimage.maximum_filter(ds["hsfc"].values, size=tam) >= c["mtw_terreno_m"]
    a, b = ds.sel(isobaricInhPa=850), ds.sel(isobaricInhPa=600)
    th_a = a["t"].values * (1000 / 850) ** 0.2857
    th_b = b["t"].values * (1000 / 600) ** 0.2857
    n2 = G / ((th_a + th_b) / 2) * (th_b - th_a) / (b["gh"].values - a["gh"].values)
    estable = n2 > 1e-4
    cat = np.digitize(cruz, [c["mtw_kt"][0], c["mtw_kt"][1]]) * 1
    cat = np.where(cat > 0, cat + 1, 0)  # 1 -> MOD, 2 -> SEV
    return np.where(alto & estable, cat, 0)


def engelamiento_niveles(ds, c):
    """Categoría de engelamiento (0-2) por nivel. LGT: T y HR (y nube si hay);
    MOD: además HR alta, más nube y ascenso. Proxy, no hay SEV."""
    d = ordenar(ds)
    t = d["t"].values - 273.15
    r = d["r"].values
    lgt = (t <= c["ice_t"][1]) & (t >= c["ice_t"][0]) & (r >= c["ice_hr"][0])
    mod = lgt & (t <= c["ice_t_mod"][1]) & (t >= c["ice_t_mod"][0]) & (r >= c["ice_hr"][1])
    if "tcc" in d:
        lgt = lgt & (d["tcc"].values >= c["ice_nube"][0])
        mod = mod & (d["tcc"].values >= c["ice_nube"][1])
    if "w" in d:
        mod = mod & (d["w"].values <= c["ice_ascenso_pa_s"])
    cat = np.where(mod, 2, np.where(lgt, 1, 0))
    cat = np.where(sobre_suelo(d).values, cat, 0)
    return cat, d["gh"].values * FT / 100


def iso0(ds):
    """Isoterma 0 °C (ft). Campo del modelo si existe; si no, desde el perfil."""
    if "iso0" in ds:
        return ds["iso0"].values * FT
    d = ordenar(ds)
    t, gh, ok = d["t"].values - 273.15, d["gh"].values, sobre_suelo(d).values
    res = np.full(t.shape[1:], np.nan)
    for k in range(len(t) - 1):
        cruza = ok[k] & ok[k + 1] & (t[k] >= 0) & (t[k + 1] < 0) & np.isnan(res)
        w = t[k] / np.where(t[k] - t[k + 1] == 0, 1, t[k] - t[k + 1])
        res = np.where(cruza, gh[k] + w * (gh[k + 1] - gh[k]), res)
    return res * FT


def precip_flags(ds, c):
    """Devuelve (nieve, engelante, sh, ts) como arreglos booleanos."""
    shape = ds["u10"].shape
    mmh = ds["prate"].values * 3600 if "prate" in ds else np.zeros(shape)
    if "csnow" in ds:
        nieve = ds["csnow"].values > 0.5
    elif "ptipo" in ds:
        nieve = np.isin(np.round(ds["ptipo"].values), [5, 6, 7])
    else:
        nieve = np.zeros(shape, bool)
    if "cfrzr" in ds:
        fz = ds["cfrzr"].values > 0.5
    elif "ptipo" in ds:
        fz = np.isin(np.round(ds["ptipo"].values), [3, 12])
    else:
        fz = np.zeros(shape, bool)
    cape = ds["cape"].values if "cape" in ds else np.zeros(shape)
    t500 = ds["t"].sel(isobaricInhPa=500).values - 273.15 if 500 in ds.isobaricInhPa.values else np.zeros(shape)
    sh = (mmh >= c["sh_mmh"]) & (cape >= c["sh_cape"]) & (t500 <= c["sh_t500"])
    ts = (mmh >= c["ts_mmh"]) & (cape >= c["ts_cape"])
    return nieve & (mmh > 0.1), fz & (mmh > 0.05), sh, ts


def diagnosticar(ds, cfg):
    """Todo el set para un plazo. Devuelve dict de campos 2D/3D."""
    c = cfg["set_fir"]
    out = {"ds": ds}
    tp = turbulencia_pares(ds, c)
    out["turb_cat"], out["turb_bot"], out["turb_top"] = tp["cat"], tp["fl_bot"], tp["fl_top"]
    out["turb_fl"] = (tp["fl_bot"] + tp["fl_top"]) / 2
    out["turb_mec"] = turbulencia_mecanica(ds, c)
    out["mtw"] = ondas_montana(ds, c)
    out["ice_cat"], out["ice_fl"] = engelamiento_niveles(ds, c)
    out["iso0_ft"] = iso0(ds)
    out["nieve"], out["fz"], out["sh"], out["ts"] = precip_flags(ds, c)
    out["ff"] = comun.viento_kt(ds["u10"], ds["v10"]).values
    out["llws"] = None
    w = comun.cizalle_bajo_nivel(ds, cfg["cizalle"]["altura_llws_ft"])
    if w is not None:
        out["llws"] = w.values
    out["techo_ft"] = np.where(ds["techo"].values < 20000, ds["techo"].values * FT, np.nan) if "techo" in ds else None
    out["vis"] = ds["vis"].values if "vis" in ds else None
    out["pnm"] = ds["pnm"].values / 100
    return out


def banda(cat, fl, fl_min, fl_max, extra=None):
    m = (fl >= fl_min) & (fl < fl_max)
    b = np.where(m, cat, 0).max(axis=0)
    if extra is not None:
        b = np.maximum(b, extra)
    return b


# ============================================================ sectores


def sectores(cfg):
    return cfg["set_fir"]["sectores"]


def mascara_sector(lat, lon, s):
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    return (la <= s["lat_norte"]) & (la > s["lat_sur"]) & (lo >= s["lon_oeste"]) & (lo <= s["lon_este"])


def pct(cond, mask, lat):
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(mask.shape)
    tot = (w * mask).sum()
    return 100.0 * (w * (cond & mask)).sum() / tot if tot else 0.0


def segmentos(cat3d, bot3d, top3d, thr, mask, lat, min_area):
    """Capas contiguas donde la categoría >= thr cubre >= min_area % del sector.

    Devuelve lista de (FL base, FL tope, % área máx) con FL = mediana del sector.
    """
    segs, actual = [], None
    for k in range(cat3d.shape[0]):
        a = pct(cat3d[k] >= thr, mask, lat)
        if a >= min_area:
            b = np.nanmedian(np.where(mask, bot3d[k], np.nan))
            t = np.nanmedian(np.where(mask, top3d[k], np.nan))
            if not np.isfinite(b):
                b = np.nanmin(np.where(mask & (cat3d[k] >= thr), bot3d[k], np.nan))
                t = np.nanmax(np.where(mask & (cat3d[k] >= thr), top3d[k], np.nan))
            if actual is None:
                actual = [b, t, a]
            else:
                actual = [actual[0], t, max(actual[2], a)]
        elif actual is not None:
            segs.append(actual)
            actual = None
    if actual is not None:
        segs.append(actual)
    return [(max(0, int(np.floor(b / 10) * 10)), int(np.ceil(t / 10) * 10), a) for b, t, a in segs]


def unir_segs(listas):
    todos = sorted(x for l in listas for x in (l or []))
    out = []
    for b, t, a in todos:
        if out and b <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], t), max(out[-1][2], a))
        else:
            out.append((b, t, a))
    return out


def rango_fl(cat3d, fl3d, thr, mask):
    sel = (cat3d >= thr) & mask[None]
    if not sel.any():
        return None
    v = fl3d[sel]
    return int(np.floor(np.nanmin(v) / 10) * 10), int(np.ceil(np.nanmax(v) / 10) * 10)


def metricas_sector(dg, s, cfg):
    ds = dg["ds"]
    lat, lon = ds.latitude.values, ds.longitude.values
    m = mascara_sector(lat, lon, s)
    c = cfg["set_fir"]
    r = {}
    r["ff_max"] = float(np.nanmax(np.where(m, dg["ff"], np.nan)))
    r["ff30"] = pct(dg["ff"] >= c["sfc_wspd_kt"], m, lat)
    r["vis"] = pct(dg["vis"] < c["sfc_vis_m"], m, lat) if dg["vis"] is not None else None
    r["cld"] = pct(dg["techo_ft"] < c["sig_cld_ft"], m, lat) if dg["techo_ft"] is not None else None
    r["sh"], r["ts"] = pct(dg["sh"], m, lat), pct(dg["ts"], m, lat)
    r["sn"], r["fz"] = pct(dg["nieve"], m, lat), pct(dg["fz"], m, lat)
    ma = c["area_min_pct"]
    ice_bot = dg["ice_fl"] - 5  # nivel +- 500 ft
    ice_top = dg["ice_fl"] + 5
    for nombre, cat, b, t in (("ice", dg["ice_cat"], ice_bot, ice_top),
                              ("turb", dg["turb_cat"], dg["turb_bot"], dg["turb_top"])):
        for thr, et in ((3, "sev"), (2, "mod"), (1, "lgt")):
            r[f"{nombre}_{et}_area"] = pct((cat >= thr).any(axis=0), m, lat)
            r[f"{nombre}_{et}_segs"] = segmentos(cat, b, t, thr, m, lat, ma)
    r["mec_mod"] = pct(dg["turb_mec"] >= 2, m, lat)
    r["mtw_mod"] = pct(dg["mtw"] >= 2, m, lat) if dg["mtw"] is not None else None
    r["mtw_sev"] = pct(dg["mtw"] >= 3, m, lat) if dg["mtw"] is not None else None
    z = np.where(m, dg["iso0_ft"], np.nan)
    r["iso0"] = (float(np.nanmin(z)), float(np.nanmax(z))) if np.isfinite(z).any() else None
    r["qnh_min"] = float(np.nanmin(np.where(m, dg["pnm"], np.nan)))
    return r


def wind_temp(ds, punto, niveles_ft, metodo="linear"):
    """Viento/T en un punto WT a alturas en ft (sobre el mar, desde gh)."""
    p = comun.interp_punto(ds, punto["lat"], punto["lon"], metodo)
    p = ordenar(p)
    ok = sobre_suelo(p).values
    z = p["gh"].values[ok] * FT
    filas = {}
    for h in niveles_ft:
        if len(z) < 2 or h < z[0] or h > z[-1]:
            filas[h] = None
            continue
        u = np.interp(h, z, p["u"].values[ok])
        v = np.interp(h, z, p["v"].values[ok])
        t = np.interp(h, z, p["t"].values[ok] - 273.15)
        filas[h] = (comun.direccion(u, v), np.hypot(u, v) * KT, t)
    return filas


def fmt_wt(x):
    if x is None:
        return "    --    "
    d, f, t = x
    d = int(round(d / 10.0) * 10) % 360 or 360
    f = int(round(f / 5.0) * 5)
    s = "PS" if t >= 0 else "MS"
    return f"{d:03d}/{f:02d} {s}{abs(round(t)):02.0f}"


# ================================================================ panel


def base_ax(ax, cfg):
    d = cfg["dominio"]
    ax.set_extent([d["lon_oeste"], d["lon_este"], d["lat_sur"], d["lat_norte"]], crs=PC)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.3, linestyle=":")
    for s in sectores(cfg):
        ax.plot([s["lon_oeste"], s["lon_este"]], [s["lat_sur"]] * 2, "k--", lw=0.6, transform=PC)
        ax.text(s["lon_oeste"] + 0.3, s["lat_norte"] - 1.0, s["nombre"], fontsize=6, transform=PC, color="0.3")
    for a in cfg["aerodromos"]:
        ax.plot(a["lon"], a["lat"], "k^", ms=3, transform=PC)
    for w in cfg["set_fir"]["puntos_wt"]:
        ax.plot(w["lon"], w["lat"], "bs", ms=3, transform=PC)
        ax.text(w["lon"] + 0.3, w["lat"], w["nombre"], fontsize=5.5, color="b", transform=PC)


def cat_map(ax, lon, lat, cat, titulo):
    ax.contourf(lon, lat, np.where(cat > 0, cat, np.nan), levels=[0.5, 1.5, 2.5, 3.5],
                cmap=CMAP_CAT, norm=NORM_CAT, transform=PC)
    ax.set_title(titulo, fontsize=8)


def panel(dg, cfg, ruta):
    ds = dg["ds"]
    c = cfg["set_fir"]
    lon, lat = ds.longitude.values, ds.latitude.values
    fig, axs = plt.subplots(3, 3, figsize=(19, 13), subplot_kw={"projection": PC})
    axs = axs.ravel()
    for ax in axs:
        base_ax(ax, cfg)

    # 1 superficie
    ax = axs[0]
    ax.contourf(lon, lat, dg["ff"], levels=[c["sfc_wspd_kt"], 40, 50, 80], colors=["#ffb380", "#ff6600", "#b30000"],
                transform=PC)
    if dg["vis"] is not None:
        ax.contourf(lon, lat, dg["vis"], levels=[0, c["sfc_vis_m"]], colors="none", hatches=["////"], transform=PC)
    if dg["techo_ft"] is not None:
        ax.contour(lon, lat, dg["techo_ft"], levels=[c["sig_cld_ft"]], colors="purple", linewidths=0.9, transform=PC)
    ax.set_title(f"SFC: viento medio ≥{c['sfc_wspd_kt']} kt (naranjo/rojo 40/50), "
                 f"vis <{c['sfc_vis_m']} m (////), techo <{c['sig_cld_ft']} ft (morado)", fontsize=7.5)

    # 2 convección y precipitación
    ax = axs[1]
    for campo, col, h in ((dg["sh"], "#66bb66", None), (dg["ts"], "#cc0000", None)):
        ax.contourf(lon, lat, campo.astype(float), levels=[0.5, 1.5], colors=[col], alpha=0.8, transform=PC)
    ax.contourf(lon, lat, dg["nieve"].astype(float), levels=[0.5, 1.5], colors="none", hatches=["..."], transform=PC)
    ax.contourf(lon, lat, dg["fz"].astype(float), levels=[0.5, 1.5], colors="none", hatches=["xxx"], transform=PC)
    ax.set_title("SIGWX: SH/TCU (verde), TS/CB potencial (rojo), nieve (...), precip. engelante (xxx)", fontsize=7.5)

    # 3 FZLVL y QNH
    ax = axs[2]
    cf = ax.contourf(lon, lat, dg["iso0_ft"], levels=np.arange(0, 12001, 1000), cmap="viridis", extend="max",
                     transform=PC)
    fig.colorbar(cf, ax=ax, shrink=0.75, label="FZLVL (ft)")
    cs = ax.contour(lon, lat, dg["pnm"], levels=np.arange(940, 1050, 4), colors="w", linewidths=0.6, transform=PC)
    ax.clabel(cs, fmt="%d", fontsize=5.5)
    ax.set_title("FZLVL (ft) y PNM (hPa, blanco) para MNM QNH", fontsize=7.5)

    # 4-5 engelamiento
    ice_b = banda(dg["ice_cat"], dg["ice_fl"], 0, 100)
    ice_m = banda(dg["ice_cat"], dg["ice_fl"], 100, 200)
    cat_map(axs[3], lon, lat, ice_b, "ICE FL000-100 (proxy): amarillo LGT, naranjo MOD")
    cat_map(axs[4], lon, lat, ice_m, "ICE FL100-200 (proxy): amarillo LGT, naranjo MOD")
    if dg["fz"].any():
        axs[3].contourf(lon, lat, dg["fz"].astype(float), levels=[0.5, 1.5], colors=["#d7191c"], transform=PC)

    # 6 ondas de montaña
    if dg["mtw"] is not None:
        cat_map(axs[5], lon, lat, dg["mtw"], "MTW (proxy): viento perpendicular al relieve en 700 hPa + capa estable")
    else:
        axs[5].set_title("MTW: este modelo no trae altura del terreno", fontsize=7.5)
    d7 = ds.sel(isobaricInhPa=700)
    s = max(1, int(round(2.0 / abs(lat[1] - lat[0]))))
    axs[5].barbs(lon[::s], lat[::s], (d7.u.values * KT)[::s, ::s], (d7.v.values * KT)[::s, ::s],
                 length=4, linewidth=0.4, transform=PC, flip_barb=True)

    # 7-9 turbulencia
    t_b = banda(dg["turb_cat"], dg["turb_fl"], 0, 100, dg["turb_mec"])
    t_m = banda(dg["turb_cat"], dg["turb_fl"], 100, 250)
    t_a = banda(dg["turb_cat"], dg["turb_fl"], 250, 450)
    cat_map(axs[6], lon, lat, t_b, "TURB FL000-100: cizalle vertical + mecánica; cian = WS ≥20 kt")
    if dg["llws"] is not None:
        axs[6].contour(lon, lat, dg["llws"], levels=[cfg["cizalle"]["umbral_llws_kt"]], colors="c",
                       linewidths=0.9, transform=PC)
    cat_map(axs[7], lon, lat, t_m, "TURB FL100-250: cizalle vertical + Ellrod")
    cat_map(axs[8], lon, lat, t_a, "TURB FL250-450 (CAT): cizalle vertical + Ellrod; negro jet ≥100 kt")
    if 250 in ds.isobaricInhPa.values:
        j = ds.sel(isobaricInhPa=250)
        axs[8].contour(lon, lat, comun.viento_kt(j.u, j.v), levels=[100, 130, 160], colors="k",
                       linewidths=0.5, transform=PC)

    corr = pd.Timestamp(ds.attrs["corrida"].replace(" UTC", ""))
    h = int(ds.attrs["plazo_h"])
    fig.suptitle(
        f"SET FIR SCCZ | {ds.attrs['modelo'].upper()} corrida {corr:%d/%m %HZ} H+{h:02d} "
        f"válido {corr + pd.Timedelta(hours=h):%a %d/%m %HZ} | categorías proxy: "
        "amarillo LGT, naranjo MOD, rojo SEV (calibrar)",
        fontsize=11, x=0.01, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(ruta, dpi=cfg["salida"]["dpi"])
    plt.close(fig)


# ============================================================ resúmenes


def fl_txt(r):
    return f"FL{r[0]:03d}/{r[1]:03d}" if r else ""


def linea_fen(r, clave, min_area):
    """MOD/SEV por capas con su FL y área; LGT solo como área total."""
    partes = []
    for et, nom in (("sev", "SEV"), ("mod", "MOD")):
        for b, t, a in r.get(f"{clave}_{et}_segs") or []:
            partes.append(f"{nom} FL{b:03d}/{t:03d} ({a:.0f} %)")
    a = r.get(f"{clave}_lgt_area")
    if a is not None and a >= min_area:
        partes.append(f"LGT o más en {a:.0f} % del sector")
    return "; ".join(partes) if partes else "--"


def agrega(lista, clave, fn):
    vals = [x[clave] for x in lista if x.get(clave) is not None]
    return fn(vals) if vals else None


def unir_fl(lista, clave):
    rs = [x[clave] for x in lista if x.get(clave)]
    return (min(r[0] for r in rs), max(r[1] for r in rs)) if rs else None


def ventana(met_list):
    """Junta métricas de varios plazos: máximo de áreas e intensidades, unión de FL."""
    out = {}
    for k in met_list[0]:
        if k.endswith("_segs"):
            out[k] = unir_segs([x.get(k) for x in met_list])
        elif k.endswith("_fl"):
            out[k] = unir_fl(met_list, k)
        elif k == "qnh_min":
            out[k] = agrega(met_list, k, min)
        elif k == "iso0":
            rs = [x[k] for x in met_list if x.get(k)]
            out[k] = (min(r[0] for r in rs), max(r[1] for r in rs)) if rs else None
        else:
            out[k] = agrega(met_list, k, max)
    return out


def texto_sector(nombre, r, ri, c):
    ma = c["area_min_pct"]
    L = [f"  SECTOR {nombre}"]
    ifs = lambda x, f: f" [IFS {f(x)}]" if x is not None else ""  # noqa: E731
    L.append(f"    SFC WSPD   máx {r['ff_max']:.0f} KT{ifs(ri and ri.get('ff_max'), lambda v: f'{v:.0f}')}"
             f"; ≥{c['sfc_wspd_kt']} KT en {r['ff30']:.0f} %")
    if r.get("vis") is not None:
        L.append(f"    SFC VIS    <{c['sfc_vis_m']} M en {r['vis']:.0f} %")
    if r.get("cld") is not None:
        L.append(f"    SIG CLD    techo <{c['sig_cld_ft']} FT en {r['cld']:.0f} %")
    sig = []
    for k, nom in (("ts", "TS/CB pot."), ("sh", "SH/TCU"), ("sn", "SN"), ("fz", "FZ precip")):
        if r[k] >= ma:
            sig.append(f"{nom} {r[k]:.0f} %")
    L.append(f"    SIGWX      {'; '.join(sig) if sig else '--'}")
    L.append(f"    ICE        {linea_fen(r, 'ice', ma)}")
    L.append(f"    TURB       {linea_fen(r, 'turb', ma)}"
             + (f"; mecánica MOD {r['mec_mod']:.0f} %" if r["mec_mod"] >= ma else ""))
    if r.get("mtw_mod") is not None:
        mtw = "--"
        if r["mtw_mod"] >= ma:
            mtw = f"MOD {r['mtw_mod']:.0f} %" + (f", SEV {r['mtw_sev']:.0f} %" if r["mtw_sev"] >= ma else "")
        L.append(f"    MTW        {mtw}")
    if r.get("iso0"):
        z = r["iso0"]
        zi = ri.get("iso0") if ri else None
        r100 = lambda x: int(round(x / 100.0) * 100)  # noqa: E731
        L.append(f"    FZLVL      {r100(z[0])}-{r100(z[1])} FT" + (f" [IFS {r100(zi[0])}-{r100(zi[1])}]" if zi else ""))
    L.append(f"    MNM QNH    {r['qnh_min']:.0f} HPA{ifs(ri and ri.get('qnh_min'), lambda v: f'{v:.0f}')}")
    return L


# ================================================================= main


def cargar(f):
    return xr.open_dataset(f).load()


def ifs_por_valida(carpeta_ifs):
    out = {}
    if carpeta_ifs is None:
        return out
    for f in sorted(Path(carpeta_ifs).glob("f*.nc")):
        with xr.open_dataset(f) as d:
            out[pd.Timestamp(d.attrs["valida"].replace(" UTC", ""))] = f
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--modelo", choices=["gfs", "ifs"], help="modelo principal (por defecto el de config.toml)")
    ap.add_argument("--carpeta", default=None, help="corrida principal (por defecto la última GFS)")
    ap.add_argument("--ifs", default="auto", help="carpeta IFS para comparar, 'auto' o 'no'")
    ap.add_argument("--sin-ifs", action="store_true")
    ap.add_argument("--plazos", nargs="*", type=int)
    a = ap.parse_args()

    cfg = comun.aplicar_modelo(comun.cargar_config(a.config), a.modelo)
    c = cfg["set_fir"]
    carpeta = Path(a.carpeta) if a.carpeta else comun.ultima_corrida_local(cfg)
    carpeta_ifs = None
    if not a.sin_ifs and a.ifs != "no":
        if a.ifs == "auto":
            try:
                carpeta_ifs = comun.ultima_corrida_local(comun.aplicar_modelo(comun.cargar_config(a.config), "ifs"))
            except FileNotFoundError:
                carpeta_ifs = None
        else:
            carpeta_ifs = Path(a.ifs)
        if carpeta_ifs and carpeta_ifs.resolve() == carpeta.resolve():
            carpeta_ifs = None
    ifs_map = ifs_por_valida(carpeta_ifs)

    archivos = sorted(carpeta.glob("f*.nc"))
    if a.plazos is not None:
        archivos = [f for f in archivos if int(f.stem[1:]) in a.plazos]
    if not archivos:
        raise SystemExit(f"No hay archivos f*.nc en {carpeta}. Corre primero descargar.py")
    out = Path(cfg["salida"]["mapas"]) / carpeta.name / "set_fir"
    out.mkdir(parents=True, exist_ok=True)

    secs = sectores(cfg)
    met = {}      # valida -> {sector: métricas}
    met_i = {}    # IFS
    wt = {}       # valida -> {punto: filas}
    wt_i = {}
    filas_aer = []
    attrs = None
    metodo = cfg["salida"].get("metodo_punto", "linear")
    for f in archivos:
        ds = cargar(f)
        attrs = ds.attrs
        vt = pd.Timestamp(ds.attrs["valida"].replace(" UTC", ""))
        dg = diagnosticar(ds, cfg)
        panel(dg, cfg, out / f"panel_{f.stem}.png")
        met[vt] = {s["nombre"]: metricas_sector(dg, s, cfg) for s in secs}
        wt[vt] = {w["nombre"]: wind_temp(ds, w, c["niveles_wt_ft"], metodo) for w in c["puntos_wt"]}
        for x in cfg["aerodromos"]:
            filas_aer.append(fila_aerodromo(dg, x, vt, int(ds.attrs["plazo_h"])))
        if vt in ifs_map:
            di = cargar(ifs_map[vt])
            dgi = diagnosticar(di, cfg)
            met_i[vt] = {s["nombre"]: metricas_sector(dgi, s, cfg) for s in secs}
            wt_i[vt] = {w["nombre"]: wind_temp(di, w, c["niveles_wt_ft"], metodo) for w in c["puntos_wt"]}
        print(f"{f.stem}: panel listo" + (" (+IFS)" if vt in met_i else ""))

    pd.DataFrame(filas_aer).to_csv(out / "fenomenos_aerodromos.csv", index=False)
    escribir_resumen(met, met_i, wt, wt_i, attrs, carpeta_ifs, cfg, out / "resumen_gamet.txt")
    grafico_evolucion(met, met_i, cfg, attrs, out / "resumen_FIR.png")
    print(f"Salida en {out}")


def fila_aerodromo(dg, x, vt, plazo):
    ds = dg["ds"]
    lat, lon = ds.latitude.values, ds.longitude.values
    i = int(np.abs(lat - x["lat"]).argmin())
    j = int(np.abs(lon - x["lon"]).argmin())
    col_ice, col_ifl = dg["ice_cat"][:, i, j], dg["ice_fl"][:, i, j]
    col_t, col_tfl = dg["turb_cat"][:, i, j], dg["turb_fl"][:, i, j]

    def rng(cat, fl, thr):
        s = fl[cat >= thr]
        return f"FL{int(np.nanmin(s)):03d}/{int(np.nanmax(s)):03d}" if s.size else ""

    return {
        "valida_utc": vt, "plazo_h": plazo, "icao": x["icao"],
        "ff_kt": round(float(dg["ff"][i, j])),
        "vis_m": None if dg["vis"] is None else round(float(dg["vis"][i, j]), -2),
        "techo_ft": None if dg["techo_ft"] is None else round(float(dg["techo_ft"][i, j]), -2),
        "sh_tcu": bool(dg["sh"][i, j]), "ts_cb": bool(dg["ts"][i, j]),
        "nieve": bool(dg["nieve"][i, j]), "fz_precip": bool(dg["fz"][i, j]),
        "ice_max": CAT[int(col_ice.max())], "ice_fl": rng(col_ice, col_ifl, 1),
        "turb_max": CAT[int(max(col_t.max(), dg["turb_mec"][i, j]))], "turb_mod_fl": rng(col_t, col_tfl, 2),
        "llws_kt": None if dg["llws"] is None else round(float(dg["llws"][i, j])),
        "mtw": "" if dg["mtw"] is None else CAT[int(dg["mtw"][i, j])],
        "fzlvl_ft": round(float(dg["iso0_ft"][i, j]), -2),
    }


def escribir_resumen(met, met_i, wt, wt_i, attrs, carpeta_ifs, cfg, ruta):
    c = cfg["set_fir"]
    vts = sorted(met)
    L = [
        "RESUMEN TIPO GAMET - FIR SCCZ (ayuda al pronosticador, NO es un GAMET)",
        f"{attrs['modelo'].upper()} corrida {attrs['corrida']}"
        + (f" | IFS de {carpeta_ifs.name} entre [ ]" if met_i else " | sin IFS"),
        "ICE, TURB y MTW son proxies del modelo; umbrales en config.toml [set_fir], calibrar.",
        f"Fenómenos: máximo en la ventana; % = área del sector; se omite si < {c['area_min_pct']} %.",
        "",
    ]
    t0, t1 = vts[0], vts[-1]
    inicio = t0.floor("6h")
    while inicio + pd.Timedelta(hours=6) <= t1:
        fin = inicio + pd.Timedelta(hours=6)
        dentro = [v for v in vts if inicio <= v <= fin]
        dato = inicio + pd.Timedelta(hours=c["hora_dato_offset_h"])
        if len(dentro) < 2:
            inicio = fin
            continue
        L.append(f"=== VALIDEZ {inicio:%d%H%M}/{fin:%d%H%M} UTC (WIND/T con datos {dato:%d %HZ}) ===")
        for s in sectores(cfg):
            n = s["nombre"]
            r = ventana([met[v][n] for v in dentro])
            dentro_i = [v for v in dentro if v in met_i]
            ri = ventana([met_i[v][n] for v in dentro_i]) if dentro_i else None
            L += texto_sector(f"{n} ({s['desc']})", r, ri, c)
        if dato in wt:
            L.append("  WIND/T (ddd/ff KT, T °C)  GFS" + ("  [IFS]" if dato in wt_i else ""))
            nombres = [w["nombre"] for w in c["puntos_wt"]]
            L.append(f"    {'':>7} " + " | ".join(f"{x:<27}" for x in nombres))
            for h in c["niveles_wt_ft"]:
                celdas = []
                for nmb in nombres:
                    g = fmt_wt(wt[dato][nmb][h])
                    i = f"[{fmt_wt(wt_i[dato][nmb][h]).strip()}]" if dato in wt_i else ""
                    celdas.append(f"{g} {i}".strip())
                L.append(f"    {h:>5}FT " + " | ".join(f"{x:<27}" for x in celdas))
        L.append("")
        inicio = fin
    ruta.write_text("\n".join(L), encoding="utf-8")


def grafico_evolucion(met, met_i, cfg, attrs, ruta):
    secs = [s["nombre"] for s in sectores(cfg)]
    vts = sorted(met)
    filas = [
        ("ff_max", "Viento sup. máx (kt)"),
        ("turb_mod_area", "TURB MOD+ (% área)"),
        ("ice_mod_area", "ICE MOD (% área)"),
        ("mtw_mod", "MTW MOD+ (% área)"),
        ("sh", "SH/TCU (% área)"),
    ]
    fig, axs = plt.subplots(len(filas), len(secs), figsize=(15, 12), sharex=True)
    for j, s in enumerate(secs):
        for i, (k, lab) in enumerate(filas):
            ax = axs[i, j]
            y = [met[v][s].get(k) for v in vts]
            ax.plot(vts, [np.nan if x is None else x for x in y], "b-o", ms=3, label="GFS")
            vi = [v for v in vts if v in met_i]
            if vi:
                yi = [met_i[v][s].get(k) for v in vi]
                ax.plot(vi, [np.nan if x is None else x for x in yi], "r--s", ms=3, label="IFS")
            ax.grid(alpha=0.3)
            if k != "ff_max":
                ax.set_ylim(0, max(5.0, ax.get_ylim()[1]))
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
            if i == 0:
                ax.set_title(s, fontsize=10)
                ax.legend(fontsize=7)
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%HZ"))
            ax.tick_params(labelsize=7)
    fig.suptitle(f"Evolución por sector FIR SCCZ | {attrs['modelo'].upper()} {attrs['corrida']}", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(ruta, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
