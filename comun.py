"""Funciones comunes: configuración, recorte, nombres de variables y diagnósticos.

Lo usan descargar.py, mapas.py y meteogramas.py. No se corre solo.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

BASE = Path(__file__).resolve().parent
KT = 1.943844  # m/s -> kt
FT = 3.28084   # m -> ft

# ---------------------------------------------------------------- config


def cargar_config(ruta: str | Path | None = None) -> dict:
    ruta = Path(ruta) if ruta else BASE / "config.toml"
    with open(ruta, "rb") as f:
        cfg = tomllib.load(f)
    for clave in ("datos", "mapas"):
        p = Path(cfg["salida"][clave])
        cfg["salida"][clave] = p if p.is_absolute() else BASE / p
    return cfg


def aplicar_modelo(cfg: dict, modelo: str | None) -> dict:
    """Cambia el modelo desde la línea de comandos (--modelo gfs|ifs)."""
    if modelo:
        cfg["modelo"]["nombre"] = modelo.lower()
        cfg["modelo"]["producto"] = "oper" if modelo.lower() == "ifs" else "pgrb2.0p25"
    return cfg


def plazos(cfg: dict) -> list[int]:
    p = cfg["modelo"]["plazos_h"]
    return list(range(p["inicio"], p["fin"] + 1, p["paso"]))


def carpeta_corrida(cfg: dict, corrida: pd.Timestamp) -> Path:
    return Path(cfg["salida"]["datos"]) / f"{cfg['modelo']['nombre']}_{corrida:%Y%m%d%H}"


def ultima_corrida_local(cfg: dict) -> Path:
    """Carpeta de datos más reciente ya descargada."""
    raiz = Path(cfg["salida"]["datos"])
    cands = sorted(raiz.glob(f"{cfg['modelo']['nombre']}_*"))
    if not cands:
        raise FileNotFoundError(f"No hay datos en {raiz}. Corre primero descargar.py")
    return cands[-1]


# ----------------------------------------------------------- descarga


def descargar_plazo(cfg: dict, corrida: pd.Timestamp, fxx: int, cargar_existente: bool = True):
    """Descarga (si falta) el GRIB del plazo fxx, lo recorta y guarda el NetCDF.

    Devuelve (Dataset|None, mensaje). Si el NetCDF ya existe: con
    cargar_existente=True lo abre y lo devuelve (lo necesita procesar.py para
    generar mapas sin volver a bajar nada); con False no lo abre, solo avisa
    que ya estaba (uso de descargar.py, que no necesita el Dataset en memoria).
    Si no hay dato para ese plazo, devuelve (None, mensaje).
    """
    import sys

    from herbie import Herbie

    m = cfg["modelo"]
    destino = carpeta_corrida(cfg, corrida) / f"f{fxx:03d}.nc"
    if destino.exists():
        if cargar_existente:
            return xr.open_dataset(destino).load(), f"f{fxx:03d} ya estaba"
        return None, f"f{fxx:03d} ya estaba"
    prioridad = m["fuentes"] if m["nombre"].lower() == "gfs" else ["google", "aws", "ecmwf", "azure"]
    partes = []
    for grupo, b in busquedas(cfg).items():
        H = Herbie(
            corrida,
            model=m["nombre"],
            product=m["producto"],
            fxx=fxx,
            priority=prioridad,
            save_dir=carpeta_corrida(cfg, corrida) / "grib",
            verbose=False,
            **b["kwargs"],
        )
        if H.grib is None:
            return None, f"f{fxx:03d} NO DISPONIBLE ({grupo})"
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
        partes.append(aplanar(ds, cfg["dominio"]))
    if not partes:
        return None, f"f{fxx:03d} SIN DATOS (ninguna búsqueda coincidió)"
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
    return out, f"f{fxx:03d} ok ({len(out.data_vars)} variables)"


# ------------------------------------------------------ búsquedas Herbie


def busquedas(cfg: dict) -> dict[str, dict]:
    """Regex de búsqueda de Herbie por grupo. Devuelve {grupo: {search, kwargs}}.

    GFS: un solo archivo por plazo. IFS (ECMWF abierto 0.1°): archivos
    separados de superficie ("sfc") y de presión ("pl").
    """
    modelo = cfg["modelo"]["nombre"].lower()
    niveles = cfg["niveles"]["descarga"]
    if modelo == "gfs":
        lv = "|".join(str(n) for n in niveles)
        pres = rf":(?:TMP|UGRD|VGRD|RH|HGT|VVEL|TCDC):(?:{lv}) mb:"
        sfc = (
            r":(?:PRMSL:mean sea level|(?:UGRD|VGRD):10 m above ground|GUST:surface"
            r"|(?:TMP|DPT):2 m above ground|LCDC:low cloud layer|MCDC:middle cloud layer"
            r"|HCDC:high cloud layer|HGT:cloud ceiling|VIS:surface|HGT:0C isotherm"
            r"|CAPE:surface|PRATE:surface|CSNOW:surface|CFRZR:surface|CRAIN:surface|CICEP:surface|PRES:surface"
            r"|HGT:surface):(?:anl|\d+ hour fcst):"
        )
        return {"sfc": {"search": sfc, "kwargs": {}}, "pres": {"search": pres, "kwargs": {}}}
    if modelo == "ifs":
        disp = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200]
        lv = "|".join(str(n) for n in niveles if n in disp)
        pres = rf":(?:gh|t|u|v|r|w):(?:{lv}):pl:"
        sfc = r":(?:msl|10u|10v|10fg|2t|2d|lcc|mcc|hcc|sp|tprate|mucape|ptype):sfc:"
        return {
            "sfc": {"search": sfc, "kwargs": {"levtype": "sfc"}},
            "pres": {"search": pres, "kwargs": {"levtype": "pl"}},
        }
    raise ValueError(f"Modelo no soportado: {modelo}")


# ------------------------------------------------- nombres y recorte

# (shortName de cfgrib, typeOfLevel) -> nombre propio. None = cualquier nivel.
NOMBRES = {
    ("prmsl", None): "pnm",
    ("msl", None): "pnm",
    ("u10", None): "u10",
    ("v10", None): "v10",
    ("gust", None): "racha",
    ("fg10", None): "racha",
    ("i10fg", None): "racha",
    ("t2m", None): "t2m",
    ("d2m", None): "td2m",
    ("lcc", None): "nube_baja",
    ("mcc", None): "nube_media",
    ("hcc", None): "nube_alta",
    ("gh", "cloudCeiling"): "techo",
    ("gh", "isothermZero"): "iso0",
    ("vis", None): "vis",
    ("cape", "surface"): "cape",
    ("mucape", None): "cape",
    ("prate", None): "prate",
    ("tprate", None): "prate",
    ("csnow", None): "csnow",
    ("cfrzr", None): "cfrzr",
    ("crain", None): "crain",
    ("cicep", None): "cicep",
    ("ptype", None): "ptipo",
    ("sp", None): "psfc",
    ("orog", None): "hsfc",
    # presión: t u v r gh w tcc quedan con su nombre
}


def _nombre(var: str, tol: str | None) -> str:
    if tol == "isobaricInhPa":
        return var
    return NOMBRES.get((var, tol)) or NOMBRES.get((var, None)) or f"{var}_{tol}"


def recortar(ds: xr.Dataset, dom: dict, margen: float = 2.0) -> xr.Dataset:
    lon = ds["longitude"]
    if float(lon.max()) > 180:
        ds = ds.assign_coords(longitude=((lon + 180) % 360) - 180).sortby("longitude")
    lat_s, lat_n = dom["lat_sur"] - margen, dom["lat_norte"] + margen
    lon_w, lon_e = dom["lon_oeste"] - margen, dom["lon_este"] + margen
    lat = ds["latitude"]
    sl = slice(lat_n, lat_s) if float(lat[0]) > float(lat[-1]) else slice(lat_s, lat_n)
    return ds.sel(latitude=sl, longitude=slice(lon_w, lon_e))


def aplanar(objs, dom: dict) -> xr.Dataset:
    """Junta lo que entrega Herbie/cfgrib (Dataset o lista) en un Dataset con nombres propios."""
    if isinstance(objs, xr.Dataset):
        objs = [objs]
    keep = {"latitude", "longitude", "isobaricInhPa", "time", "step", "valid_time"}
    partes = []
    for d in objs:
        d = recortar(d, dom)
        d = d.drop_vars([c for c in d.coords if c not in keep])
        ren = {}
        for v in d.data_vars:
            tol = d[v].attrs.get("GRIB_typeOfLevel")
            nuevo = _nombre(v, tol)
            if nuevo != v:
                ren[v] = nuevo
        d = d.rename(ren)
        partes.append(d.load())
    out = xr.merge(partes, compat="override", join="exact")
    for v in list(out.data_vars):
        if v.startswith("unknown"):
            out = out.drop_vars(v)
    return out


# ------------------------------------------------------- diagnósticos


def viento_kt(u, v):
    return np.hypot(u, v) * KT


def pres_a_fl(p_hpa: float) -> int:
    """FL aproximado (atmósfera estándar) para un nivel de presión."""
    from metpy.calc import pressure_to_height_std
    from metpy.units import units

    h = pressure_to_height_std(p_hpa * units.hPa).to("ft").magnitude
    return int(round(h / 100.0 / 5.0) * 5)


def viento_a_altura_agl(ds: xr.Dataset, z_agl_m: float):
    """Interpola el viento (u, v en m/s) a una altura sobre el terreno.

    Usa el viento a 10 m como punto inferior y los niveles de presión que
    quedan sobre el terreno (p < psfc). Requiere gh, u, v, u10, v10, hsfc, psfc.
    Devuelve (u, v) como DataArray 2D, NaN donde no se puede.
    """
    req = {"gh", "u", "v", "u10", "v10", "hsfc", "psfc"}
    if not req.issubset(ds.data_vars):
        return None, None
    p = ds["isobaricInhPa"].values
    orden = np.argsort(p)[::-1]  # de abajo hacia arriba
    hs = ds["hsfc"].values
    ps = ds["psfc"].values / 100.0
    prev_z = np.full(hs.shape, 10.0)
    prev_u = ds["u10"].values.copy()
    prev_v = ds["v10"].values.copy()
    ru = np.full(hs.shape, np.nan)
    rv = np.full(hs.shape, np.nan)
    for k in orden:
        zk = ds["gh"].values[k] - hs
        valido = (p[k] < ps) & (zk > prev_z)
        uk, vk = ds["u"].values[k], ds["v"].values[k]
        cond = valido & np.isnan(ru) & (prev_z <= z_agl_m) & (zk >= z_agl_m)
        w = np.where(cond, (z_agl_m - prev_z) / np.where(zk - prev_z == 0, 1, zk - prev_z), 0)
        ru = np.where(cond, prev_u + w * (uk - prev_u), ru)
        rv = np.where(cond, prev_v + w * (vk - prev_v), rv)
        prev_z = np.where(valido, zk, prev_z)
        prev_u = np.where(valido, uk, prev_u)
        prev_v = np.where(valido, vk, prev_v)
    plantilla = ds["u10"]
    return plantilla.copy(data=ru), plantilla.copy(data=rv)


def cizalle_bajo_nivel(ds: xr.Dataset, altura_ft: float):
    """Magnitud de la diferencia vectorial V(altura AGL) - V(10 m), en kt."""
    u, v = viento_a_altura_agl(ds, altura_ft / FT)
    if u is None:
        return None
    return np.hypot(u - ds["u10"], v - ds["v10"]) * KT


def ellrod_ti1(ds: xr.Dataset, p_inf: int = 300, p_sup: int = 250):
    """Índice de turbulencia de Ellrod TI1 (x1e7 s^-2) entre dos niveles.

    TI1 = VWS * DEF. VWS = |dV|/dz entre p_inf y p_sup; DEF = deformación
    total del viento medio de la capa (MetPy).
    """
    import metpy.calc as mpcalc

    niveles = set(int(x) for x in ds["isobaricInhPa"].values)
    if not {p_inf, p_sup}.issubset(niveles):
        return None
    a = ds.sel(isobaricInhPa=p_inf)
    b = ds.sel(isobaricInhPa=p_sup)
    dz = (b["gh"] - a["gh"]).where(lambda x: x > 0)
    vws = np.hypot(b["u"] - a["u"], b["v"] - a["v"]) / dz
    sobra = ["time", "step", "valid_time"]
    um = ((a["u"] + b["u"]) / 2).drop_vars(sobra, errors="ignore").metpy.assign_crs(grid_mapping_name="latitude_longitude")
    vm = ((a["v"] + b["v"]) / 2).drop_vars(sobra, errors="ignore").metpy.assign_crs(grid_mapping_name="latitude_longitude")
    um.attrs["units"] = "m/s"
    vm.attrs["units"] = "m/s"
    defo = mpcalc.total_deformation(um, vm).metpy.dequantify()
    return (vws * defo) * 1e7


def vorticidad_rel(ds: xr.Dataset, p: int = 500):
    """Vorticidad relativa (x1e-5 s⁻¹) en un nivel de presión (MetPy).

    Convención matemática estándar (igual que Ellrod TI1): en el hemisferio
    sur un ciclón (giro horario) da vorticidad relativa NEGATIVA, al revés
    que en el HN. Devuelve None si el nivel no está disponible.
    """
    import metpy.calc as mpcalc

    if p not in ds["isobaricInhPa"].values:
        return None
    d = ds.sel(isobaricInhPa=p)
    sobra = ["time", "step", "valid_time"]
    u = d["u"].drop_vars(sobra, errors="ignore").metpy.assign_crs(grid_mapping_name="latitude_longitude")
    v = d["v"].drop_vars(sobra, errors="ignore").metpy.assign_crs(grid_mapping_name="latitude_longitude")
    u.attrs["units"] = "m/s"
    v.attrs["units"] = "m/s"
    vort = mpcalc.vorticity(u, v).metpy.dequantify()
    return vort * 1e5


def humedad_mezcla_2m(ds: xr.Dataset):
    """HR (%) y razón de mezcla (g/kg) a 2 m, vía MetPy a partir de T/Td 2 m.

    Usa psfc si está (si no, 1013.25 hPa fijo: error menor a esta altura).
    Devuelve (hr2m, mezcla2m) o (None, None) si falta t2m/td2m.
    """
    import metpy.calc as mpcalc
    from metpy.units import units

    if "t2m" not in ds or "td2m" not in ds:
        return None, None
    t2 = ds["t2m"].values * units.kelvin
    td2 = ds["td2m"].values * units.kelvin
    if "psfc" in ds:
        p = (ds["psfc"].values / 100.0) * units.hPa
    else:
        p = np.full_like(ds["t2m"].values, 1013.25) * units.hPa
    hr = mpcalc.relative_humidity_from_dewpoint(t2, td2).to("dimensionless")
    w = mpcalc.mixing_ratio_from_relative_humidity(p, t2, hr).to("g/kg")
    plantilla = ds["t2m"]
    return plantilla.copy(data=hr.magnitude * 100), plantilla.copy(data=w.magnitude)


def potencial_engelamiento(ds: xr.Dataset, t_max=0.0, t_min=-15.0, hr_min=80.0, nube_min=50.0):
    """Proxy simple de engelamiento: HR máxima en niveles con T entre t_min y t_max,
    HR >= hr_min y, si el modelo la trae, nubosidad del nivel >= nube_min.

    Devuelve (hr_max, nivel_hpa_de_esa_hr). Solo niveles sobre el terreno.
    No es un producto oficial de engelamiento: el GFS 0.25° no trae ICSEV.
    """
    t = ds["t"] - 273.15
    r = ds["r"]
    ok = (t <= t_max) & (t >= t_min) & (r >= hr_min)
    if "tcc" in ds:
        ok = ok & (ds["tcc"] >= nube_min)
    if "psfc" in ds:
        ok = ok & (ds["isobaricInhPa"] * 100 < ds["psfc"])
    rr = r.where(ok)
    hr_max = rr.max("isobaricInhPa")
    lev = rr.fillna(-1).idxmax("isobaricInhPa").where(hr_max.notnull())
    return hr_max, lev


def interp_punto(ds: xr.Dataset, lat: float, lon: float, metodo: str = "linear") -> xr.Dataset:
    if metodo == "nearest":
        return ds.sel(latitude=lat, longitude=lon, method="nearest")
    return ds.interp(latitude=lat, longitude=lon, method="linear")


def direccion(u, v):
    """Dirección meteorológica (de dónde viene), en grados."""
    return (270.0 - np.degrees(np.arctan2(v, u))) % 360.0
