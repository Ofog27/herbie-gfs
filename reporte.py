"""Arma un reporte HTML navegable con los mapas, meteogramas y set FIR ya generados.

No descarga ni calcula nada nuevo: solo junta en una página los PNG/CSV/txt que
ya produjeron mapas.py, meteogramas.py y set_fir.py para una corrida.

Uso:
    python reporte.py                       # última corrida descargada
    python reporte.py --carpeta datos/gfs_2026122106
    python reporte.py --modelo ifs

Abre salida/<corrida>/reporte.html en el navegador.
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import pandas as pd

import comun

TIPOS_PLAZO = [
    ("sup", "Superficie", ["sup.png"]),
    ("fl", "Niveles (FL)", None),  # fl*.png, varios por plazo
    ("nubes", "Nubes / techo / vis", ["nubes_vis.png"]),
    ("hielo", "Engelamiento", ["engelamiento.png"]),
    ("cizalle", "Cizalle / turbulencia", ["cizalle_turb.png"]),
    ("precip", "Precipitación / CAPE", ["precip_cape.png"]),
    ("humedad", "Humedad", ["humedad.png"]),
    ("frente", "Paso frontal", ["frente.png"]),
    ("vort", "Vorticidad 500 hPa", ["vort500hpa.png"]),
    ("niebla", "Niebla", ["niebla.png"]),
    ("ts", "Potencial TS/CB", ["ts.png"]),
]

CSS = """
:root { color-scheme: light; --bar: #0b3d5c; --acento2: #c0620a; --borde: #ccd6e0; --tenue: #5a6b7a; }
* { box-sizing: border-box; min-width: 0; }
body { margin: 0; background: #fff; color: #111;
  font: 15px/1.45 Arial, Helvetica, sans-serif; }
header { background: var(--bar); color: #fff; padding: 12px 18px;
  display: flex; flex-wrap: wrap; gap: 6px 18px; align-items: center;
  position: sticky; top: 0; z-index: 10; }
header h1 { margin: 0 12px 0 0; font-size: 19px; }
header p { margin: 0; color: #cfe3ef; font-size: 12px; flex-basis: 100%; }
nav { display: flex; gap: 4px; padding: 8px 18px 0; background: #eef4f9;
  border-bottom: 1px solid var(--borde); flex-wrap: wrap; position: sticky; top: 64px; z-index: 9; }
nav button { background: transparent; border: 1px solid var(--borde); border-bottom: 0; color: var(--tenue);
  padding: 8px 14px; border-radius: 6px 6px 0 0; cursor: pointer; font: 14px Arial; min-height: 36px; }
nav button.activo { background: var(--bar); color: #fff; border-color: var(--bar); font-weight: 700; }
main { padding: 16px 18px 60px; max-width: 1400px; margin: 0 auto; }
section.vista { display: none; }
section.vista.activa { display: block; }
h2 { font-size: 16px; color: var(--bar); border-bottom: 2px solid var(--bar); padding-bottom: 6px; }
h3 { font-size: 13px; color: var(--acento2); margin-top: 22px; }
h4 { font-size: 12px; color: var(--tenue); margin: 14px 0 6px; }
.fila-plazos-nav { margin: 10px 0 16px; }
.fila-plazos { display: flex; gap: 6px; flex-wrap: wrap; }
.fila-plazos button { background: #eef4f9; border: 1px solid var(--borde); color: #111;
  padding: 7px 12px; border-radius: 5px; cursor: pointer; font-size: 13px; min-height: 34px; }
.fila-plazos button.activo { background: var(--acento2); color: #fff; border-color: var(--acento2); font-weight: 700; }
.fila-flechas { display: flex; justify-content: space-between; gap: 8px; margin-top: 10px; }
button.flecha { background: var(--bar); color: #fff; border: 1px solid var(--bar); border-radius: 5px;
  cursor: pointer; font-size: 14px; padding: 8px 18px; min-height: 36px; }
button.flecha:disabled { background: #eef4f9; color: var(--borde); border-color: var(--borde); cursor: default; }
.grilla-tipos { display: grid; grid-template-columns: repeat(auto-fit, minmax(90px, 1fr)); gap: 6px;
  margin: 8px 0 14px; max-width: 760px; }
.grilla-tipos button { background: #eef4f9; border: 1px solid var(--borde); color: #111;
  padding: 6px 4px; border-radius: 5px; cursor: pointer; font-size: 11.5px; }
.grilla-tipos button.activo { background: var(--bar); color: #fff; border-color: var(--bar); font-weight: 700; }
img.mapa { max-width: 100%; border: 1px solid var(--borde); border-radius: 6px; background: #fff; display: block; }
.tarjeta { background: #f7f9fb; border: 1px solid var(--borde); border-radius: 8px; padding: 14px; margin-bottom: 18px; }
.aero-tabs { display: flex; gap: 4px; margin-bottom: 10px; flex-wrap: wrap; }
.aero-tabs button { background: #eef4f9; border: 1px solid var(--borde); color: #111;
  padding: 7px 12px; border-radius: 5px; cursor: pointer; font-size: 13px; min-height: 34px; }
.aero-tabs button.activo { background: var(--bar); color: #fff; border-color: var(--bar); font-weight: 700; }
.skewt-fila { display: flex; gap: 10px; flex-wrap: wrap; }
.skewt-fila img { max-width: 360px; }
a.csv { color: var(--bar); font-size: 12px; }
pre.gamet { background: #f7f9fb; border: 1px solid var(--borde); border-radius: 6px; padding: 12px;
  overflow-x: auto; font-size: 12px; line-height: 1.35; white-space: pre; color: #111; }
.aviso { color: var(--tenue); font-size: 12px; }
#estado { padding: 8px 18px; font-size: 13px; background: #eef4f9; border-bottom: 1px solid var(--borde); }
button.imprimir { background: #fff; color: var(--bar); font: 14px Arial; font-weight: 700;
  padding: 7px 14px; border-radius: 6px; border: 1px solid #9bb; cursor: pointer; min-height: 36px; }
@media print {
  header .noprint, nav, #estado, button { display: none; }
  body { background: #fff; }
  main { padding: 0; max-width: none; }
  section.vista { display: block !important; }
  img.mapa { max-width: 100%; page-break-inside: avoid; }
  @page { size: landscape; margin: 8mm; }
}
"""

JS = """
function imprimir() { window.print(); }
function mostrarVista(id) {
  document.querySelectorAll('section.vista').forEach(s => s.classList.toggle('activa', s.id === id));
  document.querySelectorAll('nav button').forEach(b => b.classList.toggle('activo', b.dataset.vista === id));
}
function mostrarPlazo(sec, f) {
  const root = document.getElementById(sec);
  root.querySelectorAll('.panel-plazo').forEach(p => p.classList.toggle('activa2', p.dataset.f === f));
  root.querySelectorAll('.fila-plazos button').forEach(b => b.classList.toggle('activo', b.dataset.f === f));
  actualizarFlechas(sec);
}
function actualizarFlechas(sec) {
  const root = document.getElementById(sec);
  const botones = Array.from(root.querySelectorAll('.fila-plazos button'));
  const i = botones.findIndex(b => b.classList.contains('activo'));
  const prev = root.querySelector('.flecha-prev');
  const next = root.querySelector('.flecha-next');
  if (prev) prev.disabled = i <= 0;
  if (next) next.disabled = i === -1 || i >= botones.length - 1;
}
function moverPlazo(sec, delta) {
  const root = document.getElementById(sec);
  const botones = Array.from(root.querySelectorAll('.fila-plazos button'));
  if (!botones.length) return;
  let i = botones.findIndex(b => b.classList.contains('activo'));
  if (i === -1) i = 0;
  i = Math.min(Math.max(i + delta, 0), botones.length - 1);
  mostrarPlazo(sec, botones[i].dataset.f);
}
function mostrarTipo(sec, f, tipo) {
  const root = document.querySelector(`#${sec} .panel-plazo[data-f="${f}"]`);
  root.querySelectorAll('.img-tipo').forEach(i => i.style.display = (i.dataset.tipo === tipo ? 'block' : 'none'));
  root.querySelectorAll('.grilla-tipos button').forEach(b => b.classList.toggle('activo', b.dataset.tipo === tipo));
}
function mostrarAero(icao) {
  document.querySelectorAll('.aero-bloque').forEach(b => b.style.display = (b.dataset.icao === icao ? 'block' : 'none'));
  document.querySelectorAll('.aero-tabs button').forEach(b => b.classList.toggle('activo', b.dataset.icao === icao));
}
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('section.vista').forEach(sec => {
    const primero = sec.querySelector('.panel-plazo');
    if (!primero) return;
    mostrarPlazo(sec.id, primero.dataset.f);
    const img = primero.querySelector('.img-tipo');
    if (img) mostrarTipo(sec.id, primero.dataset.f, img.dataset.tipo);
  });
});
"""

STYLE_PANEL_ACTIVA = """
.panel-plazo { display: none; }
.panel-plazo.activa2 { display: block; }
"""


def fila_con_flechas(sec: str, botones_html: str) -> str:
    return (
        '<div class="fila-plazos-nav">'
        f'<div class="fila-plazos">{botones_html}</div>'
        '<div class="fila-flechas">'
        f'<button class="flecha flecha-prev" onclick="moverPlazo(\'{sec}\',-1)" '
        'aria-label="Hora anterior">\u25c0 Anterior</button>'
        f'<button class="flecha flecha-next" onclick="moverPlazo(\'{sec}\',1)" '
        'aria-label="Hora siguiente">Siguiente \u25b6</button>'
        "</div>"
        "</div>"
    )


def plazos_disponibles(raiz: Path) -> list[str]:
    return sorted(
        (p.name for p in raiz.iterdir() if p.is_dir() and re.fullmatch(r"f\d{3}", p.name)),
    )


def tipos_en_plazo(carpeta: Path) -> list[tuple[str, str, list[str]]]:
    out = []
    for clave, titulo, archivos in TIPOS_PLAZO:
        if archivos is None:  # fl*.png: uno o más por nivel
            encontrados = sorted(carpeta.glob("fl*.png"))
            if encontrados:
                out.append((clave, titulo, [f.name for f in encontrados]))
        elif all((carpeta / a).exists() for a in archivos):
            out.append((clave, titulo, archivos))
    return out


def seccion_plazos(raiz: Path, modelo: str, corrida_txt: str) -> str:
    plazos = plazos_disponibles(raiz)
    if not plazos:
        return '<section id="plazos" class="vista"><p class="aviso">Sin mapas por plazo.</p></section>'
    botones_plazo = "".join(
        f'<button data-f="{f}" onclick="mostrarPlazo(\'plazos\',\'{f}\')">{int(f[1:])} h</button>'
        for f in plazos
    )
    paneles = []
    for f in plazos:
        carpeta = raiz / f
        tipos = tipos_en_plazo(carpeta)
        botones_tipo = "".join(
            f'<button data-tipo="{clave}" onclick="mostrarTipo(\'plazos\',\'{f}\',\'{clave}\')">{titulo}</button>'
            for clave, titulo, _ in tipos
        )
        imgs = []
        for clave, _titulo, archivos in tipos:
            for a in archivos:
                imgs.append(
                    f'<img class="mapa img-tipo" data-tipo="{clave}" loading="lazy" '
                    f'src="{f}/{html.escape(a)}" alt="{html.escape(a)}">'
                )
        paneles.append(
            f'<div class="panel-plazo" data-f="{f}">'
            f'<div class="grilla-tipos">{botones_tipo}</div>'
            f'{"".join(imgs)}'
            f"</div>"
        )
    return (
        '<section id="plazos" class="vista">'
        f"<h2>{modelo.upper()} {corrida_txt} — mapas por plazo</h2>"
        f"{fila_con_flechas('plazos', botones_plazo)}"
        f"{''.join(paneles)}"
        "</section>"
    )


def seccion_aerodromos(raiz_aero: Path, cfg: dict) -> str:
    if not raiz_aero.exists():
        return '<section id="aerodromos" class="vista"><p class="aviso">Sin datos de aeródromos.</p></section>'
    aeros = cfg["aerodromos"]
    botones = "".join(
        f'<button data-icao="{a["icao"]}" onclick="mostrarAero(\'{a["icao"]}\')">{a["icao"]}</button>'
        for a in aeros
    )
    bloques = []
    for a in aeros:
        icao = a["icao"]
        meteo = raiz_aero / f"meteograma_{icao}.png"
        corte = raiz_aero / f"corte_{icao}.png"
        skewts = sorted(raiz_aero.glob(f"skewt_{icao}_f*.png"))
        skewts_bn = sorted(raiz_aero.glob(f"skewt_bn_{icao}_f*.png"))
        taf = raiz_aero / f"taf_{icao}.txt"
        csv = raiz_aero / f"{icao}.csv"
        partes = [f'<h3>{icao} — {html.escape(a["nombre"])}</h3>']
        if meteo.exists():
            partes.append(f'<img class="mapa" loading="lazy" src="aerodromos/{meteo.name}" alt="meteograma {icao}">')
        if taf.exists():
            txt = html.escape(taf.read_text(encoding="utf-8"))
            partes.append(f'<h4>TAF propuesto (borrador automático, no oficial)</h4><pre class="gamet">{txt}</pre>')
        if corte.exists():
            partes.append(f'<img class="mapa" loading="lazy" src="aerodromos/{corte.name}" alt="corte {icao}">')
        if skewts:
            partes.append('<h4>Skew-T</h4><div class="skewt-fila">' + "".join(
                f'<img loading="lazy" src="aerodromos/{s.name}" alt="{s.name}">' for s in skewts
            ) + "</div>")
        if skewts_bn:
            partes.append('<h4>Bajo nivel (&lt;5000 ft AGL)</h4><div class="skewt-fila">' + "".join(
                f'<img loading="lazy" src="aerodromos/{s.name}" alt="{s.name}">' for s in skewts_bn
            ) + "</div>")
        if csv.exists():
            partes.append(f'<p><a class="csv" href="aerodromos/{csv.name}">{csv.name}</a></p>')
        bloques.append(f'<div class="aero-bloque" data-icao="{icao}">{"".join(partes)}</div>')
    return (
        '<section id="aerodromos" class="vista">'
        "<h2>Aeródromos</h2>"
        f'<div class="aero-tabs">{botones}</div>'
        f"{''.join(bloques)}"
        "</section>"
    )


def seccion_set_fir(raiz_fir: Path) -> str:
    if not raiz_fir.exists():
        return '<section id="setfir" class="vista"><p class="aviso">No se corrió set_fir.py para esta corrida.</p></section>'
    paneles = sorted(raiz_fir.glob("panel_f*.png"))
    plazos = [re.search(r"f(\d{3})", p.name).group(0) for p in paneles]
    botones = "".join(
        f'<button data-f="{f}" onclick="mostrarPlazo(\'setfir\',\'{f}\')">{int(f[1:])} h</button>'
        for f in plazos
    )
    paneles_html = []
    for f, p in zip(plazos, paneles):
        corte = raiz_fir / f"corte_fir_{f}.png"
        corte_img = f'<img class="mapa" loading="lazy" src="set_fir/{corte.name}" alt="{corte.name}">' if corte.exists() else ""
        paneles_html.append(
            f'<div class="panel-plazo" data-f="{f}"><img class="mapa img-tipo" data-tipo="panel" loading="lazy" '
            f'src="set_fir/{p.name}" alt="{p.name}">{corte_img}</div>'
        )
    paneles_html = "".join(paneles_html)
    resumen_fir = raiz_fir / "resumen_FIR.png"
    resumen_txt = raiz_fir / "resumen_gamet.txt"
    csv = raiz_fir / "fenomenos_aerodromos.csv"
    extra = []
    if resumen_fir.exists():
        extra.append(f'<h3>Evolución por sector</h3><img class="mapa" loading="lazy" src="set_fir/{resumen_fir.name}">')
    if resumen_txt.exists():
        txt = html.escape(resumen_txt.read_text(encoding="utf-8"))
        extra.append(f"<h3>Resumen tipo GAMET</h3><pre class=\"gamet\">{txt}</pre>")
    if csv.exists():
        extra.append(f'<p><a class="csv" href="set_fir/{csv.name}">{csv.name}</a></p>')
    return (
        '<section id="setfir" class="vista">'
        "<h2>Set FIR SCCZ</h2>"
        f"{fila_con_flechas('setfir', botones)}"
        f"{paneles_html}"
        f"{''.join(extra)}"
        "</section>"
    )


def actualizar_acceso_directo(destino: Path) -> None:
    """Symlink en el Escritorio que siempre apunta al último reporte.html generado."""
    escritorio = Path.home() / "Desktop"
    if not escritorio.is_dir():
        return
    acceso = escritorio / "Reporte FIR SCCZ.html"
    try:
        if acceso.is_symlink() or acceso.exists():
            acceso.unlink()
        acceso.symlink_to(destino.resolve())
        print(f"Acceso directo: {acceso}")
    except OSError as e:
        print(f"  no se pudo crear el acceso directo en {escritorio}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--modelo", choices=["gfs", "ifs"], help="cambia el modelo de config.toml")
    ap.add_argument("--carpeta", default=None, help="carpeta de datos de una corrida")
    a = ap.parse_args()

    cfg = comun.aplicar_modelo(comun.cargar_config(a.config), a.modelo)
    carpeta = Path(a.carpeta) if a.carpeta else comun.ultima_corrida_local(cfg)
    m = re.fullmatch(r"(gfs|ifs)_(\d{10})", carpeta.name)
    if m:
        modelo = m.group(1)
        corrida_txt = pd.to_datetime(m.group(2), format="%Y%m%d%H").strftime("%d/%m/%Y %HZ")
    else:
        modelo, corrida_txt = cfg["modelo"]["nombre"], carpeta.name

    raiz = Path(cfg["salida"]["mapas"]) / carpeta.name
    if not raiz.exists():
        raise SystemExit(f"No hay mapas en {raiz}. Corre primero mapas.py / meteogramas.py / set_fir.py")

    html_doc = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reporte {modelo.upper()} {corrida_txt} — FIR SCCZ</title>
<style>{CSS}{STYLE_PANEL_ACTIVA}</style>
</head>
<body>
<header>
  <h1>FIR SCCZ — {modelo.upper()} corrida {corrida_txt}</h1>
  <button class="imprimir noprint" onclick="imprimir()">Imprimir / PDF</button>
  <p>Reporte generado a partir de los mapas, meteogramas y set FIR ya calculados. No es un producto oficial.</p>
</header>
<nav>
  <button data-vista="setfir" onclick="mostrarVista('setfir')">Set FIR</button>
  <button data-vista="plazos" onclick="mostrarVista('plazos')">Mapas por plazo</button>
  <button data-vista="aerodromos" onclick="mostrarVista('aerodromos')">Aeródromos</button>
</nav>
<div id="estado">Borrador automático (proxy sin calibrar con PIREP/SIGMET): revísalo antes de usarlo operativamente.</div>
<main>
{seccion_set_fir(raiz / "set_fir")}
{seccion_plazos(raiz, modelo, corrida_txt)}
{seccion_aerodromos(raiz / "aerodromos", cfg)}
</main>
<script>{JS}
mostrarVista('setfir');
</script>
</body>
</html>
"""
    destino = raiz / "reporte.html"
    destino.write_text(html_doc, encoding="utf-8")
    print(f"Reporte en {destino}")
    actualizar_acceso_directo(destino)


if __name__ == "__main__":
    main()
