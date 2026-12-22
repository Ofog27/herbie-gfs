# herbie-gfs: GFS e IFS para la FIR SCCZ en tu Mac

Reemplazo casero de WINGRIDDS. Baja GFS 0.25° (o ECMWF IFS abierto 0.1°) con **Herbie**, recorta a la FIR SCCZ y hace mapas y diagnósticos con **MetPy**.

Probado el 21-12-2026 con GFS 06Z (0-48 h cada 3 h) e IFS 00Z (0 y 6 h). Herbie 2026.11.0, MetPy 1.7.1.

## 1. Instalar (una vez)

Lo más simple en Mac con chip Apple es conda (Miniforge), porque trae `eccodes` compilado.

```
brew install miniforge
conda init zsh
```

Cierra y abre la Terminal. Luego, en esta carpeta:

```
conda env create -f environment.yml
conda activate herbie-gfs
```

Alternativa con pip: `pip install -r requirements.txt` (Python 3.11 o más nuevo). En Linux funcionó; en Mac no lo probé. Si falla `eccodes` o `cfgrib`, usa conda.

La primera vez que hagas mapas, Cartopy baja las costas de Natural Earth (necesita internet una vez).

## 2. Usar

```
conda activate herbie-gfs
./correr_todo.sh          # GFS + IFS, todo y el set FIR comparado (recomendado)
./correr_todo.sh gfs      # solo GFS
./correr_todo.sh ifs      # solo ECMWF IFS
```

`correr_todo.sh` usa `procesar.py` para el modelo que genera mapas: por cada
plazo, descarga, genera sus mapas y su corte FIR y junta el punto de cada
aeródromo, todo en el mismo proceso y sin pasar por un NetCDF que otro script
tenga que volver a abrir (el NetCDF igual se guarda, para poder reanudar o
regenerar algo suelto después). `descargar.py`, `mapas.py`, `meteogramas.py`
y `corte_fir.py` siguen andando solos, por si querés bajar sin generar nada o
regenerar un mapa puntual:

```
python procesar.py                               # última corrida: descarga+mapas+corte+aeródromos
python procesar.py --modelo ifs
python procesar.py --tipos sup fl vort           # solo esos tipos de mapa
python procesar.py --plazos 0 24 3               # inicio fin paso

python descargar.py --corrida "2026-12-21 06:00" # descarga suelta, una corrida puntual (UTC)
python mapas.py --plazos 12 24 --tipos sup fl    # regenerar solo algunos mapas de una corrida ya bajada
python meteogramas.py --icao SCCI SCGZ
python descargar.py --modelo ifs                 # IFS para comparar
python set_fir.py                                # set FIR (usa el IFS si está)
python reporte.py                                # junta todo en salida/<corrida>/reporte.html
```

El `reporte.html` sigue el mismo estilo que los otros productos (barra azul, Arial,
fondo claro) e incluye botón "Imprimir / PDF".

Si un plazo falla, vuelve a correr `descargar.py`: solo baja lo que falta.

Tiempos en la prueba: descarga GFS 0-48 h en 3 min 21 s (70 MB de NetCDF), IFS 0-48 h en 4 min 30 s, mapas en 2 min (56 MB de PNG), meteogramas en 15 s y set FIR en 37 s. Borra carpetas viejas de `datos/` y `salida/` cuando quieras.

## 3. Qué produce y para qué

Por plazo, en `salida/<modelo>_<corrida>/fXXX/`:

| Archivo | Contenido | Uso |
|---|---|---|
| `sup.png` | PNM, viento 10 m, rachas; contorno 30 kt | TAF viento/rachas, GAMET SFC WSPD, PSYS, QNH mínimo |
| `flXXX_<p>hPa.png` | 850, 700, 500, 300, 250 hPa: isotacas, barbas, T, geopotencial | GAMET vientos/temperaturas en altura, chorro |
| `nubes_vis.png` | Nubes baja y media, techo (miles de ft) y visibilidad (m) por categorías TAF | TAF techo/vis, GAMET SIG CLD y SFC VIS |
| `engelamiento.png` | Nube ≥50 % con T entre 0 y -15 °C y HR ≥80 %; isoterma 0 °C en FL | GAMET ICE y FZLVL |
| `cizalle_turb.png` | Cizalle 10 m-2000 ft AGL (kt) y Ellrod TI1 300-250 hPa | TAF WS, GAMET TURB, CAT en ruta |
| `precip_cape.png` | Precipitación (mm/h), nieve, lluvia engelante, CAPE | TAF SHRA/SHSN/TS, GAMET SIGWX |
| `humedad.png` | HR 850 y 700 hPa con ascenso en 700 hPa | Capas nubosas y precipitación |
| `frente.png` | Espesor 1000-500 hPa (dam), tipo de precipitación (lluvia/nieve/aguanieve/lluvia engelante), PNM y centros H/L | Paso de banda frontal (proxy sinóptico) |
| `vort500hpa.png` | Vorticidad relativa 500 hPa (MetPy) y geopotencial (dam); en el HS, ciclónico = negativo | Apoyo sinóptico a vaguada/ciclogénesis, PVA adelante de la vaguada |
| `niebla.png` | HR 2 m, viento 10 m, razón de mezcla 2 m y potencial de niebla combinado (HR≥95%, viento≤8 kt, mezcla≥1.5 g/kg) | Niebla de radiación/advección (proxy, sin calibrar) |
| `ts.png` | Potencial de TS/CB (CAPE≥`ts_cape` y precip≥`ts_mmh`, igual criterio que `set_fir.py`) y SH/TCU | Dónde podría haber tormenta/chubascos, proxy sin calibrar |

Por aeródromo (SCCI, SCHR, SCNT, SCFM, SCGZ), en `salida/<modelo>_<corrida>/aerodromos/`:

| Archivo | Contenido |
|---|---|
| `meteograma_<ICAO>.png` | Viento y racha, T/Td, isoterma 0 °C, nubes y techo, vis y precipitación, PNM y cizalle |
| `taf_<ICAO>.txt` | Borrador de TAF simplificado (grupo inicial + FM en cada cambio significativo), NO oficial |
| `corte_<ICAO>.png` | Tiempo-altura (estilo WINGRIDDS/BUFKIT): HR, nube ≥50 %, isotermas (0 y -15 °C marcadas) y viento por FL |
| `skewt_<ICAO>_fXXX.png` | Sondeo del modelo en los plazos de `skewt_plazos_h` (cada 6 h, 0-72 h) |
| `skewt_bn_<ICAO>_fXXX.png` | Mismo sondeo recortado a <5000 ft AGL: capa límite, inversiones y niebla |
| `<ICAO>.csv` | Serie por plazo: viento, racha, T, Td, PNM, nubes, techo, vis, precipitación, iso 0, cizalle y viento/T en 850/700/500 |

Elegí este set porque cubre los ítems del TAF (viento, vis, tiempo, nubes, WS) y del GAMET (SFC WSPD, SFC VIS, SIG CLD, ICE, TURB, FZLVL, PSYS, vientos/temperaturas por nivel). El corte tiempo-altura y el Skew-T son lo que más se usaba de WINGRIDDS.

**TAF propuesto:** es un borrador automático y simplificado, no un TAF oficial. Usa los mismos umbrales de `config.toml [set_fir]` (viento, vis, techo, SH/TS por CAPE+precipitación) y solo emite grupos iniciales y `FM`: no distingue `BECMG`/`TEMPO`/`PROB`, porque esa distinción depende del juicio del pronosticador y un modelo determinista no la puede dar solo. Validez de 24 h, igual que los TAF reales de la FIR SCCZ. Revisar siempre contra METAR/observación antes de usarlo.

Ejemplos reales de GFS 06Z del 21-12-2026 en `ejemplos/`.

## 3b. Set FIR SCCZ (`set_fir.py`): lo más significativo

En `salida/<corrida>/set_fir/`:

- `panel_fXXX.png`: 9 mapas por plazo, con los sectores NORTE, CENTRAL y SUR y los puntos WT47, WT51, WT55 y WT60.
  1. **SFC:** viento medio ≥30 kt, visibilidad <5000 m y techo <1000 ft (criterios GAMET).
  2. **SIGWX:** SH/TCU, TS/CB potencial, nieve y precipitación engelante.
  3. **FZLVL y PNM** para MNM QNH.
  4. **ICE FL000-100** y 5. **ICE FL100-200** (LGT/MOD).
  6. **MTW:** ondas de montaña.
  7. **TURB FL000-100**, 8. **FL100-250** y 9. **FL250-450 (CAT)**, en LGT/MOD/SEV, con la cizalle de bajo nivel y el jet.
- `resumen_gamet.txt`: por ventana GAMET (0000/0600 con datos de 03 UTC, etc.) y sector: SFC WSPD, SFC VIS, SIG CLD, SIGWX, ICE y TURB por capas de FL con % de área, MTW, FZLVL y MNM QNH, más la tabla WIND/T en WT47-WT60 a 2000, 5000, 7000, 10000, 12000 y 15000 ft. GFS afuera, IFS entre [ ]. Es ayuda para redactar, no un GAMET.
- `resumen_FIR.png`: evolución por sector (GFS continuo, IFS punteado): viento máximo, área con TURB MOD+, ICE MOD, MTW y SH/TCU.
- `fenomenos_aerodromos.csv`: por plazo y aeródromo: viento, vis, techo, SH/TS, nieve, ICE y TURB con FL, cizalle, MTW y FZLVL.

**Qué es medición del modelo y qué es proxy:**

| Producto | Base | Estado |
|---|---|---|
| Viento, PNM, FZLVL, WIND/T | Campos del modelo | Directo |
| Vis, techo | Campos GFS | Directo pero débil en Magallanes (solo GFS) |
| SH/TCU, TS/CB | Precipitación + CAPE + T500 ≤ -30 °C | Proxy. Umbrales de tu patrón de chubascos con aire frío (CAPE 10-130) |
| ICE | Nube del nivel + T (0 a -15 °C) + HR; MOD con HR ≥90 %, nube ≥80 % y ascenso | Proxy, calibrar. Sin SEV. Con IFS no hay nube por nivel: solo T y HR |
| TURB | Cizalle vertical (kt/1000 ft) entre niveles estándar + Ellrod TI1 sobre 600 hPa + viento fuerte sobre tierra | Proxy, calibrar con PIREP/SIGMET |
| MTW | Viento perpendicular al relieve en 700 hPa ≥30 kt (SEV ≥50) + terreno ≥1000 m + capa estable 850-600 hPa | Proxy, solo GFS (IFS abierto no trae terreno). El GFS no resuelve las ondas en sí |

**GFS e IFS:** el panel sale del modelo principal (GFS por defecto, que trae vis, techo, isoterma 0 y terreno). El resumen y la evolución ponen el IFS al lado cuando hay un IFS descargado con la misma hora de validez. IFS 0.1° suele ser mejor en viento de superficie y QNH, y sirve como segunda opinión en ICE y TURB.

Los umbrales están en `config.toml`, sección `[set_fir]`. Los sectores son bandas de latitud aproximadas (47-51, 51-55 y 55-60 °S, entre 80 y 60 °W): ajústalos a los límites reales de la FIR.

## 3c. Corte FIR SCHR-SCNT-SCCI-SCGZ-lat60 (`corte_fir.py`)

Corte distancia-altura (estilo GRAMET de OGIMET / WINGRIDDS) a lo largo del eje
norte-sur de la FIR: Cochrane, Natales, Punta Arenas, Puerto Williams y el
punto WT60 (~lat 60). En `salida/<corrida>/set_fir/corte_fir_fXXX.png`:

- HR y nube ≥50 % (verde/gris), isotermas (rojo, 0 °C grueso, -15 °C azul punteado) y viento por nivel, igual que `corte_<ICAO>.png` pero en distancia en vez de tiempo.
- Engelamiento (naranjo: `...` LGT, `xxx` MOD) y turbulencia (morado: `//` MOD, `\\` SEV): mismas categorías y umbrales que `set_fir.py` (`[set_fir]` en `config.toml`), interpoladas sobre la ruta.
- Franja inferior: techo y visibilidad, con marcas de SH/TCU, TS/CB, nieve y lluvia engelante.

Igual que el set FIR, es ayuda para el pronosticador: ICE y TURB son proxies, calibrar con PIREP/SIGMET.

## 4. Ajustes (`config.toml`)

- `[dominio]`: límites de la FIR (por defecto 40-60 °S, 90-60 °W).
- `plazos_h`: horizonte y paso. GFS 0.25° publica cada 1 h hasta 120 h y cada 3 h hasta 384 h.
- `[niveles]`: niveles que se bajan y los que tienen mapa.
- `[cizalle]`, `[engelamiento]`: alturas y umbrales.
- `[[aerodromos]]`: agrega o quita aeródromos (lat/lon de Airfield Directory, OpenAIP).
- `procesos`: descargas en paralelo; bájalo si el Mac se pone lento.

## 5. Límites que debes tener presentes

- **Modelo crudo.** GFS 0.25° (~28 km) no resuelve la orografía fina de Magallanes. Techo y visibilidad del GFS son débiles para TAF; úsalos como tendencia, con tus reglas de calibración.
- **Engelamiento** es un proxy (nube + T + HR). El GFS 0.25° no trae un campo de severidad de engelamiento (lo busqué en el inventario y no está).
- **Ellrod TI1 y cizalle vertical:** los cortes (TI1 4/8/12 x1e-7 s⁻²; cizalle 5/7/10 kt/1000 ft, 7/10/14 bajo FL100) son reglas prácticas, no valores validados en la FIR. En la prueba del 21-12 el SEV salió en 5-17 % de los sectores en FL220-390 con el chorro: probablemente sobreestima, conviene subirlos si los PIREP no lo respaldan.
- **Techo del GFS:** no confirmé si viene sobre el terreno o sobre el mar. En tus cuatro aeródromos (88-216 ft) la diferencia es mínima. La isoterma 0 °C viene como altura geopotencial (sobre el mar).
- **IFS abierto** no trae techo, visibilidad, isoterma 0 °C ni altura del terreno. Por eso con IFS esos paneles salen vacíos y no hay cizalle de bajo nivel.
- **HRRR no sirve aquí:** solo cubre Estados Unidos.
- Fuentes: GFS desde AWS (NOAA Open Data) y NOMADS como respaldo; IFS desde Google Cloud, AWS, ECMWF o Azure.

## 6. Correrlo solo (opcional)

Con `crontab -e`, por ejemplo a las 05:15 y 11:15 hora local (corridas 00Z y 06Z ya publicadas):

```
15 5,11 * * * cd /RUTA/herbie-gfs && PATH=/opt/homebrew/Caskroom/miniforge/base/envs/herbie-gfs/bin:$PATH ./correr_todo.sh
```

La ruta de Python depende de tu instalación: confírmala con `conda activate herbie-gfs && which python`.

## Archivos

- `config.toml`: configuración.
- `comun.py`: descarga, recorte, nombres de variables y diagnósticos (cizalle, Ellrod, vorticidad, engelamiento).
- `procesar.py`: descarga + mapas + corte FIR + aeródromos fusionados, por plazo (lo usa `correr_todo.sh`).
- `descargar.py`, `mapas.py`, `meteogramas.py`, `set_fir.py`, `corte_fir.py`, `reporte.py`, `correr_todo.sh`.
- `environment.yml` (conda) y `requirements.txt` (pip).
