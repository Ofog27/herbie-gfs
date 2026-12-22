#!/bin/zsh
# Baja la última corrida y genera mapas, meteogramas, Skew-T, CSV y el set FIR.
# Uso:  ./correr_todo.sh          GFS + IFS y set FIR comparado (recomendado)
#       ./correr_todo.sh gfs      solo GFS
#       ./correr_todo.sh ifs      solo IFS
set -e
cd "$(dirname "$0")"
MODO="${1:-ambos}"
if [[ "$MODO" == "ambos" ]]; then
  python procesar.py --modelo gfs         # descarga + mapas + corte FIR + aeródromos, por plazo
  python descargar.py --modelo ifs
  python set_fir.py --modelo gfs          # usa el IFS descargado para comparar
  python reporte.py --modelo gfs
else
  python procesar.py --modelo "$MODO"
  python set_fir.py --modelo "$MODO" --sin-ifs
  python reporte.py --modelo "$MODO"
fi
echo "Listo. Abre salida/<corrida>/reporte.html"
