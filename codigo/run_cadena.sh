#!/bin/bash
# Cadena de experimentos. Registra cada etapa en resultados/cadena.log
cd "$(dirname "$0")"
PY=../.venv/Scripts/python.exe
for step in "$@"; do
  echo "$(date +%H:%M:%S) inicio $step" >> resultados/cadena.log
  PYTHONIOENCODING=utf-8 $PY $step > resultados/${step%.py}.out 2>&1
  echo "$(date +%H:%M:%S) fin $step (codigo $?)" >> resultados/cadena.log
done
echo "$(date +%H:%M:%S) CADENA COMPLETA ($*)" >> resultados/cadena.log
