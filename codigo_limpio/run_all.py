"""Punto de entrada: ejecuta todo el pipeline en orden.
  python run_all.py            -> corrida completa (varias horas; el ajuste de hiperparametros usa 9 min por modelo)
  python run_all.py --rapido   -> verificacion de punta a punta con 1/8 de las vueltas y presupuestos de 20 s (decenas de minutos)
  python run_all.py --desde 08 -> reanuda desde el paso 08
Los resultados quedan en salidas/ (o salidas_rapido/)."""
import os, subprocess, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); PIPE = os.path.join(AQUI, "pipeline")
PASOS = [("01_eda_crudo", []), ("02_limpieza", []), ("03_integracion", []), ("04_construir_features", []), ("05_clustering", []), ("06_features_regimen", []), ("07_chequeos_antifuga", []),
         ("08_regresion_variables", []), ("09_regresion_objetivo", []), ("10_regresion_ajuste_y_final", []), ("11_clasificacion", []), ("12_ablacion_regimen", []),
         ("13_shap", ["reg"]), ("13_shap", ["clf"]), ("14_exportar_app", []), ("15_exportar_eda", [])]
def main():
    args = sys.argv[1:]; env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if "--rapido" in args: env["PUNTUALIDAD_RAPIDO"] = "1"
    desde = args[args.index("--desde") + 1] if "--desde" in args else "00"
    for nombre, extra in PASOS:
        if nombre[:2] < desde: continue
        t0 = time.time(); print(f"\n=== {nombre} {' '.join(extra)} ===", flush=True)
        r = subprocess.run([sys.executable, os.path.join(PIPE, nombre + ".py"), *extra], env=env, cwd=PIPE)
        print(f"--- {nombre}: {'OK' if r.returncode == 0 else 'ERROR'} ({time.time() - t0:.0f} s)", flush=True)
        if r.returncode != 0: sys.exit(r.returncode)
if __name__ == "__main__": main()
