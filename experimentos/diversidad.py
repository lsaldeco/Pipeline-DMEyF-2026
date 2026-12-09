"""¿Cuánto difieren los modelos que ya probamos? ¿Ensamblarlos suma?

Para 201909 y 201910 usa los modelos que ya dejaron los backtests en modelos/<modelo>/<mes>/ (no entrena nada) y
puntúa el mes con cada uno. Para cada par de modelos mide:
- correlación de Spearman entre sus scores;
- coincidencia de envíos: de los clientes que contacta uno con el corte del 2,5%, qué parte contacta también el otro;
- ganancia con el 2,5% del ensamble de los dos (promedio de la posición de cada cliente en cada modelo) contra la
  del modelo principal.
Un par que coincide en el 99% de los envíos no puede sumar nada: es casi el mismo modelo. Con muchos pares, alguno va a
ganar por azar: un ensamble se adopta solo con el criterio de siempre (más de 6 M en 201909 + 201910 sobre el
principal) y si sus integrantes entran juntos en el tiempo del mes.
Uso: python -m experimentos.diversidad [--modelos a b c]
"""
import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd

from pipeline.entrenamiento import CARPETA_MODELOS, leer_config, opciones_para_modelos
from pipeline.features import calcular_features
from pipeline.ganancia import COSTO_ESTIMULO, GANANCIA_ACIERTO
from pipeline.scoring import aplicar, cargar_modelos, leer_clase

MESES = [201909, 201910]
PROPORCION = 0.025
PRINCIPAL = "ponderado"
SALIDA = Path("experimentos/resultados/diversidad_201909_201910.csv")


def con_modelos_guardados(config):
    """Modelos de config.yaml (sin las segundas etapas) que tienen modelos guardados para todos los MESES."""
    return [m for m, ajustes in config["modelos"].items() if "segunda_etapa_de" not in ajustes
            and all(any((CARPETA_MODELOS / m / str(mes)).glob("semilla_*.txt")) for mes in MESES)]


def ganancia(baja2_ordenadas, envios):
    aciertos = int(baja2_ordenadas[:envios].sum())
    return aciertos * GANANCIA_ACIERTO - (envios - aciertos) * COSTO_ESTIMULO


def elegidos(scores, envios):
    return set(scores.sort_values(ascending=False).index[:envios])


def medir_mes(mes, modelos, config):
    features = calcular_features([mes], **opciones_para_modelos(config, modelos))
    clase = leer_clase(mes).set_index("numero_de_cliente")["clase_ternaria"].eq("BAJA+2")
    scores = pd.DataFrame({m: aplicar(cargar_modelos(mes, m), features).set_index("numero_de_cliente")["score"]
                           for m in modelos})
    baja2 = clase.reindex(scores.index).fillna(False)
    envios = round(PROPORCION * len(scores))
    posiciones = scores.rank(pct=True)
    solos = {m: ganancia(baja2[scores[m].sort_values(ascending=False).index].to_numpy(), envios) for m in modelos}
    filas = []
    for a, b in combinations(modelos, 2):
        ensamble = (posiciones[a] + posiciones[b]) / 2
        filas.append({
            "mes": mes, "modelo_a": a, "modelo_b": b,
            "spearman": round(scores[a].corr(scores[b], method="spearman"), 4),
            "coincidencia_envios": round(len(elegidos(scores[a], envios) & elegidos(scores[b], envios)) / envios, 3),
            "ganancia_a": solos[a], "ganancia_b": solos[b],
            "ganancia_ensamble": ganancia(baja2[ensamble.sort_values(ascending=False).index].to_numpy(), envios),
            "ganancia_principal": solos.get(PRINCIPAL)})
    return filas


def main():
    config = leer_config()
    lector = argparse.ArgumentParser()
    lector.add_argument("--modelos", nargs="+", default=None)
    disponibles = con_modelos_guardados(config)
    modelos = lector.parse_args().modelos or disponibles
    faltan = sorted(set(modelos) - set(disponibles))
    if faltan:
        raise SystemExit(f"Sin modelos guardados para {MESES}: {faltan}")
    print(f"Modelos: {modelos}", flush=True)
    tabla = pd.DataFrame([fila for mes in MESES for fila in medir_mes(mes, modelos, config)])
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(SALIDA, index=False)
    resumen = tabla.groupby(["modelo_a", "modelo_b"]).agg(
        spearman=("spearman", "mean"), coincidencia_envios=("coincidencia_envios", "mean"),
        ganancia_a=("ganancia_a", "sum"), ganancia_b=("ganancia_b", "sum"),
        ganancia_ensamble=("ganancia_ensamble", "sum"), ganancia_principal=("ganancia_principal", "sum"))
    for c in ["ganancia_a", "ganancia_b", "ganancia_ensamble", "ganancia_principal"]:
        resumen[c] = (resumen[c] / 1e6).round(1)
    resumen["ensamble_menos_principal"] = (resumen["ganancia_ensamble"] - resumen["ganancia_principal"]).round(1)
    print("\nPromedio de 201909 y 201910 (correlación y coincidencia) y suma de los dos meses (ganancias, millones):")
    print(resumen.sort_values("coincidencia_envios").to_string())


if __name__ == "__main__":
    main()
