"""Prueba: la segunda etapa entrenada con todos los meses posibles, en lugar de m-3 y m-2.

No cambia el pipeline. Para cada estrategia reordenada de config.yaml y cada mes de prueba con clase conocida, compara
la ganancia de enviar al 2,5% de mayor score con:
- el modelo base, sin reordenar;
- la segunda etapa como en producción: entrenada con la franja de m-3 y m-2 (tiene que repetir la ganancia que muestra
  el dashboard para esa estrategia);
- la segunda etapa entrenada con todos los meses hasta m-2 que tengan score fuera de muestra guardado
  (datos/predicciones/ o, para los meses anteriores al pipeline, datos/scores_fuera_de_muestra/) y clase conocida.
  Se saltean los meses en que alguna variable de la lista de la estrategia viene vacía para todos: si entraran, esa
  variable se sacaría en todos los meses.
Usa la franja, la lista de variables y las semillas de cada estrategia en config.yaml. Solo lee datos y escribe
experimentos/resultados/segunda_etapa_mas_meses.csv.

Los meses de prueba son de 2020: sirve para mirar, no para decidir (las decisiones se toman con 2019).

Uso: python -m experimentos.segunda_etapa_mas_meses [--meses 202003 202004]
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from pipeline.entrenamiento import leer_config, mes_de_periodo
from pipeline.features import calcular_features, features_vacias, periodo
from pipeline.ganancia import COSTO_ESTIMULO, GANANCIA_ACIERTO
from pipeline.scoring import MESES_HASTA_CONOCIDO, ErrorDeScoring, leer_clase, score_guardado
from pipeline.segunda_etapa import entrenar, filas_para_entrenar, reordenar, sin_vacias
from pipeline.semillas import SEMILLAS

CARPETA_RESULTADOS = Path("experimentos/resultados")
PROPORCION = 0.025
PRIMER_MES = 201901


def ganancia(tabla):
    """Ganancia y aciertos de enviar al 2,5% de mayor score, con el mismo orden que decision.py."""
    envios = round(PROPORCION * len(tabla))
    elegidos = tabla.sort_values(["score", "numero_de_cliente"], ascending=[False, True]).head(envios)
    aciertos = int((elegidos["clase_ternaria"] == "BAJA+2").sum())
    return aciertos * GANANCIA_ACIERTO - (envios - aciertos) * COSTO_ESTIMULO, aciertos


def meses_anteriores(mes):
    """De PRIMER_MES a m-2, el último con BAJA+2 conocida al llegar m."""
    return [mes_de_periodo(p) for p in range(periodo(PRIMER_MES), periodo(mes) - MESES_HASTA_CONOCIDO + 1)]


def clase_o_nada(mes):
    try:
        return leer_clase(mes)
    except ErrorDeScoring:
        return None


def features_del_mes(mes, columnas):
    """Features de un mes, solo con las columnas que usan las listas (así no se llena la memoria)."""
    features = calcular_features([mes])
    return features[[c for c in features.columns if c in columnas]]


def probar(tablas, del_mes, entrena_con, ajustes):
    """Entrena la segunda etapa con la franja de `entrena_con`, reordena el mes y devuelve ganancia y tiempo."""
    inicio = time.time()
    franja = tuple(ajustes["franja"])
    usadas = [tablas[m] for m in entrena_con]
    variables = sin_vacias(ajustes["variables"], usadas + [del_mes])
    filas = filas_para_entrenar(usadas, franja)
    modelos, calibracion = entrenar(filas, variables, SEMILLAS[:ajustes["semillas"]])
    valor, aciertos = ganancia(reordenar(del_mes, modelos, calibracion, variables, franja))
    return {"entrena_con": " ".join(map(str, entrena_con)), "meses": len(entrena_con), "variables": len(variables),
            "filas_franja": len(filas), "baja2_franja": int((filas["clase_ternaria"] == "BAJA+2").sum()),
            "ganancia": valor, "aciertos": aciertos, "segundos": round(time.time() - inicio)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meses", type=int, nargs="+", default=[202003, 202004])
    meses_prueba = parser.parse_args().meses
    config = leer_config()
    reordenadas = {n: a for n, a in config["modelos"].items() if "segunda_etapa_de" in a}
    columnas = {"numero_de_cliente", "foto_mes"} | {v for a in reordenadas.values() for v in a["variables"]}

    # Scores guardados de cada modelo base y clases, para saber qué meses se pueden usar
    candidatos = sorted({m for mes in meses_prueba for m in meses_anteriores(mes)} | set(meses_prueba))
    clases = {m: c for m in candidatos if (c := clase_o_nada(m)) is not None}
    scores = {(base, m): s for base in {a["segunda_etapa_de"] for a in reordenadas.values()} for m in clases
              if (s := score_guardado(m, base)) is not None}
    meses_con_datos = sorted({m for _, m in scores})
    print(f"Meses con score guardado y clase: {meses_con_datos}", flush=True)
    features = {}
    for m in meses_con_datos:
        inicio = time.time()
        features[m] = features_del_mes(m, columnas)
        print(f"  features de {m}: {round(time.time() - inicio)} s", flush=True)

    resultados = []
    for nombre, ajustes in reordenadas.items():
        base = ajustes["segunda_etapa_de"]
        tablas = {m: scores[(base, m)].merge(clases[m], on="numero_de_cliente").merge(features[m], on="numero_de_cliente")
                  for m in meses_con_datos if (base, m) in scores}
        for mes in meses_prueba:
            if mes not in tablas:
                print(f"{nombre} {mes}: falta el score guardado o la clase del mes, se saltea", flush=True)
                continue
            del_mes = tablas[mes]
            valor_base, aciertos_base = ganancia(del_mes)
            disponibles = [m for m in meses_anteriores(mes) if m in tablas]
            rotos = [m for m in disponibles if set(ajustes["variables"]) & set(features_vacias(features[m], m))]
            variantes = {"produccion": [m for m in meses_anteriores(mes)[-2:] if m in tablas],
                         "todos": [m for m in disponibles if m not in rotos]}
            fila = {"estrategia": nombre, "mes": mes, "ganancia_base": valor_base, "aciertos_base": aciertos_base,
                    "meses_salteados": " ".join(map(str, rotos))}
            for variante, entrena_con in variantes.items():
                if len(entrena_con) < 2:
                    print(f"{nombre} {mes} {variante}: menos de 2 meses con score, se saltea", flush=True)
                    continue
                resultado = probar(tablas, del_mes, entrena_con, ajustes)
                resultados.append({**fila, "variante": variante, **resultado})
                print(f"{nombre} {mes} {variante}: {resultado['meses']} meses ({resultado['entrena_con']}), "
                      f"{resultado['variables']} variables, {resultado['baja2_franja']} BAJA+2 en la franja, "
                      f"ganancia {resultado['ganancia'] / 1e6:.1f} M contra {valor_base / 1e6:.1f} M del base, "
                      f"{resultado['segundos']} s", flush=True)
            if rotos:
                print(f"{nombre} {mes}: meses salteados por variables de la lista vacías: {rotos}", flush=True)

    tabla = pd.DataFrame(resultados)
    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(CARPETA_RESULTADOS / "segunda_etapa_mas_meses.csv", index=False)
    if tabla.empty:
        print("Sin resultados")
        return
    tabla["contra_base_M"] = (tabla["ganancia"] - tabla["ganancia_base"]) / 1e6
    resumen = tabla.pivot_table(index=["estrategia", "variante"], columns="mes", values="contra_base_M")
    print("\nGanancia contra el modelo base, en millones (2,5% de mayor score)")
    print(resumen.assign(suma=resumen.sum(axis=1)).round(1).to_string())
    print("\nLa variante 'produccion' tiene que repetir la ganancia de la estrategia reordenada del dashboard.")


if __name__ == "__main__":
    main()
