"""Prueba descartada: ensamble del modelo principal y el competidor.

Promedia el puesto que le da cada modelo a cada cliente (como proporción de la cartera, de 0 a 1) y contacta al
2,5% con mayor promedio, igual que las estrategias del pipeline. No entrena nada: usa las predicciones que el
pipeline ya guardó en datos/predicciones/<modelo>/<mes>.parquet, así que se corre sobre una carpeta con meses ya
procesados y para meses cuya clase ya se conoce.

Historia:
- 201909 + 201910 (experimentos/diversidad.py, con los modelos de los backtests): 560,8 M, +4,4 M contra el
  principal (debajo del margen de 6 M) y +9,9 M contra el competidor. Por eso entró como estrategia en prueba.
- Ensayo limpio del 9-dic, 201911 a 202004 (resultados/ensamble_principal_y_competidor.csv): 1.279,7 M, -7,7 M
  contra el principal (ganó 1 de 6 meses) y +23,1 M contra el competidor (ganó los 6). El +4,4 M de 2019 era ruido.
Decisión (9-dic): no reemplaza al principal, ni al competidor, que no debe quedar hecho a medias con el principal.
Se sacó del pipeline; queda acá para mostrar qué se probó.
Uso: python -m experimentos.ensamble_principal_y_competidor --meses 202001 202002 202003 202004
"""
import argparse
from functools import reduce

import pandas as pd
from sklearn.metrics import roc_auc_score

from pipeline.decision import marcar_envios
from pipeline.desempeno import leer
from pipeline.ganancia import COSTO_ESTIMULO, GANANCIA_ACIERTO
from pipeline.scoring import CARPETA_PREDICCIONES, leer_clase

MODELOS = ["ponderado", "sin_baja3_reciente"]
ENSAMBLE = "ponderado_y_sin_baja3_reciente"
PROPORCION = 0.025


def ensamblar(tablas):
    """tablas: la del mes de cada modelo (numero_de_cliente, score). Devuelve la del ensamble: el promedio de los
    puestos como score."""
    renombradas = [t[["numero_de_cliente", "score"]].rename(columns={"score": f"score_{i}"})
                   for i, t in enumerate(tablas)]
    unidas = reduce(lambda a, b: a.merge(b, on="numero_de_cliente"), renombradas)
    if any(len(unidas) != len(t) for t in tablas):
        raise SystemExit("Los modelos no puntuaron a los mismos clientes")
    puestos = unidas[[f"score_{i}" for i in range(len(tablas))]].rank(pct=True)
    return pd.DataFrame({"numero_de_cliente": unidas["numero_de_cliente"], "score": puestos.mean(axis=1)})


def medir(tabla, baja2, nombre, mes):
    tabla = tabla.merge(baja2, on="numero_de_cliente", how="left").fillna({"baja2": False})
    envios = round(PROPORCION * len(tabla))
    enviados = tabla[marcar_envios(tabla, envios) == 1]
    aciertos = int(enviados["baja2"].sum())
    return {"mes": mes, "modelo": nombre, "envios": envios, "aciertos": aciertos,
            "ganancia": aciertos * GANANCIA_ACIERTO - (envios - aciertos) * COSTO_ESTIMULO,
            "auc": round(roc_auc_score(tabla["baja2"], tabla["score"]), 4)}


def medir_mes(mes):
    clase = leer_clase(mes)
    baja2 = clase.assign(baja2=clase["clase_ternaria"] == "BAJA+2")[["numero_de_cliente", "baja2"]]
    tablas = {m: leer(CARPETA_PREDICCIONES / m / f"{mes}.parquet") for m in MODELOS}
    tablas[ENSAMBLE] = ensamblar([tablas[m] for m in MODELOS])
    return [medir(t, baja2, nombre, mes) for nombre, t in tablas.items()]


def main():
    lector = argparse.ArgumentParser(description="Ensamble del principal y el competidor contra cada uno")
    lector.add_argument("--meses", nargs="+", type=int, required=True)
    meses = lector.parse_args().meses
    filas = pd.DataFrame([fila for mes in meses for fila in medir_mes(mes)])
    ganancia = filas.pivot(index="mes", columns="modelo", values="ganancia") / 1e6
    print("Ganancia con el 2,5% (millones):")
    print(ganancia.round(1).to_string())
    for modelo in MODELOS:
        diferencia = ganancia[ENSAMBLE] - ganancia[modelo]
        print(f"Ensamble menos {modelo}: {diferencia.sum():.1f} M; ganó {(diferencia > 0).sum()} de {len(diferencia)} meses")


if __name__ == "__main__":
    main()
