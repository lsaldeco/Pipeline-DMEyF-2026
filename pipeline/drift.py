"""Drift contra los meses de entrenamiento: PSI de cada variable del mes contra los meses con que se entrenó el
modelo de la estrategia campeona para predecirlo.

La validación ya mide el PSI contra el mes anterior, que detecta roturas de un mes a otro. Este otro PSI detecta el
cambio lento, que mes a mes no salta pero se acumula, y dice cuánto se parece el mes a lo que vio el modelo.
Para cada variable, la referencia son los meses de la ventana en que no se anuló. Una variable anulada en el mes
queda sin PSI. El resultado va a la columna psi_entrenamiento de datos/calidad/<mes>.csv, que lee el dashboard.
No cambia ninguna decisión del pipeline.
Uso suelto, por ejemplo para meses ya procesados: python -m pipeline.drift 202001 202002 ...
"""
import sys

import duckdb
import numpy as np
import pandas as pd

from pipeline.entrenamiento import leer_config, ventana_de_entrenamiento
from pipeline.validacion_datos import CARPETA_CALIDAD, CARPETA_HISTORIA, PSI_QUE_AVISA, calcular_psi, guardar, leer_parquet


def leer_calidad(mes):
    return pd.read_csv(CARPETA_CALIDAD / f"{mes}.csv")


def psi_contra_meses(mes, meses_referencia):
    """La calidad del mes con la columna psi_entrenamiento: el PSI de cada variable contra los meses de referencia
    en que esa variable no se anuló."""
    calidad = leer_calidad(mes)
    anuladas = {m: set(c.loc[c["accion"] == "anular", "variable"])
                for m, c in ((m, leer_calidad(m)) for m in meses_referencia)}
    with duckdb.connect() as con:
        actual = leer_parquet(con, CARPETA_HISTORIA / f"{mes}.parquet")
        referencia = {m: leer_parquet(con, CARPETA_HISTORIA / f"{m}.parquet") for m in meses_referencia}
    psi = []
    for variable, accion in zip(calidad["variable"], calidad["accion"]):
        validos = [referencia[m][variable].to_numpy(np.float64) for m in meses_referencia
                   if variable not in anuladas[m] and variable in referencia[m]]
        if accion == "anular" or not validos:
            psi.append(np.nan)
            continue
        psi.append(calcular_psi(np.concatenate(validos), actual[variable].to_numpy(np.float64)))
    return calidad.assign(psi_entrenamiento=psi)


def medir_drift_contra_entrenamiento(mes, config=None):
    """Guarda el PSI contra la ventana del modelo campeón. Devuelve los meses de la ventana y cuántas variables
    superan el umbral de aviso de la validación."""
    config = config or leer_config()
    modelo = config["estrategias"][config["campeona"]]["modelo"]
    meses = ventana_de_entrenamiento(mes, modelo, config)
    calidad = psi_contra_meses(mes, meses)
    guardar(lambda ruta: calidad.to_csv(ruta, index=False), CARPETA_CALIDAD / f"{mes}.csv")
    return meses, int((calidad["psi_entrenamiento"] > PSI_QUE_AVISA).sum())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Uso: python -m pipeline.drift <yyyymm> [<yyyymm> ...]")
    for argumento in sys.argv[1:]:
        ventana, fuertes = medir_drift_contra_entrenamiento(int(argumento))
        print(f"{argumento}: contra {ventana}, {fuertes} variables con PSI mayor a {PSI_QUE_AVISA}", flush=True)
