"""Entrenamiento de modelos para predecir un mes.

Cuando llega el mes m, entrena con los meses m-5 a m-3 (configurable en config.yaml): m-3 es el más
reciente con BAJA+3 conocido. Usa todas las bajas y una muestra de los CONTINUA, con los hiperparámetros,
los pesos y la cantidad de árboles de la mejor prueba de la búsqueda (experimentos/optimizar.py).
Si el modelo tiene `excluir_meses_con_criticas_anuladas`, los meses en que la validación anuló alguna de las
`variables_criticas` de config.yaml no entran a la ventana, que se corre hacia atrás para seguir con 3 meses.
Entrena un modelo por semilla, cada uno con su propia muestra de CONTINUA, los guarda en modelos/<nombre>/<mes>/
y los anota en modelos/registro.csv.
correr_mes.py le pasa las features vacías del mes a puntuar para que entrene sin ellas; corrido solo
(python -m pipeline.entrenamiento) usa todas.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from pipeline.features import (COLUMNAS_COMPORTAMIENTO, DERIVADAS_DE_FECHAS, SUFIJO_MESES_DESDE_MAXIMO,
                               SUFIJOS_HISTORIA_CURADA, features_guardadas, periodo)
from pipeline.semillas import SEMILLAS
from pipeline.target import CLASES
from pipeline.validacion_datos import CARPETA_CALIDAD, ESQUEMA, guardar, leer_esquema

CONFIG = Path("config.yaml")
CARPETA_MODELOS = Path("modelos")
REGISTRO = CARPETA_MODELOS / "registro.csv"
CLAVE = ["numero_de_cliente", "foto_mes"]
# Cuántos meses más atrás se puede correr la ventana para reemplazar meses excluidos
MESES_DE_RESERVA = 6

class ErrorDeEntrenamiento(Exception):
    pass


def leer_config(ruta=CONFIG):
    return yaml.safe_load(ruta.read_text(encoding="utf-8"))


def mes_de_periodo(numero):
    """Inversa de periodo(): 24240 -> 201912."""
    anio, mes = divmod(numero - 1, 12)
    return anio * 100 + mes + 1


def leer_criticas(config):
    """variables_criticas de config.yaml. Frena si alguna no está en el esquema: con un nombre mal escrito,
    la regla no se cumpliría nunca y nadie se daría cuenta."""
    criticas = config.get("variables_criticas", [])
    desconocidas = sorted(set(criticas) - set(leer_esquema(ESQUEMA)))
    if desconocidas:
        raise ErrorDeEntrenamiento(f"variables_criticas que no están en el esquema: {desconocidas}")
    return criticas


def criticas_anuladas(mes, criticas, carpeta_calidad=CARPETA_CALIDAD):
    """Variables críticas que la validación anuló en `mes`, por venir enteras en cero o por faltar en el archivo."""
    ruta = carpeta_calidad / f"{mes}.csv"
    if not ruta.exists():
        raise ErrorDeEntrenamiento(f"No existe {ruta}: {mes} no pasó por la validación")
    calidad = pd.read_csv(ruta)
    anuladas = set(calidad.loc[calidad["accion"] == "anular", "variable"])
    return [v for v in criticas if v in anuladas]


def meses_de_entrenamiento(mes, desde, hasta, excluir=lambda m: False):
    """Meses de m - desde a m - hasta. Para 202001, con 5 y 3: 201908, 201909 y 201910.
    Si excluir(m) da verdadero para alguno, se toma uno anterior para seguir con la misma cantidad:
    para 202009, si se excluye 202006, quedan 202003, 202004 y 202005."""
    cantidad = desde - hasta + 1
    meses = []
    for atras in range(hasta, desde + 1 + MESES_DE_RESERVA):
        candidato = mes_de_periodo(periodo(mes) - atras)
        if not excluir(candidato):
            meses.insert(0, candidato)
        if len(meses) == cantidad:
            return meses
    raise ErrorDeEntrenamiento(f"No hay {cantidad} meses sin excluir para entrenar {mes}")


def leer_hiperparametros(ruta):
    """Parámetros de LightGBM, pesos por clase, árboles y número de prueba de la mejor prueba de la búsqueda."""
    mejor = json.loads(Path(ruta).read_text(encoding="utf-8"))
    buscados = dict(mejor["params"])
    # peso_baja1 -> BAJA+1: las clases que la búsqueda trató como positivas con un peso propio
    pesos = {"BAJA+" + k.removeprefix("peso_baja"): buscados.pop(k) for k in list(buscados) if k.startswith("peso_")}
    # Los fijos de la búsqueda (max_bin, bagging_freq...), salvo la métrica y la semilla
    fijos = {k: v for k, v in mejor["fijos"].items() if k not in ("metric", "seed")}
    return {**fijos, **buscados}, pesos, mejor["arboles"], mejor["prueba"]


def pesos_por_clase(clase, pesos):
    """BAJA+2 y CONTINUA pesan 1. Las demás clases pesan lo que eligió la búsqueda.
    Un modelo sin clases con peso (solo BAJA+2) pesa 1 en todas las filas."""
    if not pesos:
        return np.ones(len(clase))
    return np.select([clase == c for c in pesos], list(pesos.values()), 1.0)


def armar_datos(meses, columna_clase, **opciones):
    """Features y clase de todos los clientes de los meses pedidos. opciones: las de opciones_de_features."""
    features = features_guardadas(meses, **opciones)
    with duckdb.connect() as con:
        clases = con.execute(f"""
            SELECT numero_de_cliente, foto_mes, {columna_clase} AS clase
            FROM read_parquet('{CLASES.as_posix()}')
            WHERE foto_mes IN ({", ".join(str(m) for m in meses)})
        """).df()
    datos = features.merge(clases, on=CLAVE, how="left")

    faltan = sorted(set(meses) - set(datos["foto_mes"].unique()))
    if faltan:
        raise ErrorDeEntrenamiento(f"No hay datos de {faltan}")
    sin_clase = datos["clase"].isna()
    if sin_clase.any():
        raise ErrorDeEntrenamiento(
            f"{sin_clase.sum()} clientes sin clase en {sorted(datos.loc[sin_clase, 'foto_mes'].unique())}: "
            "faltan procesar los meses posteriores")
    return datos


def muestrear(datos, muestra_continua, semilla):
    """Todas las bajas y una muestra de los CONTINUA, sorteada con `semilla`."""
    sorteo = np.random.default_rng(semilla).random(len(datos))
    return datos[(datos["clase"] != "CONTINUA") | (sorteo < muestra_continua)]


def columnas_del_modelo(columnas, ajustes, sin_features=()):
    """Features que usa un modelo: todas menos las vacías del mes, la historia curada si el modelo no la usa y las
    derivadas de fechas si las saca. La búsqueda de hiperparámetros usa la misma regla que el entrenamiento."""
    columnas = [c for c in columnas if c not in CLAVE + ["clase"] and c not in sin_features]
    if not ajustes.get("historia_curada"):
        columnas = [c for c in columnas if not c.endswith(SUFIJOS_HISTORIA_CURADA)]
    if ajustes.get("sacar_derivadas_de_fechas"):
        columnas = [c for c in columnas if c not in DERIVADAS_DE_FECHAS]
    if not ajustes.get("comportamiento"):
        columnas = [c for c in columnas
                    if c not in COLUMNAS_COMPORTAMIENTO and not c.endswith(SUFIJO_MESES_DESDE_MAXIMO)]
    return columnas


def anotar_en_registro(fila):
    registro = pd.DataFrame([fila])
    if REGISTRO.exists() and REGISTRO.stat().st_size > 0:
        registro = pd.concat([pd.read_csv(REGISTRO), registro], ignore_index=True)
    guardar(lambda ruta: registro.to_csv(ruta, index=False), REGISTRO)


def cantidad_de_anuladas(mes, carpeta_calidad=CARPETA_CALIDAD):
    """Cuántas variables anuló la validación en `mes`."""
    ruta = carpeta_calidad / f"{mes}.csv"
    if not ruta.exists():
        raise ErrorDeEntrenamiento(f"No existe {ruta}: {mes} no pasó por la validación")
    return int((pd.read_csv(ruta)["accion"] == "anular").sum())


def ventana_de_entrenamiento(mes, nombre, config):
    """Meses con que el modelo `nombre` se entrena para predecir `mes`, con sus reglas de exclusión: alguna variable
    crítica anulada (excluir_meses_con_criticas_anuladas) o más de N variables anuladas (excluir_meses_con_mas_anuladas)."""
    ajustes = config["modelos"][nombre]
    criticas = leer_criticas(config) if ajustes.get("excluir_meses_con_criticas_anuladas") else []
    maximo_anuladas = ajustes.get("excluir_meses_con_mas_anuladas")

    def excluir(m):
        if criticas and criticas_anuladas(m, criticas):
            return True
        return maximo_anuladas is not None and cantidad_de_anuladas(m) > maximo_anuladas

    return meses_de_entrenamiento(mes, ajustes["meses_atras_desde"], ajustes["meses_atras_hasta"], excluir)


def pesos_por_mes(foto_mes, meses, peso_mas_viejo):
    """Peso de cada fila según su mes: sube en línea recta desde peso_mas_viejo (el mes más viejo de la ventana) hasta 1
    (el más reciente). Sin peso_mas_viejo, todas pesan 1."""
    if peso_mas_viejo is None or len(meses) < 2:
        return np.ones(len(foto_mes))
    escala = {m: peso_mas_viejo + (1 - peso_mas_viejo) * k / (len(meses) - 1) for k, m in enumerate(sorted(meses))}
    return pd.Series(foto_mes).map(escala).to_numpy()


def usa_historia_completa(ajustes):
    """historia_curada: todas pide la historia curada de todas las variables, no solo las de la lista."""
    return ajustes.get("historia_curada") == "todas"


def opciones_de_features(ajustes):
    """Qué features opcionales necesita un modelo, para calcular_features."""
    return {"historia_completa": usa_historia_completa(ajustes), "comportamiento": bool(ajustes.get("comportamiento"))}


def opciones_para_modelos(config, modelos):
    """Las opciones que necesita alguno de los modelos: con eso alcanza una sola llamada a calcular_features."""
    por_modelo = [opciones_de_features(config["modelos"][m]) for m in modelos]
    return {k: any(o[k] for o in por_modelo) for k in ("historia_completa", "comportamiento")}


def entrenar(mes, nombre, config=None, sin_features=()):
    """Entrena el modelo `nombre` de config.yaml para predecir `mes`. Devuelve las rutas de los modelos.
    sin_features: columnas que no se usan (las vacías del mes a puntuar, ver features.features_vacias)."""
    config = config or leer_config()
    ajustes = config["modelos"][nombre]
    meses = ventana_de_entrenamiento(mes, nombre, config)
    params, pesos, arboles, prueba = leer_hiperparametros(ajustes["hiperparametros"])
    if ajustes.get("hilos"):
        params["num_threads"] = ajustes["hilos"]
    # Cada árbol usa una fracción chica de los CONTINUA (los negativos) y las bajas como en la búsqueda. Ahorra
    # tiempo: el grupo sampling_2 usó el 2,5% de los CONTINUA por árbol sin perder ganancia ni AUC
    if ajustes.get("continua_por_arbol"):
        params["pos_bagging_fraction"] = params.get("bagging_fraction", 1.0)
        params["neg_bagging_fraction"] = ajustes["continua_por_arbol"]

    inicio = time.time()
    todos = armar_datos(meses, ajustes["clase"], **opciones_de_features(ajustes))
    # Clases que no entran al entrenamiento: ni como bajas ni como clientes que se quedan
    if ajustes.get("sacar_clases"):
        todos = todos[~todos["clase"].isin(ajustes["sacar_clases"])]
    columnas = columnas_del_modelo(todos.columns, ajustes, sin_features)

    carpeta = CARPETA_MODELOS / nombre / str(mes)
    # scoring promedia todos los semilla_*.txt de la carpeta: se borran los de una corrida anterior, que
    # pudo tener más semillas, para no promediar modelos viejos con los nuevos
    for viejo in carpeta.glob("semilla_*.txt"):
        viejo.unlink()
    archivos = []
    filas = []
    for semilla in SEMILLAS[:ajustes["semillas"]]:
        # Cada semilla sortea su propia muestra de CONTINUA: los modelos ven clientes distintos y el promedio
        # cubre más negativos. La primera semilla repite la muestra de la búsqueda
        datos = muestrear(todos, ajustes["muestra_continua"], semilla)
        clase = datos["clase"].to_numpy()
        dtrain = lgb.Dataset(datos[columnas], label=np.isin(clase, ["BAJA+2", *pesos]).astype(int),
                             weight=pesos_por_clase(clase, pesos)
                             * pesos_por_mes(datos["foto_mes"], meses, ajustes.get("peso_mes_mas_viejo")))
        modelo = lgb.train({**params, "seed": semilla}, dtrain, num_boost_round=arboles)
        archivo = carpeta / f"semilla_{semilla}.txt"
        guardar(lambda ruta: modelo.save_model(ruta), archivo)
        archivos.append(archivo)
        filas.append(len(datos))

    segundos = round(time.time() - inicio)
    anotar_en_registro({
        "fecha": datetime.now().isoformat(timespec="seconds"), "modelo": nombre, "mes_a_predecir": mes,
        "meses_entrena": " ".join(str(m) for m in meses), "filas": filas[0], "features": len(columnas),
        "features_sacadas": len(sin_features), "arboles": arboles, "semillas": len(archivos),
        "hiperparametros": ajustes["hiperparametros"], "prueba": prueba, "segundos": segundos,
        "carpeta": carpeta.as_posix()})
    print(f"{nombre} para {mes}: {len(archivos)} modelos con {meses}, {filas[0]} filas por modelo, "
          f"{len(sin_features)} features vacías sacadas, {segundos} s", flush=True)
    return archivos


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Uso: python -m pipeline.entrenamiento <yyyymm> <modelo>")
    entrenar(int(sys.argv[1]), sys.argv[2])
