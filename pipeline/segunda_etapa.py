"""Segunda etapa: reordena la franja dudosa del ranking del campeón.

La franja son los clientes que el campeón deja entre el 1,5% y el 5% de la cartera (config.yaml), donde la tasa de
BAJA+2 anda cerca del 2,5% a partir del cual contactar deja de convenir: ahí el orden decide si el contacto gana o pierde.
Un modelo chico se entrena con la franja de meses con clase conocida, partiendo del score fuera de muestra del campeón
(el que les dio un modelo que no vio su clase), y aprende a corregir ese orden. En el mes a puntuar reordena la franja:
no cambia los valores del score, cambia a quién le toca cada uno. Los clientes de fuera de la franja no se mueven.
En producción es un modelo más de config.yaml (segunda_etapa_de: el modelo base): correr_mes.py la aplica después de
puntuar el modelo base, con los scores guardados de m-3 y m-2.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from pipeline.entrenamiento import mes_de_periodo
from pipeline.features import features_guardadas, features_vacias, periodo
from pipeline.scoring import CARPETA_PREDICCIONES, MESES_HASTA_CONOCIDO, guardar_tabla, leer_clase, score_guardado
from pipeline.semillas import SEMILLAS

# Modelo chico y muy regularizado: la franja de dos meses son unas 9.000 filas con unas 250 BAJA+2
PARAMETROS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 4, "min_data_in_leaf": 200,
              "feature_fraction": 0.3, "lambda_l2": 20.0, "max_bin": 63, "verbosity": -1}
RONDAS = 100
NO_SON_VARIABLES = ["numero_de_cliente", "foto_mes", "score", "clase_ternaria"]


def logit(probabilidad):
    p = np.clip(probabilidad, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def puestos(tabla):
    """Puesto de cada cliente como proporción de la cartera (0 a 1), con el mismo orden que decision.py:
    mayor score primero y, a igual score, menor número de cliente."""
    orden = np.lexsort((tabla["numero_de_cliente"].to_numpy(), -tabla["score"].to_numpy()))
    puesto = np.empty(len(tabla))
    puesto[orden] = np.arange(1, len(tabla) + 1) / len(tabla)
    return puesto


def en_franja(tabla, franja):
    puesto = puestos(tabla)
    return (puesto > franja[0]) & (puesto <= franja[1])


def sin_vacias(variables, tablas):
    """Saca las variables que vienen en NULL para todos los clientes de alguno de los meses (por ejemplo, el lag de
    una variable anulada). Dentro de la franja, una feature así distingue un mes de otro, no a un cliente de otro, y
    el modelo aprendería la diferencia de tasa entre meses."""
    vacias = set()
    for tabla in tablas:
        vacias.update(features_vacias(tabla, int(tabla["foto_mes"].iloc[0])))
    return [v for v in variables if v not in vacias]


def filas_para_entrenar(tablas, franja):
    """Clientes de la franja de cada mes con clase, sin las BAJA+1: se aprende BAJA+2 contra CONTINUA.
    Cada tabla es un mes: numero_de_cliente, score fuera de muestra, clase_ternaria y las features."""
    partes = []
    for tabla in tablas:
        franja_del_mes = tabla[en_franja(tabla, franja)]
        partes.append(franja_del_mes[franja_del_mes["clase_ternaria"] != "BAJA+1"])
    return pd.concat(partes, ignore_index=True)


def entrenar(filas, variables, semillas):
    """Un modelo por semilla. Todos parten del logit del score calibrado en la franja (regresión logística), así
    aprenden solo la corrección y no el nivel. Devuelve los modelos y la calibración."""
    es_baja2 = (filas["clase_ternaria"] == "BAJA+2").to_numpy().astype(int)
    punto_de_partida = logit(filas["score"].to_numpy()).reshape(-1, 1)
    calibracion = LogisticRegression(C=np.inf).fit(punto_de_partida, es_baja2)
    inicio = calibracion.decision_function(punto_de_partida)
    modelos = [lgb.train({**PARAMETROS, "seed": semilla},
                         lgb.Dataset(filas[variables], label=es_baja2, init_score=inicio), num_boost_round=RONDAS)
               for semilla in semillas]
    return modelos, calibracion


def importancia(modelos):
    """Ganancia en los cortes de cada variable, sumada entre los modelos, de mayor a menor."""
    total = sum(pd.Series(m.feature_importance("gain"), index=m.feature_name()) for m in modelos)
    return total.sort_values(ascending=False)


def reordenar(tabla, modelos, calibracion, variables, franja):
    """Copia de la tabla del mes con el score reordenado dentro de la franja.

    Cada cliente de la franja recibe un puesto por el score corregido (punto de partida más la corrección de los
    modelos) y otro por el score del campeón; se ordenan por la suma de los dos, así la corrección pesa lo mismo que el
    campeón y no lo reemplaza. Los valores de score de la franja se reparten en ese orden nuevo."""
    tabla = tabla.reset_index(drop=True)
    indices = np.flatnonzero(en_franja(tabla, franja))
    base = tabla["score"].to_numpy()[indices]
    inicio = calibracion.decision_function(logit(base).reshape(-1, 1))
    correccion = np.mean([m.predict(tabla.loc[indices, variables], raw_score=True) for m in modelos], axis=0)
    suma_de_puestos = pd.Series(inicio + correccion).rank().to_numpy() + pd.Series(base).rank().to_numpy()
    reordenado = np.empty(len(indices))
    reordenado[np.argsort(-suma_de_puestos, kind="stable")] = np.sort(base)[::-1]
    score = tabla["score"].to_numpy().copy()
    score[indices] = reordenado
    return tabla.assign(score=score)


def aplicar_segunda_etapa(mes, nombre, predicciones, features, config):
    """Reordena la franja del modelo base para `mes` y guarda el resultado como predicciones del modelo `nombre`.

    predicciones: {modelo: tabla del mes} de correr_mes.py; features: las de calcular_features del mes.
    Entrena con la franja de m-3 y m-2, cuya BAJA+2 ya se conoce. Si falta el score guardado de alguno de esos
    meses, devuelve el orden del modelo base sin tocar y lo avisa."""
    ajustes = config["modelos"][nombre]
    base = predicciones[ajustes["segunda_etapa_de"]]
    franja = tuple(ajustes["franja"])
    meses = [mes_de_periodo(periodo(mes) - atras) for atras in (MESES_HASTA_CONOCIDO + 1, MESES_HASTA_CONOCIDO)]
    guardados = {m: score_guardado(m, ajustes["segunda_etapa_de"]) for m in meses}

    if any(g is None for g in guardados.values()):
        faltan = [m for m, g in guardados.items() if g is None]
        print(f"ATENCIÓN: {nombre} sin scores guardados de {faltan}: queda igual que {ajustes['segunda_etapa_de']}",
              flush=True)
        resultado = base[["numero_de_cliente", "score", "probabilidad"]].copy()
    else:
        de_antes = features_guardadas(meses)
        tablas = [guardados[m].merge(leer_clase(m), on="numero_de_cliente")
                  .merge(de_antes[de_antes["foto_mes"] == m], on="numero_de_cliente") for m in meses]
        del_mes = base[["numero_de_cliente", "score"]].merge(features[features["foto_mes"] == mes],
                                                              on="numero_de_cliente")
        variables = sin_vacias(ajustes["variables"], tablas + [del_mes])
        modelos, calibracion = entrenar(filas_para_entrenar(tablas, franja), variables,
                                        SEMILLAS[:ajustes["semillas"]])
        reordenada = reordenar(del_mes, modelos, calibracion, variables, franja)
        resultado = base[["numero_de_cliente"]].merge(reordenada[["numero_de_cliente", "score"]],
                                                      on="numero_de_cliente", how="left")
        # La probabilidad sigue al score: el valor de score que recibe un cliente trae la probabilidad de ese valor
        orden = np.argsort(base["score"].to_numpy(), kind="stable")
        resultado["probabilidad"] = np.interp(resultado["score"].to_numpy(), base["score"].to_numpy()[orden],
                                              base["probabilidad"].to_numpy()[orden])
        print(f"{nombre} para {mes}: franja {franja[0]:.1%}–{franja[1]:.1%}, entrenada con {meses}, "
              f"{len(variables)} variables", flush=True)
    guardar_tabla(resultado, CARPETA_PREDICCIONES / nombre / f"{mes}.parquet")
    return resultado
