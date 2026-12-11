"""Dashboard de seguimiento: reportes/dashboard.html.

Se arma de cero en cada corrida con todo lo que se guardó de los meses procesados:
- reportes/metricas.csv: envíos, ganancia, AUC, calibración, tiempos, PSI del score, permanencia;
- reportes/curvas_ganancia.csv: la curva de ganancia de cada modelo en cada mes medido;
- datos/calidad/<mes>.csv: qué variables se anularon y cuánto cambió cada una (PSI);
- modelos/<modelo>/<mes>/: la importancia de variables del modelo de la campeona;
- datos/historia/<mes>.parquet: la distribución de las variables del mapa de drift, mes por mes, y las variables de
  los perfiles y la rentabilidad anual de los contactados;
- datos/decisiones/<mes>.parquet: a quiénes contacta la estrategia campeona.
Además escribe reportes/resumen_<mes>.txt con el resumen de 3 frases del último mes (recomendación, desempeño y
avisos), para pegar en un mail.
Este módulo junta esos datos en un único bloque, calcula el diagnóstico de cada mes y los inserta en la
plantilla pipeline/plantilla_dashboard.html, junto con plotly.js y las fuentes de pipeline/fuentes/, para que el
archivo abra sin conexión. Los gráficos y los textos de cada vista los arma la plantilla.
Uso suelto: python -m pipeline.dashboard
"""
import base64
import csv
import json
import re
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from pipeline.decision import CARPETA_DECISIONES
from pipeline.desempeno import corrida_que_lo_mide
from pipeline.entrenamiento import CARPETA_MODELOS, REGISTRO, leer_config, leer_hiperparametros, mes_de_periodo
from pipeline.features import SUFIJOS_HISTORIA_CURADA, periodo
from pipeline.ganancia import COSTO_ESTIMULO, GANANCIA_ACIERTO
from pipeline.ingesta import mes_anterior
from pipeline.reporte import CURVAS, METRICAS
from pipeline.scoring import MESES_HASTA_CONOCIDO, leer_clase
from pipeline.validacion_datos import CARPETA_CALIDAD, CARPETA_HISTORIA, guardar, leer_forzados

DASHBOARD = Path("reportes/dashboard.html")
CARPETA_REPORTES = Path("reportes")
NOMBRES_VARIABLES = Path("pipeline/nombres_variables.csv")
NOMBRES_DE_MES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
                  "noviembre", "diciembre"]
# Variables con que se asigna el perfil de cada cliente (config.yaml, perfiles)
VARIABLES_DE_PERFIL = ["cpayroll_trx", "mcuentas_saldo", "ctrx_quarter", "mtarjeta_visa_consumo"]
# Si el mes trae la rentabilidad anual anulada, se busca la del último mes que llegó bien, hasta esta cantidad de meses
MESES_ATRAS_RENTABILIDAD = 12
PLANTILLA = Path("pipeline/plantilla_dashboard.html")
FUENTES = Path("pipeline/fuentes")
# (familia, archivo, pesos) de cada fuente; las variables cubren un rango de pesos con un solo archivo
ARCHIVOS_DE_FUENTES = [("DM Sans", "DMSans.woff2", "400 700"), ("DM Mono", "DMMono-400.woff2", "400"),
                       ("DM Mono", "DMMono-500.woff2", "500"), ("Newsreader", "Newsreader.woff2", "400 500")]
LIMITE_SEGUNDOS = 15 * 60
# Diferencia mensual de ganancia entre dos modelos equivalentes. Es un orden de magnitud estimado con 2019: en la
# búsqueda de 201908, la ganancia de pruebas casi iguales varía con un desvío de 2 a 4 M, así que la diferencia
# entre dos corridas parecidas ronda los 3 a 6 M por mes (auditoría del 3-dic). No usa meses de 2020
RUIDO_MENSUAL = 6_000_000
# Por debajo de esta proporción de clientes que siguen, el mes se revisa (umbral de aviso de la validación)
PERMANENCIA_QUE_AVISA = 0.99
PSI_SCORE_QUE_AVISA = 0.25
# Cuántas variables muestra el mapa de drift, además de las críticas
VARIABLES_DE_DRIFT = 8
# Sufijos de las features derivadas de una variable: la importancia se suma sobre la variable original
SUFIJOS = re.compile("(" + "|".join(["_lag1", "_lag2", "_delta1", "_delta2", "_relativo1", "_relativo2", "_tendencia4",
                                     *SUFIJOS_HISTORIA_CURADA]) + ")$")
# Percentiles de la distribución que muestra la vista Avisos: los bigotes, la caja y la mediana
PERCENTILES = [0.05, 0.25, 0.5, 0.75, 0.95]


# ---------- Lectura ----------

def leer_metricas():
    """Última medición de cada mes, modelo o estrategia y métrica."""
    tabla = pd.read_csv(METRICAS)
    tabla["modelo"] = tabla["modelo"].fillna("")
    return tabla.sort_values("mes_corrida").drop_duplicates(["mes", "modelo", "metrica"], keep="last")


def valor(tabla, mes, metrica, modelo=""):
    """Valor de una métrica, o None si no está."""
    fila = tabla[(tabla["mes"] == mes) & (tabla["metrica"] == metrica) & (tabla["modelo"] == modelo)]
    return None if fila.empty or pd.isna(fila["valor"].iloc[0]) else float(fila["valor"].iloc[0])


def leer_calidad(mes):
    ruta = CARPETA_CALIDAD / f"{mes}.csv"
    return pd.read_csv(ruta) if ruta.exists() else None


def leer_curvas():
    return pd.read_csv(CURVAS) if CURVAS.exists() else pd.DataFrame(columns=["mes", "modelo", "envios", "ganancia"])


# ---------- Cálculos por mes ----------

def anuladas_del_mes(calidad, criticas):
    """[variable, PSI, es crítica] de las variables anuladas (en cero o faltantes), las críticas primero."""
    if calidad is None:
        return []
    anuladas = calidad[calidad["accion"] == "anular"]
    filas = [[v, None if pd.isna(p) else round(float(p), 2), v in criticas]
             for v, p in zip(anuladas["variable"], anuladas["psi"])]
    return sorted(filas, key=lambda f: (not f[2], -(f[1] or -1)))


def tardo_demasiado(segundos):
    return segundos is not None and segundos > LIMITE_SEGUNDOS


def motivo_de_tiempo(segundos):
    return (f"el mes tardó más de {LIMITE_SEGUNDOS // 60} minutos en procesarse "
            f"({int(segundos // 60)} min {int(round(segundos % 60))} s)")


def motivo_forzado(forzado):
    return f"se procesó forzado ({forzado[0]}; motivo: {forzado[1]})"


def motivos_del_score(permanencia, psi_score):
    """Avisos por los clientes que siguen y por el cambio del score, comunes al diagnóstico y al resumen."""
    motivos = []
    if permanencia is not None and permanencia < PERMANENCIA_QUE_AVISA:
        motivos.append(f"siguen solo el {100 * permanencia:.1f}% de los clientes".replace(".", ","))
    if psi_score is not None and psi_score > PSI_SCORE_QUE_AVISA:
        motivos.append("la distribución del score cambió más de lo habitual")
    return motivos


def enumerar(partes):
    return partes[0] if len(partes) == 1 else ", ".join(partes[:-1]) + " y " + partes[-1]


def con_mayuscula(texto):
    return texto[0].upper() + texto[1:]


def diagnostico(segundos, criticas_anuladas, permanencia, psi_score, forzado=None):
    """Clase y texto del diagnóstico del mes. forzado: (control, motivo) si se procesó con --forzar."""
    if tardo_demasiado(segundos):
        return "intervenir", con_mayuscula(motivo_de_tiempo(segundos)) + "."
    motivos = [motivo_forzado(forzado)] if forzado else []
    if criticas_anuladas:
        motivos.append(f"{len(criticas_anuladas)} variables críticas llegaron en cero o faltaron")
    motivos += motivos_del_score(permanencia, psi_score)
    if motivos:
        return "revisar", con_mayuscula(" y ".join(motivos)) + ". Controlar la ganancia del mes cuando se mida."
    return "normal", "Los datos llegaron completos y el score se mantuvo estable."


def avisos(segundos, anuladas, permanencia, psi_score, forzado=None):
    """Frase de avisos del resumen: todas las variables en cero o faltantes, no solo las críticas."""
    motivos = [motivo_de_tiempo(segundos)] if tardo_demasiado(segundos) else []
    if forzado:
        motivos.append(motivo_forzado(forzado))
    if anuladas:
        motivos.append("1 variable llegó en cero o faltó" if len(anuladas) == 1
                       else f"{len(anuladas)} variables llegaron en cero o faltaron")
    motivos += motivos_del_score(permanencia, psi_score)
    return "Avisos: " + (con_mayuscula(enumerar(motivos)) + "." if motivos else "ninguno.")


def importancia(modelo, mes):
    """Todas las variables del modelo de `mes`, de la más importante a la menos (ganancia en los cortes, en % del
    total, sumando cada variable con sus lags, deltas, relativos, tendencia e historia curada). Lista vacía si el
    modelo no tiene archivos guardados. La plantilla muestra de a 10 y permite buscar y filtrar."""
    archivos = sorted((CARPETA_MODELOS / modelo / str(mes)).glob("semilla_*.txt"))
    if not archivos:
        return []
    totales = None
    for archivo in archivos:
        booster = lgb.Booster(model_file=str(archivo))
        serie = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
        totales = serie if totales is None else totales.add(serie, fill_value=0)
    por_variable = totales.groupby(totales.index.str.replace(SUFIJOS, "", regex=True)).sum()
    por_variable = 100 * por_variable / por_variable.sum()
    return [[v, round(float(p), 2)] for v, p in por_variable.sort_values(ascending=False).items()]


def matriz_de_drift(procesados, criticas, columna="psi"):
    """PSI de las variables críticas y de las que más cambiaron, en los meses procesados. columna: psi (contra el mes
    anterior) o psi_entrenamiento (contra los meses de entrenamiento del campeón; vacío en los meses procesados antes
    de que existiera)."""
    columnas = {}
    for mes in procesados:
        calidad = leer_calidad(mes)
        if calidad is not None:
            psi = calidad[columna] if columna in calidad else pd.Series(np.nan, index=calidad.index)
            columnas[mes] = pd.Series(psi.to_numpy(), index=calidad["variable"]).where(calidad["accion"].to_numpy() != "anular", -1)
    if not columnas:
        return {"variables": [], "valores": []}
    tabla = pd.DataFrame(columnas)
    otras = tabla.drop(index=[v for v in criticas if v in tabla.index]).max(axis=1).dropna().sort_values(ascending=False)
    variables = [v for v in criticas if v in tabla.index] + list(otras.head(VARIABLES_DE_DRIFT).index)
    valores = tabla.reindex(variables).reindex(columns=procesados)
    # -1 marca una variable anulada ese mes; NaN, un mes sin dato
    return {"variables": variables,
            "valores": [[None if pd.isna(x) else round(float(x), 2) for x in fila] for fila in valores.to_numpy()]}


def distribucion_del_mes(con, mes, variables):
    """{variable: (percentiles de los valores distintos de cero, % en cero, % sin dato)} de `mes`, leído de
    datos/historia (donde las variables anuladas ya están en NULL). None si el mes no está guardado."""
    ruta = CARPETA_HISTORIA / f"{mes}.parquet"
    if not ruta.exists():
        return None
    columnas = set(con.execute(f"SELECT * FROM read_parquet('{ruta.as_posix()}') LIMIT 0").df().columns)
    presentes = [v for v in variables if v in columnas]
    resultado = {v: (None, 0.0, 1.0) for v in variables if v not in columnas}
    if not presentes:
        return resultado
    lista = ", ".join(str(p) for p in PERCENTILES)
    calculos = []
    for v in presentes:
        calculos += [f'quantile_cont("{v}", [{lista}]) FILTER (WHERE "{v}" <> 0)',
                     f'avg(CASE WHEN "{v}" = 0 THEN 1.0 ELSE 0.0 END)',
                     f'avg(CASE WHEN "{v}" IS NULL THEN 1.0 ELSE 0.0 END)']
    fila = con.execute(f"SELECT {', '.join(calculos)} FROM read_parquet('{ruta.as_posix()}')").fetchone()
    for k, v in enumerate(presentes):
        percentiles, ceros, nulos = fila[3 * k: 3 * k + 3]
        resultado[v] = (None if percentiles is None else [round(float(x), 2) for x in percentiles],
                        round(float(ceros), 4), round(float(nulos), 4))
    return resultado


def distribuciones(procesados, variables):
    """Distribución de las variables del mapa de drift en los meses procesados y en el anterior al primero, para
    que el primer mes también tenga con qué compararse. Los meses sin datos guardados quedan afuera."""
    meses, por_variable = [], {v: {"percentiles": [], "ceros": [], "nulos": []} for v in variables}
    with duckdb.connect() as con:
        for mes in [mes_anterior(procesados[0])] + list(procesados) if procesados else []:
            del_mes = distribucion_del_mes(con, mes, variables)
            if del_mes is None:
                continue
            meses.append(mes)
            for v in variables:
                percentiles, ceros, nulos = del_mes[v]
                por_variable[v]["percentiles"].append(percentiles)
                por_variable[v]["ceros"].append(ceros)
                por_variable[v]["nulos"].append(nulos)
    return {"meses": meses, "variables": por_variable}


# ---------- Quiénes son los contactados ----------

def leer_historia(mes, columnas):
    """numero_de_cliente y las columnas pedidas de datos/historia/<mes>.parquet; las que faltan, en NULL.
    None si el mes no está guardado."""
    ruta = (CARPETA_HISTORIA / f"{mes}.parquet").as_posix()
    if not (CARPETA_HISTORIA / f"{mes}.parquet").exists():
        return None
    with duckdb.connect() as con:
        existentes = set(con.execute(f"SELECT * FROM read_parquet('{ruta}') LIMIT 0").df().columns)
        lista = ", ".join(f'"{c}"' if c in existentes else f'NULL AS "{c}"' for c in columnas)
        return con.execute(f"SELECT numero_de_cliente, {lista} FROM read_parquet('{ruta}')").df()


def asignar_perfiles(datos, ajustes):
    """Perfil de cada cliente según las reglas de config.yaml (perfiles), en orden."""
    sueldo = datos["cpayroll_trx"].fillna(0) > 0
    rojo = datos["mcuentas_saldo"] < 0
    sin_visa = datos["mtarjeta_visa_consumo"].fillna(0) <= 0
    movimientos = datos["ctrx_quarter"]
    return pd.Series(np.select(
        [sueldo, ~sueldo & rojo & (movimientos <= ajustes["movimientos_endeudados"]) & sin_visa,
         ~sueldo & (movimientos >= ajustes["movimientos_activos"])],
        ["sueldo", "endeudados", "activos"], "casi_no_usan"), index=datos.index)


def describir_perfiles(ajustes):
    """Cómo se arma cada grupo, en palabras, con los cortes de config.yaml (perfiles)."""
    activos, endeudados = ajustes["movimientos_activos"], ajustes["movimientos_endeudados"]
    return {
        "sueldo": "Tienen el sueldo acreditado en el banco.",
        "activos": f"No cobran el sueldo acá y hicieron {activos} movimientos o más en tres meses.",
        "endeudados": (f"No cobran el sueldo acá, tienen la cuenta en rojo, hicieron {endeudados} movimientos o menos "
                       "en tres meses y no consumen con la Visa."),
        "casi_no_usan": f"Los demás: sin sueldo acá y con menos de {activos} movimientos en tres meses.",
    }


def con_variables_de_perfil(datos):
    """Falso si el mes trae anulada alguna variable de las reglas: ese mes no se asignan perfiles."""
    return datos is not None and not any(datos[v].isna().all() for v in VARIABLES_DE_PERFIL)


def rentabilidad_disponible(mes):
    """Rentabilidad anual de cada cliente y el mes de donde sale: la del mes o, si la validación la anuló, la del
    último mes anterior que llegó bien. (None, None) si no hay ninguna."""
    consultado = mes
    for _ in range(MESES_ATRAS_RENTABILIDAD + 1):
        datos = leer_historia(consultado, ["mrentabilidad_annual"])
        if datos is None:
            return None, None
        if datos["mrentabilidad_annual"].notna().any():
            return datos, consultado
        consultado = mes_anterior(consultado)
    return None, None


def contactados(mes, estrategia, ajustes):
    """Cuántos de los contactados por `estrategia` en `mes` caen en cada perfil y cuánto le dejaron al banco en el
    último año, en total y por perfil. Si el mes trae anulada alguna variable de las reglas, solo el total, con
    `sin_perfiles` y la lista de las que faltan. None si faltan las decisiones o los datos del mes."""
    ruta = CARPETA_DECISIONES / f"{mes}.parquet"
    datos = leer_historia(mes, VARIABLES_DE_PERFIL)
    if not ruta.exists() or datos is None:
        return None
    decisiones = pd.read_parquet(ruta)
    elegidos = decisiones.loc[(decisiones["estrategia"] == estrategia) & (decisiones["enviar"] == 1), ["numero_de_cliente"]]
    rentabilidad, mes_rentabilidad = rentabilidad_disponible(mes)
    resultado = {"total": len(elegidos), "mes_rentabilidad": mes_rentabilidad}
    if rentabilidad is not None:
        elegidos = elegidos.merge(rentabilidad, on="numero_de_cliente", how="left")
        resultado["rentabilidad_total"] = round(float(elegidos["mrentabilidad_annual"].sum()))
    if not con_variables_de_perfil(datos):
        return {**resultado, "sin_perfiles": True, "faltan": [v for v in VARIABLES_DE_PERFIL if datos[v].isna().all()]}
    tabla = elegidos.merge(datos, on="numero_de_cliente", how="left")
    tabla["perfil"] = asignar_perfiles(tabla, ajustes)
    resultado["clientes"] = tabla.groupby("perfil").size().to_dict()
    if rentabilidad is not None:
        resultado["rentabilidad"] = tabla.groupby("perfil")["mrentabilidad_annual"].sum().round(0).to_dict()
    return resultado


def perfiles_de_las_bajas(mes, ajustes):
    """Cuántos BAJA+2 reales de un mes medido cayeron en cada perfil. None si el mes no tiene los datos."""
    datos = leer_historia(mes, VARIABLES_DE_PERFIL)
    if not con_variables_de_perfil(datos):
        return None
    clases = leer_clase(mes)
    bajas = datos.merge(clases.loc[clases["clase_ternaria"] == "BAJA+2", ["numero_de_cliente"]], on="numero_de_cliente")
    return asignar_perfiles(bajas, ajustes).value_counts().to_dict()


def leer_nombres_de_variables():
    """{variable: nombre legible} de pipeline/nombres_variables.csv; vacío si no está."""
    if not NOMBRES_VARIABLES.exists():
        return {}
    with open(NOMBRES_VARIABLES, encoding="utf-8") as archivo:
        return {fila["variable"]: fila["nombre"] for fila in csv.DictReader(archivo)}


# ---------- Resumen de 3 frases ----------

def en_millones(valor):
    return "$ " + f"{valor / 1e6:,.1f}".replace(",", " ").replace(".", ",").replace(" ", ".") + " M"


def en_miles(valor):
    return f"{valor:,.0f}".replace(",", ".")


def resumen(meses, i, campeona):
    """Tres frases del mes i: la recomendación, el último mes medido hasta ese momento y los avisos de los datos."""
    m = meses[i]
    frases = []
    if m["envios"] is not None and m["clientes"]:
        porcentaje = f"{100 * m['envios'] / m['clientes']:.1f}".replace(".", ",")
        frases.append(f"Recomendación del mes: Contactar a {en_miles(m['envios'])} clientes ({porcentaje}% del total).")
    medidos = [x for x in meses[: i + 1] if x.get("medido") and x["medido"]["medido_en"] <= m["mes"]]
    if medidos:
        u, r = medidos[-1], medidos[-1]["medido"]
        posibles = "" if r["alcanzable"] is None else f" de {en_millones(r['alcanzable'])} posibles"
        frases.append(f"Actualización del desempeño: {en_millones(r['ganancia'][campeona])} de ganancia para "
                      f"{NOMBRES_DE_MES[u['mes'] % 100 - 1]}{posibles}. Se acertaron {en_miles(r['aciertos'])} de sus "
                      f"{en_miles(r['bajas'])} bajas.")
    else:
        frases.append("Actualización del desempeño: todavía no hay meses medidos.")
    frases.append(m["avisos"])
    return frases


# ---------- Armado ----------

def lift(aciertos, envios, bajas, clientes):
    """Precisión de los envíos sobre la tasa de bajas del mes: cuántas veces más BAJA+2 hay entre los contactados
    que en el total de clientes. 1 es contactar al azar. None si falta algún dato."""
    if not envios or aciertos is None or not bajas or not clientes:
        return None
    return (aciertos / envios) / (bajas / clientes)


def leer_registro():
    """{(modelo, mes a predecir): meses con que entrenó}, de la última vez que se entrenó cada uno."""
    if not REGISTRO.exists():
        return {}
    registro = pd.read_csv(REGISTRO).drop_duplicates(["modelo", "mes_a_predecir"], keep="last")
    return {(m, int(p)): [int(x) for x in str(s).split()]
            for m, p, s in zip(registro["modelo"], registro["mes_a_predecir"], registro["meses_entrena"])}


def con_coma(numero, decimales=2):
    return f"{numero:.{decimales}f}".replace(".", ",")


def nombres_de_meses(meses):
    """[201912, 202001, 202002] -> "diciembre de 2019, enero y febrero de 2020"."""
    por_anio = {}
    for mes in meses:
        por_anio.setdefault(mes // 100, []).append(NOMBRES_DE_MES[mes % 100 - 1])
    return ", ".join(f"{enumerar(nombres)} de {anio}" for anio, nombres in por_anio.items())


def proporcion_en_palabras(proporcion):
    if proporcion >= 0.8:
        return "casi todas"
    if proporcion >= 0.65:
        return "tres cuartos"
    return "la mitad" if proporcion >= 0.4 else "menos de la mitad"


def describir_modelo_base(nombre, ajustes, mes, registro, principal):
    """Clases y pesos, ventana de entrenamiento del mes y, si no es el principal, en qué difiere de él."""
    params, pesos, arboles, _ = leer_hiperparametros(ajustes["hiperparametros"])
    clases = ["BAJA+2 con peso 1"] + [f"{clase} con peso {con_coma(peso)}" for clase, peso in sorted(pesos.items())]
    texto = enumerar(clases) + ("." if "BAJA+3" in pesos else "; las BAJA+3 cuentan como clientes que siguen.")
    desde, hasta = ajustes["meses_atras_desde"], ajustes["meses_atras_hasta"]
    teoricos = [mes_de_periodo(periodo(mes) - atras) for atras in range(desde, hasta - 1, -1)]
    reales = registro.get((nombre, mes), teoricos)
    salteados = [m for m in teoricos if m not in reales]
    texto += f" Ventana de {hasta} a {desde} meses atrás ({nombres_de_meses(reales)}"
    texto += (f"; se salteó {nombres_de_meses(salteados)} por variables críticas en cero)." if salteados else ").")
    if principal is None:
        return texto
    params_p, _, arboles_p, _ = principal
    diferencias = []
    if arboles != arboles_p:
        diferencias.append(f"usa {arboles} árboles en lugar de {arboles_p}")
    if proporcion_en_palabras(params["feature_fraction"]) != proporcion_en_palabras(params_p["feature_fraction"]):
        diferencias.append(f"cada árbol mira {proporcion_en_palabras(params['feature_fraction'])} de las variables en lugar de "
                           f"{proporcion_en_palabras(params_p['feature_fraction'])}")
    if params["min_data_in_leaf"] != params_p["min_data_in_leaf"]:
        diferencias.append(f"pide al menos {params['min_data_in_leaf']} clientes por hoja en lugar de {params_p['min_data_in_leaf']}")
    if params.get("max_bin") != params_p.get("max_bin"):
        diferencias.append(f"distingue {'más' if params['max_bin'] > params_p['max_bin'] else 'menos'} valores dentro de cada variable")
    return texto + (f" Frente al principal: {enumerar(diferencias)}." if diferencias else "")


def meses_cortos(meses):
    """[201912, 202001, 202002] -> "dic 2019, ene y feb 2020"."""
    por_anio = {}
    for mes in meses:
        por_anio.setdefault(mes // 100, []).append(NOMBRES_DE_MES[mes % 100 - 1][:3])
    return ", ".join(f"{enumerar(nombres)} {anio}" for anio, nombres in por_anio.items())


# Filas de la ficha comparativa de los modelos, en orden
FILAS_DE_LA_FICHA = ["Clases y pesos", "Ventana de entrenamiento", "Árboles", "Velocidad de aprendizaje", "Hojas por árbol",
                     "Clientes mínimos por hoja", "Variables que mira cada árbol", "Valores que distingue por variable",
                     "Clientes que siguen en la muestra", "Semillas", "Reordenamiento del corte"]


def ficha_de_modelos(config, estrategias, mes, registro):
    """{modelo: [valor de cada fila de FILAS_DE_LA_FICHA]} para el mes. Un modelo reordenado muestra los datos de
    su modelo base y, en la última fila, la franja y los meses de la segunda etapa."""
    ficha = {}
    for e in estrategias:
        ajustes = config["modelos"][e["modelo"]]
        base = ajustes.get("segunda_etapa_de", e["modelo"])
        ajustes_base = config["modelos"][base]
        params, pesos, arboles, _ = leer_hiperparametros(ajustes_base["hiperparametros"])
        clases = " · ".join(["BAJA+2: 1"] + [f"{clase}: {con_coma(peso)}" for clase, peso in sorted(pesos.items())])
        if "BAJA+3" not in pesos:
            clases += " · BAJA+3: como si siguiera"
        desde, hasta = ajustes_base["meses_atras_desde"], ajustes_base["meses_atras_hasta"]
        teoricos = [mes_de_periodo(periodo(mes) - atras) for atras in range(desde, hasta - 1, -1)]
        reales = registro.get((base, mes), teoricos)
        if "segunda_etapa_de" in ajustes:
            menor, mayor = (100 * f for f in ajustes["franja"])
            conocidos = [mes_de_periodo(periodo(mes) - atras) for atras in (MESES_HASTA_CONOCIDO + 1, MESES_HASTA_CONOCIDO)]
            reordena = (f"Del {con_coma(menor, 1)}% al {con_coma(mayor, 0)}% del total de clientes, con "
                        f"{meses_cortos(conocidos)} ({ajustes.get('semillas', 1)} semillas)")
        else:
            reordena = "No"
        ficha[e["modelo"]] = [
            clases, f"{hasta} a {desde} meses atrás ({meses_cortos(reales)})", f"{arboles:,}".replace(",", "."),
            con_coma(params["learning_rate"], 3), str(params["num_leaves"]), str(params["min_data_in_leaf"]),
            f"{round(100 * params['feature_fraction'])}%", str(params.get("max_bin", 255)),
            f"{round(100 * ajustes_base['muestra_continua'])}%", str(ajustes_base.get("semillas", 1)), reordena]
    return ficha


def describir_modelos(config, estrategias, mes, registro):
    """{modelo: descripción breve para el mes}: la de la vista Modelo y la del alternativo en la vista Comercial."""
    principal = config["modelos"][estrategias[0]["modelo"]]
    hiper_principal = leer_hiperparametros(principal["hiperparametros"])
    textos = {}
    for e in estrategias:
        ajustes = config["modelos"][e["modelo"]]
        if "segunda_etapa_de" in ajustes:
            menor, mayor = (100 * f for f in ajustes["franja"])
            conocidos = [mes_de_periodo(periodo(mes) - atras) for atras in (MESES_HASTA_CONOCIDO + 1, MESES_HASTA_CONOCIDO)]
            textos[e["modelo"]] = (
                "Un segundo modelo parte de las predicciones de su modelo base y reordena a los clientes que quedaron "
                f"cerca del límite de contacto (entre el {con_coma(menor, 1)}% y el {con_coma(mayor, 0)}% del total de clientes). "
                f"Se entrena con los dos últimos meses conocidos ({nombres_de_meses(conocidos)}).")
        else:
            textos[e["modelo"]] = describir_modelo_base(e["modelo"], ajustes, mes, registro,
                                                        None if e["rol"] == "actual" else hiper_principal)
    return textos


def describir_estrategias(config):
    """Clave, nombres, descripción, modelo y rol de cada estrategia; la campeona primero. `nombre` es el técnico
    (vista Modelo); `nombre_negocio` y `descripcion`, los de la vista Negocio. Si faltan, se usa el técnico."""
    campeona = config["campeona"]
    orden = [campeona] + [e for e in config["estrategias"] if e != campeona]
    estrategias = []
    for e in orden:
        modelo = config["estrategias"][e]["modelo"]
        ajustes = config["modelos"][modelo]
        nombre = ajustes.get("nombre", modelo)
        estrategias.append({"clave": e, "modelo": modelo, "nombre": nombre,
                            "nombre_negocio": ajustes.get("nombre_negocio", nombre),
                            "nombre_rol": ajustes.get("nombre_rol", nombre),
                            "descripcion": ajustes.get("descripcion", ""),
                            "rol": "actual" if e == campeona else "alternativo"})
    return estrategias


def datos_del_mes(tabla, mes, estrategias, criticas, curvas, perfiles=None, forzados=None):
    campeona = estrategias[0]
    forzado = (forzados or {}).get(mes)
    segundos = valor(tabla, mes, "segundos_total")
    anuladas = anuladas_del_mes(leer_calidad(mes), criticas)
    permanencia = valor(tabla, mes, "permanencia")
    psi = {e["modelo"]: valor(tabla, mes, "psi_score", e["modelo"]) for e in estrategias}
    clase, texto = diagnostico(segundos, [a for a in anuladas if a[2]], permanencia, psi[campeona["modelo"]], forzado)
    envios = valor(tabla, mes, "envios", campeona["clave"])
    datos = {
        "mes": mes, "clientes": valor(tabla, mes, "clientes"), "envios": envios,
        "costo": None if envios is None else envios * COSTO_ESTIMULO, "segundos": segundos, "permanencia": permanencia,
        "psi_score": psi, "anuladas": anuladas, "diagnostico": {"clase": clase, "texto": texto},
        "avisos": avisos(segundos, anuladas, permanencia, psi[campeona["modelo"]], forzado),
        "importancia": importancia(campeona["modelo"], mes),
        "contactados": contactados(mes, campeona["clave"], perfiles) if perfiles else None,
    }
    bajas = valor(tabla, mes, "bajas2")
    if bajas is not None and valor(tabla, mes, "ganancia", campeona["clave"]) is not None:
        maximo = valor(tabla, mes, "ganancia_maxima_curva", campeona["modelo"])
        envios_por = {e["clave"]: valor(tabla, mes, "envios", e["clave"]) for e in estrategias}
        aciertos_por = {e["clave"]: valor(tabla, mes, "aciertos", e["clave"]) for e in estrategias}
        datos["medido"] = {
            "bajas": bajas, "medido_en": corrida_que_lo_mide(mes),
            "ganancia": {e["clave"]: valor(tabla, mes, "ganancia", e["clave"]) for e in estrategias},
            "aciertos": aciertos_por[campeona["clave"]],
            "envios": envios_por,
            # Lift en el corte de la estrategia de cada modelo
            "lift": {e["modelo"]: lift(aciertos_por[e["clave"]], envios_por[e["clave"]], bajas, datos["clientes"])
                     for e in estrategias},
            # Mejor corte real; si el mes se midió antes de existir esa métrica, el suavizado
            "alcanzable": maximo if maximo is not None else valor(tabla, mes, "ganancia_maxima_suavizada", campeona["modelo"]),
            "auc": {e["modelo"]: valor(tabla, mes, "auc", e["modelo"]) for e in estrategias},
            "calibracion": {e["modelo"]: (lambda esperadas: None if esperadas is None else esperadas / bajas)(
                valor(tabla, mes, "bajas2_esperadas", e["modelo"])) for e in estrategias},
            "curvas": {modelo: grupo.sort_values("envios")[["envios", "ganancia"]].to_numpy().tolist()
                       for modelo, grupo in curvas[curvas["mes"] == mes].groupby("modelo")},
            "perfiles_bajas": perfiles_de_las_bajas(mes, perfiles) if perfiles else None,
        }
    return datos


def armar_datos():
    config = leer_config()
    tabla = leer_metricas()
    estrategias = describir_estrategias(config)
    criticas = config.get("variables_criticas", [])
    procesados = sorted(int(m) for m in tabla.loc[tabla["metrica"] == "segundos_total", "mes"].unique())
    curvas = leer_curvas()
    drift = matriz_de_drift(procesados, criticas)
    drift_entrenamiento = matriz_de_drift(procesados, criticas, "psi_entrenamiento")
    perfiles = config.get("perfiles")
    forzados = leer_forzados()
    meses = [datos_del_mes(tabla, m, estrategias, set(criticas), curvas, perfiles, forzados) for m in procesados]
    registro = leer_registro()
    for i, m in enumerate(meses):
        m["resumen"] = resumen(meses, i, estrategias[0]["clave"])
        m["descripciones"] = describir_modelos(config, estrategias, m["mes"], registro)
        m["ficha"] = ficha_de_modelos(config, estrategias, m["mes"], registro)
    return {
        "estrategias": estrategias, "criticas": criticas, "ruido": RUIDO_MENSUAL, "limite_segundos": LIMITE_SEGUNDOS,
        "ganancia_acierto": GANANCIA_ACIERTO, "costo_estimulo": COSTO_ESTIMULO,
        "regla": config["cambio_de_campeona"], "meses": meses, "filas_de_la_ficha": FILAS_DE_LA_FICHA,
        "drift": {"meses": procesados, **drift},
        "drift_entrenamiento": {"meses": procesados, **drift_entrenamiento},
        # Las variables de los dos mapas, sin repetir, en el orden en que aparecen
        "distribuciones": distribuciones(procesados, list(dict.fromkeys(drift["variables"] + drift_entrenamiento["variables"]))),
        "perfiles": ({p: {**t, "descripcion": describir_perfiles(perfiles)[p]} for p, t in perfiles["textos"].items()}
                     if perfiles else {}),
        "nombres": leer_nombres_de_variables(),
    }


def fuentes_embebidas():
    reglas = []
    for familia, archivo, pesos in ARCHIVOS_DE_FUENTES:
        contenido = base64.b64encode((FUENTES / archivo).read_bytes()).decode("ascii")
        reglas.append(f"@font-face {{ font-family: '{familia}'; font-weight: {pesos}; font-display: swap; "
                      f"src: url(data:font/woff2;base64,{contenido}) format('woff2'); }}")
    return "\n".join(reglas)


class SinNumpy(json.JSONEncoder):
    def default(self, objeto):
        if isinstance(objeto, np.generic):
            return objeto.item()
        return super().default(objeto)


def armar_dashboard():
    """Escribe reportes/dashboard.html con toda la historia de los meses procesados, y el resumen del último mes."""
    armados = armar_datos()
    if armados["meses"]:
        ultimo = armados["meses"][-1]
        guardar(lambda ruta: ruta.write_text("\n".join(ultimo["resumen"]) + "\n", encoding="utf-8"),
                CARPETA_REPORTES / f"resumen_{ultimo['mes']}.txt")
    datos = json.dumps(armados, cls=SinNumpy, ensure_ascii=False).replace("</", "<\\/")
    pagina = (PLANTILLA.read_text(encoding="utf-8")
              .replace("/*FUENTES*/", fuentes_embebidas())
              .replace("<!--PLOTLY-->", f"<script>{get_plotlyjs()}</script>")
              .replace("/*DATOS*/null", datos))
    guardar(lambda ruta: ruta.write_text(pagina, encoding="utf-8"), DASHBOARD)
    return DASHBOARD


if __name__ == "__main__":
    print(f"Dashboard en {armar_dashboard()}")
