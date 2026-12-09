"""Paso 2: validación de los datos del mes.

Toma la copia del mes (datos/crudo), convierte los valores a número y controla columnas, clientes y
cada variable. Guarda el mes validado en datos/historia y las medidas de calidad en datos/calidad.
Frena si el mes no es confiable. Si una variable viene entera en cero y eso no puede ser casualidad,
la pasa a NULL. Si falta una variable del esquema, la trata igual: queda en NULL y el mes sigue.
Si la distribución de una variable cambia más que lo habitual, avisa.
Con un motivo para forzar (correr_mes.py --forzar), los controles de clientes que harían frenar quedan como aviso y
el mes sigue; el control y el motivo se anotan en datos/meses_forzados.csv. Columnas y valores no numéricos frenan
siempre: con eso el mes no se puede procesar.
"""
import csv
import os
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from pipeline.ingesta import mes_anterior

CARPETA_CRUDO = Path("datos/crudo")
CARPETA_HISTORIA = Path("datos/historia")
CARPETA_CALIDAD = Path("datos/calidad")
MESES_FORZADOS = Path("datos/meses_forzados.csv")
ESQUEMA = Path("pipeline/esquema.csv")
CLAVE = ["numero_de_cliente", "foto_mes"]

# Los umbrales salen de la exploración de 201901 a 202006 (ver docs/umbrales.md).
# Con menos meses previos no hay con qué comparar. Se comparan como máximo los últimos 12.
MESES_MINIMOS = 3
MESES_COMPARADOS = 12
# Clientes: lo normal fue que siga entre el 99,4% y el 99,9% del total, y entre el 99,89% y el 99,99%
# de los activos. Un archivo cortado pierde activos e inactivos por igual.
PERMANENCIA_QUE_AVISA = 0.99
PERMANENCIA_ACTIVOS_MINIMA = 0.99
VARIABLE_DE_ACTIVIDAD = "ctrx_quarter"
# Los que no siguen se reparten entre deciles de numero_de_cliente: lo normal fue que el decil con más
# tenga entre el 15% y el 24%. Si falta un rango entero de clientes, ese decil se acerca al 100%.
CONCENTRACION_MAXIMA = 0.50
# Si falta más de esta proporción de las variables del esquema, el archivo no es del tipo esperado. Sin medir
FALTANTES_MAXIMAS = 0.50
# Una variable en cero para todos se anula si normalmente al menos esta cantidad de clientes
# tiene un valor distinto de cero: que ninguno lo tenga no puede ser casualidad.
CLIENTES_CON_VALOR_MINIMO = 100
# PSI: avisa si supera este valor y además el doble del máximo que tuvo la variable en los meses previos.
PSI_QUE_AVISA = 0.25
VECES_EL_MAXIMO_NORMAL = 2
GRUPOS_PSI = 10        # grupos para los valores distintos de cero, además de "nulo" y "cero"
MINIMO_PSI = 1e-4      # proporción mínima de un grupo, para no dividir por cero


class ErrorDeValidacion(Exception):
    """Los datos no son confiables y el pipeline tiene que frenar."""


def leer_esquema(ruta):
    """Variables que tiene que traer cada mes, sin la clave."""
    return pd.read_csv(ruta)["variable"].tolist()


def controlar_columnas(columnas, variables):
    """Devuelve las variables que faltan y las columnas que sobran, que no se usan.
    Frena si falta la clave o más de la mitad de las variables."""
    sin_clave = [c for c in CLAVE if c not in columnas]
    if sin_clave:
        raise ErrorDeValidacion(f"Faltan las columnas {sin_clave}")
    faltan = [v for v in variables if v not in columnas]
    if len(faltan) > FALTANTES_MAXIMAS * len(variables):
        raise ErrorDeValidacion(f"Faltan {len(faltan)} de {len(variables)} variables: "
                                "el archivo no es del tipo esperado")
    return faltan, [c for c in columnas if c not in CLAVE + variables]


def convertir_a_numeros(con, ruta_crudo, variables, faltan):
    """Crea la tabla `mes` con números; las variables que faltan quedan en NULL.
    Frena si algún valor no se puede convertir."""
    origen = f"read_parquet('{ruta_crudo.as_posix()}')"
    fallas = ", ".join(
        f'count("{v}") - count(TRY_CAST("{v}" AS DOUBLE)) AS "{v}"' for v in variables if v not in faltan)
    cantidad = con.execute(f"SELECT {fallas} FROM {origen}").df().iloc[0]
    con_fallas = cantidad[cantidad > 0].to_dict()
    if con_fallas:
        raise ErrorDeValidacion(f"Hay valores que no son números: {con_fallas}")

    claves = ", ".join(f"CAST({c} AS BIGINT) AS {c}" for c in CLAVE)
    valores = ", ".join(f'CAST(NULL AS DOUBLE) AS "{v}"' if v in faltan else f'CAST("{v}" AS DOUBLE) AS "{v}"'
                        for v in variables)
    con.execute(f"CREATE OR REPLACE TABLE mes AS SELECT {claves}, {valores} FROM {origen}")


def controlar_clientes(datos, anterior, forzar=None):
    """Compara los clientes con los del mes anterior. Frena si el archivo parece incompleto, salvo que se fuerce:
    en ese caso el problema queda en resumen["forzado"] y el mes sigue."""
    sigue = anterior["numero_de_cliente"].isin(datos["numero_de_cliente"])
    actividad = anterior[VARIABLE_DE_ACTIVIDAD]
    activos = actividad >= actividad.median() if actividad.notna().any() else None
    decil = pd.qcut(anterior["numero_de_cliente"], 10, labels=False)
    no_siguen = (~sigue).sum()

    resumen = {"permanencia": sigue.mean(),
               "permanencia_activos": sigue[activos].mean() if activos is not None else None,
               "concentracion": (~sigue).groupby(decil).sum().max() / no_siguen if no_siguen else 0.0}
    problemas = []
    if resumen["permanencia_activos"] is not None and resumen["permanencia_activos"] < PERMANENCIA_ACTIVOS_MINIMA:
        problemas.append(f"Solo sigue el {resumen['permanencia_activos']:.2%} de los clientes activos")
    if resumen["concentracion"] > CONCENTRACION_MAXIMA:
        problemas.append(f"El {resumen['concentracion']:.0%} de los que no siguen está en un mismo rango "
                         "de números de cliente")
    if problemas and not forzar:
        raise ErrorDeValidacion("; ".join(problemas) + ": el archivo puede estar incompleto. Si se revisó y el mes "
                                'está bien: python correr_mes.py <archivo> --forzar "<motivo>"')
    resumen["forzado"] = "; ".join(problemas) or None
    resumen["aviso"] = resumen["permanencia"] < PERMANENCIA_QUE_AVISA
    return resumen


def anotar_forzado(mes, control, motivo):
    """Deja registro de un mes procesado a pesar de un control que lo habría frenado."""
    nuevo = not MESES_FORZADOS.exists()
    MESES_FORZADOS.parent.mkdir(parents=True, exist_ok=True)
    with open(MESES_FORZADOS, "a", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        if nuevo:
            escritor.writerow(["foto_mes", "fecha", "control", "motivo"])
        escritor.writerow([mes, datetime.now().isoformat(timespec="seconds"), control, motivo])


def leer_forzados():
    """{mes: (control, motivo)} de los meses procesados con --forzar; el último registro de cada mes."""
    if not MESES_FORZADOS.exists():
        return {}
    tabla = pd.read_csv(MESES_FORZADOS)
    return {int(f["foto_mes"]): (f["control"], f["motivo"]) for _, f in tabla.iterrows()}


def medir_calidad(datos, variables):
    """Por variable: proporción de ceros (entre los que tienen dato), de nulos, y clientes con valor."""
    valores = datos[variables]
    con_dato = valores.notna().sum()
    return pd.DataFrame({"variable": variables,
                         "ceros": ((valores == 0).sum() / con_dato.replace(0, np.nan)).to_numpy(),
                         "nulos": valores.isna().mean().to_numpy(),
                         "con_valor": (valores.notna() & (valores != 0)).sum().to_numpy()})


def asignar_grupos(valores, bordes):
    """0 = nulo, 1 = cero, 2 en adelante = grupos de los demás valores."""
    grupos = 2 + np.searchsorted(bordes, valores, side="right")
    grupos = np.where(valores == 0, 1, grupos)
    return np.where(np.isnan(valores), 0, grupos)


def calcular_psi(referencia, actual):
    """Cuánto cambió la distribución. Los bordes de los grupos salen del mes de referencia."""
    distintos = referencia[~np.isnan(referencia) & (referencia != 0)]
    bordes = (np.unique(np.quantile(distintos, np.linspace(0, 1, GRUPOS_PSI + 1)[1:-1]))
              if len(distintos) else np.array([]))
    cantidad = len(bordes) + 3
    p_ref = np.bincount(asignar_grupos(referencia, bordes), minlength=cantidad) / len(referencia)
    p_act = np.bincount(asignar_grupos(actual, bordes), minlength=cantidad) / len(actual)
    p_ref, p_act = np.maximum(p_ref, MINIMO_PSI), np.maximum(p_act, MINIMO_PSI)
    return float(np.sum((p_act - p_ref) * np.log(p_act / p_ref)))


def leer_calidad_previa(mes, carpeta_calidad):
    """Medidas de los últimos meses anteriores a `mes`, del más viejo al más nuevo."""
    rutas = sorted(r for r in carpeta_calidad.glob("*.csv") if int(r.stem) < mes)[-MESES_COMPARADOS:]
    if not rutas:
        return None
    return pd.concat([pd.read_csv(r).assign(foto_mes=int(r.stem)) for r in rutas])


def leer_parquet(con, ruta, columnas="*"):
    return con.execute(f"SELECT {columnas} FROM read_parquet('{ruta.as_posix()}')").df()


def medir_psi(con, datos, variables, previa, carpeta_historia):
    """PSI de cada variable contra el último mes en que no fue anulada. NaN si no hay ninguno."""
    if previa is None:
        return pd.Series(np.nan, index=variables, name="psi")
    validos = previa[previa["accion"] != "anular"]
    referencia = validos.groupby("variable")["foto_mes"].max()
    leidos = {}
    psi = {}
    for v in variables:
        if v not in referencia:
            psi[v] = np.nan
            continue
        mes_ref = int(referencia[v])
        if mes_ref not in leidos:
            leidos[mes_ref] = leer_parquet(con, carpeta_historia / f"{mes_ref}.parquet")
        psi[v] = calcular_psi(leidos[mes_ref][v].to_numpy(np.float64), datos[v].to_numpy(np.float64))
    return pd.Series(psi, name="psi")


def decidir(calidad, previa):
    """Agrega lo normal de cada variable y qué se hace: nada, avisar o anular."""
    if previa is None or previa["foto_mes"].nunique() < MESES_MINIMOS:
        return calidad.assign(con_valor_normal=np.nan, psi_maximo_normal=np.nan, accion="sin historia")

    normal = previa.groupby("variable").agg(con_valor_normal=("con_valor", "median"))
    no_anuladas = previa[previa["accion"] != "anular"]
    psi_normal = no_anuladas.groupby("variable")["psi"].agg(["max", "count"])
    normal["psi_maximo_normal"] = psi_normal["max"].where(psi_normal["count"] >= MESES_MINIMOS)
    decidida = calidad.merge(normal.reset_index(), on="variable", how="left")

    anular = (decidida["ceros"] == 1) & (decidida["con_valor_normal"] >= CLIENTES_CON_VALOR_MINIMO)
    limite = np.maximum(PSI_QUE_AVISA, VECES_EL_MAXIMO_NORMAL * decidida["psi_maximo_normal"])
    avisar = decidida["psi"] > limite      # si no hay máximo normal, la comparación da falso

    accion = pd.Series("nada", index=decidida.index).mask(avisar, "avisar").mask(anular, "anular")
    return decidida.assign(accion=accion)


def guardar(escribir, destino):
    """Escribe en un archivo temporal y recién al final lo renombra."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(".tmp")
    escribir(temporal)
    os.replace(temporal, destino)


def guardar_historia(con, variables, anuladas, destino):
    """Escribe el mes validado, con las variables anuladas en NULL."""
    valores = ", ".join(
        f'CAST(NULL AS DOUBLE) AS "{v}"' if v in anuladas else f'"{v}"' for v in variables)
    consulta = f"SELECT {', '.join(CLAVE)}, {valores} FROM mes ORDER BY numero_de_cliente"
    guardar(lambda ruta: con.execute(f"COPY ({consulta}) TO '{ruta.as_posix()}' (FORMAT PARQUET)"), destino)


def validar(mes, carpeta_crudo=CARPETA_CRUDO, carpeta_historia=CARPETA_HISTORIA,
            carpeta_calidad=CARPETA_CALIDAD, ruta_esquema=ESQUEMA, forzar=None):
    ruta_crudo = carpeta_crudo / f"{mes}.parquet"
    if not ruta_crudo.exists():
        raise ErrorDeValidacion(f"No existe {ruta_crudo}: falta la ingesta")

    variables = leer_esquema(ruta_esquema)
    with duckdb.connect() as con:
        faltan, sobran = controlar_columnas(con.read_parquet(str(ruta_crudo)).columns, variables)
        convertir_a_numeros(con, ruta_crudo, variables, faltan)
        datos = con.execute("SELECT * FROM mes").df()

        ruta_anterior = carpeta_historia / f"{mes_anterior(mes)}.parquet"
        clientes = None
        if ruta_anterior.exists():
            anterior = leer_parquet(con, ruta_anterior, f"numero_de_cliente, {VARIABLE_DE_ACTIVIDAD}")
            clientes = controlar_clientes(datos, anterior, forzar)

        previa = leer_calidad_previa(mes, carpeta_calidad)
        calidad = medir_calidad(datos, variables)
        calidad["psi"] = medir_psi(con, datos, variables, previa, carpeta_historia).to_numpy()
        decidida = decidir(calidad, previa)
        # Una variable que falta se trata como anulada: queda en NULL y no sirve de referencia para el PSI
        decidida = decidida.assign(accion=decidida["accion"].mask(decidida["variable"].isin(faltan), "anular"))
        anuladas = decidida.loc[decidida["accion"] == "anular", "variable"].tolist()

        guardar_historia(con, variables, anuladas, carpeta_historia / f"{mes}.parquet")
        guardar(lambda ruta: decidida.to_csv(ruta, index=False), carpeta_calidad / f"{mes}.csv")

    forzado = (clientes or {}).get("forzado")
    return {"foto_mes": mes, "columnas_que_sobran": sobran, "faltantes": faltan, "clientes": clientes,
            "anuladas": anuladas, "forzado": {"control": forzado, "motivo": forzar} if forzado else None,
            "avisos": decidida.loc[decidida["accion"] == "avisar", "variable"].tolist()}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Uso: python -m pipeline.validacion_datos <yyyymm>")
    try:
        print(validar(int(sys.argv[1])))
    except ErrorDeValidacion as error:
        sys.exit(f"Validación frenada: {error}")
