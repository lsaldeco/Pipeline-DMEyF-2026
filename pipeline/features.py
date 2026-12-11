"""Features de cada cliente y mes.

Es la única definición de las features: la usan el entrenamiento y la producción.
Para cada variable: el valor del mes, lags y deltas de 1 y 2 meses, cambios relativos contra 1 y 2 meses
atrás y la tendencia de los últimos 4 meses. Además, sumas de las tarjetas Visa y Master.
Si el cliente faltó un mes, el lag de ese mes queda NULL.
Para las variables de `historia_curada` de config.yaml suma además razones contra su historia: contra el promedio de
los 3 meses anteriores, contra el máximo de los 4 anteriores y contra el promedio de toda su historia, y el máximo y el
rango de los últimos 6 meses. Los modelos las usan solo si tienen `historia_curada: true`. Con
historia_completa=True (modelos con `historia_curada: todas`) las calcula para todas las variables, salvo las fechas
del calendario, la edad y la antigüedad, que crecen solas.
Con comportamiento=True (modelos con `comportamiento: true`) suma variables del comportamiento del cliente contra su
propio pasado: productos que no tiene y productos que cerró, dinero que entra y que sale, y meses desde el máximo.
features_vacias lista las que vienen en NULL para todos los clientes de un mes.
features_guardadas devuelve lo mismo que calcular_features, pero guarda cada mes en datos/features/ y lo reusa
mientras no cambie nada de lo que lo define. La usan correr_mes.py, el entrenamiento y la segunda etapa.
"""
import hashlib
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from pipeline.validacion_datos import CARPETA_HISTORIA, ESQUEMA, guardar, leer_esquema

# Fechas de cierre de las tarjetas: cambian con el calendario y no dicen nada del cliente
EXCLUIDAS = ["Visa_fultimo_cierre", "Master_fultimo_cierre"]
MESES_DE_HISTORIA = 3      # la tendencia usa el mes y los 3 anteriores
TARJETAS = ["msaldototal", "mconsumototal", "mlimitecompra", "mpagado"]
CONFIG = Path("config.yaml")
# Features ya calculadas, un archivo por mes (features_guardadas)
CARPETA_FEATURES = Path("datos/features")
# Sufijos de las features de la historia curada: entrenamiento.py las saca de los modelos que no las usan
SUFIJOS_HISTORIA_CURADA = ("_razon_promedio3", "_razon_maximo4", "_razon_historia", "_maximo6", "_rango6")
# Fechas que vienen en días contados desde la foto: para un cliente que no cambió nada, su delta contra el mes
# anterior es la cantidad de días del mes, así que sus derivadas dicen en qué mes estamos y no algo del cliente.
# Los modelos con sacar_derivadas_de_fechas no las usan; los lags se quedan (dicen hace cuánto pasó)
FECHAS_DEL_CALENDARIO = ["Visa_fechaalta", "Master_fechaalta", "Visa_Fvencimiento", "Master_Fvencimiento"]
DERIVADAS_DE_FECHAS = tuple(f"{fecha}_{derivada}" for fecha in FECHAS_DEL_CALENDARIO
                            for derivada in ("delta1", "delta2", "relativo1", "relativo2", "tendencia4"))
# Sin historia curada aunque se pida para todas: crecen solas, mes a mes
SIN_HISTORIA_CURADA = FECHAS_DEL_CALENDARIO + ["cliente_edad", "cliente_antiguedad"]


# Productos del cliente que cuentan para productos_sin_tener y productos_cerrados (cantidades del diccionario)
PRODUCTOS = ["ccaja_ahorro", "ccuenta_corriente", "ctarjeta_visa", "ctarjeta_master", "cprestamos_personales",
             "cprestamos_prendarios", "cprestamos_hipotecarios", "cplazo_fijo", "cinversion1", "cinversion2",
             "cseguro_vida", "cseguro_auto", "cseguro_vivienda", "cseguro_accidentes_personales", "ccaja_seguridad",
             "ccuenta_debitos_automaticos"]
# Dinero que entra a las cuentas y que sale de ellas en el mes (montos del diccionario; sin cheques, que son raros)
ENTRADAS = ["mpayroll", "mpayroll2", "mtransferencias_recibidas"]
SALIDAS = ["mtransferencias_emitidas", "mextraccion_autoservicio", "mpagodeservicios", "mpagomiscuentas",
           "mcuenta_debitos_automaticos", "mttarjeta_visa_debitos_automaticos", "mttarjeta_master_debitos_automaticos"]
# Columnas de comportamiento: entrenamiento.py las saca de los modelos que no las usan
COLUMNAS_COMPORTAMIENTO = ("productos_sin_tener", "productos_cerrados", "dinero_entra", "dinero_sale", "dinero_neto",
                           "dinero_entra_razon_promedio3", "dinero_sale_razon_promedio3")
SUFIJO_MESES_DESDE_MAXIMO = "_meses_desde_maximo6"


def periodo(mes):
    """El mes como número correlativo, para poder sumar y restar meses."""
    return (mes // 100) * 12 + mes % 100


def variables_base(ruta_esquema=ESQUEMA):
    return [v for v in leer_esquema(ruta_esquema) if v not in EXCLUIDAS]


def vacia_en_el_mes(columna):
    """Verdadero si `columna` viene en NULL para todos los clientes del mes (anulada o faltante)."""
    return f'count("{columna}") OVER (PARTITION BY foto_mes) = 0'


def sumar_tarjetas():
    """Suma de Visa y Master. Si el cliente no tiene ninguna de las dos, queda NULL.
    Si uno de los dos componentes viene vacío para todo el mes, la suma también queda NULL: tomarlo como
    cero daría solo la otra tarjeta, un valor falso que el modelo no distinguiría de uno real."""
    sumas = [f"""CASE WHEN {vacia_en_el_mes(f"Visa_{c}")} OR {vacia_en_el_mes(f"Master_{c}")} THEN NULL
                      WHEN "Visa_{c}" IS NULL AND "Master_{c}" IS NULL THEN NULL
                      ELSE coalesce("Visa_{c}", 0) + coalesce("Master_{c}", 0) END AS "tarjetas_{c}" """
             for c in TARJETAS]
    componentes = ["Visa_msaldototal", "Master_msaldototal", "Visa_mlimitecompra", "Master_mlimitecompra"]
    sumas.append(f"""CASE WHEN {" OR ".join(vacia_en_el_mes(c) for c in componentes)} THEN NULL
                     ELSE (coalesce("Visa_msaldototal", 0) + coalesce("Master_msaldototal", 0))
                          / nullif(coalesce("Visa_mlimitecompra", 0) + coalesce("Master_mlimitecompra", 0), 0)
                     END AS tarjetas_saldo_sobre_limite""")
    return sumas


def calcular_features(meses, carpeta_historia=CARPETA_HISTORIA, ruta_esquema=ESQUEMA, historia_completa=False,
                      comportamiento=False):
    """Devuelve un DataFrame con numero_de_cliente, foto_mes y las features de los meses pedidos.
    historia_completa: historia curada de todas las variables, no solo las de la lista de config.yaml.
    comportamiento: suma las variables de comportamiento_del_cliente."""
    variables = variables_base(ruta_esquema)
    desde = min(periodo(m) for m in meses) - MESES_DE_HISTORIA
    lista_meses = ", ".join(str(m) for m in meses)

    historia = []
    for v in variables:
        historia += [f'first_value("{v}") OVER mes_1 AS "{v}_lag1"',
                     f'first_value("{v}") OVER mes_2 AS "{v}_lag2"',
                     f'regr_slope("{v}", periodo) OVER ultimos_4 AS "{v}_tendencia4"']

    # (cálculo, nombre) de cada feature. Todas se guardan como FLOAT para ocupar la mitad de memoria.
    derivadas = []
    for v in variables:
        derivadas += [(f'"{v}"', v), (f'"{v}_lag1"', f"{v}_lag1"), (f'"{v}_lag2"', f"{v}_lag2"),
                      (f'"{v}" - "{v}_lag1"', f"{v}_delta1"),
                      (f'"{v}" - "{v}_lag2"', f"{v}_delta2"),
                      (f'("{v}" - "{v}_lag1") / (abs("{v}_lag1") + 1)', f"{v}_relativo1"),
                      (f'("{v}" - "{v}_lag2") / (abs("{v}_lag2") + 1)', f"{v}_relativo2"),
                      (f'"{v}_tendencia4"', f"{v}_tendencia4")]
    derivadas += [(f'"tarjetas_{c}"', f"tarjetas_{c}") for c in TARJETAS]
    derivadas.append(('tarjetas_saldo_sobre_limite', 'tarjetas_saldo_sobre_limite'))

    consulta = f"""
        WITH datos AS (
            SELECT *, (foto_mes // 100) * 12 + foto_mes % 100 AS periodo
            FROM read_parquet('{(carpeta_historia / "*.parquet").as_posix()}')
            WHERE (foto_mes // 100) * 12 + foto_mes % 100 >= {desde}
        ),
        con_historia AS (
            SELECT numero_de_cliente, foto_mes, {", ".join(f'"{v}"' for v in variables)},
                   {", ".join(sumar_tarjetas())},
                   {", ".join(historia)}
            FROM datos
            WINDOW mes_1 AS (PARTITION BY numero_de_cliente ORDER BY periodo
                             RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING),
                   mes_2 AS (PARTITION BY numero_de_cliente ORDER BY periodo
                             RANGE BETWEEN 2 PRECEDING AND 2 PRECEDING),
                   ultimos_4 AS (PARTITION BY numero_de_cliente ORDER BY periodo
                                 RANGE BETWEEN 3 PRECEDING AND CURRENT ROW)
        )
        SELECT numero_de_cliente, foto_mes,
               {", ".join(f'CAST({calculo} AS FLOAT) AS "{nombre}"' for calculo, nombre in derivadas)}
        FROM con_historia
        WHERE foto_mes IN ({lista_meses})
        ORDER BY foto_mes, numero_de_cliente
    """
    with duckdb.connect() as con:
        features = con.execute(consulta).df()
    con_historia = ([v for v in variables if v not in SIN_HISTORIA_CURADA] if historia_completa
                    else variables_de_historia_curada())
    curadas = historia_curada(meses, carpeta_historia, con_historia)
    if curadas is not None:
        features = features.merge(curadas, on=["numero_de_cliente", "foto_mes"], how="left")
    if comportamiento:
        features = features.merge(comportamiento_del_cliente(meses, carpeta_historia),
                                  on=["numero_de_cliente", "foto_mes"], how="left")
    return features


def etiqueta_de_opciones(opciones):
    """Nombre de la carpeta de datos/features/ para una combinación de opciones: base, comportamiento, etc."""
    return "_".join(k for k, v in sorted(opciones.items()) if v) or "base"


def huella_de_features(mes, carpeta_historia, ruta_esquema, opciones):
    """Todo lo que define las features de `mes`: el código de este archivo, el esquema, la lista de historia_curada
    de config.yaml, las opciones y los archivos de historia de `mes` y de los meses anteriores (la historia curada usa
    toda la historia). Si cambia cualquiera de esas cosas, cambia la huella y el mes se vuelve a calcular."""
    historia = sorted((r.name, r.stat().st_size, r.stat().st_mtime_ns)
                      for r in Path(carpeta_historia).glob("*.parquet") if r.stem.isdigit() and int(r.stem) <= mes)
    partes = {"codigo": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "esquema": hashlib.sha256(Path(ruta_esquema).read_bytes()).hexdigest(),
              "historia_curada": variables_de_historia_curada(), "opciones": opciones, "historia": historia}
    return hashlib.sha256(json.dumps(partes, sort_keys=True).encode("utf-8")).hexdigest()


def leer_guardadas(mes, huella, carpeta):
    """Las features guardadas de `mes` si su huella coincide; None si no están, no coinciden o no se pueden leer."""
    ruta, ruta_huella = carpeta / f"{mes}.parquet", carpeta / f"{mes}.huella.txt"
    try:
        if ruta.exists() and ruta_huella.exists() and ruta_huella.read_text(encoding="utf-8").strip() == huella:
            return pd.read_parquet(ruta)
    except Exception as error:
        print(f"ATENCIÓN: no se pudieron leer las features guardadas de {mes} ({error}); se calculan", flush=True)
    return None


def escribir_guardadas(tabla, mes, huella, carpeta):
    """Guarda las features de `mes` y después su huella. Si falla, avisa y sigue: la próxima vez se calculan."""
    try:
        guardar(lambda ruta: tabla.to_parquet(ruta, index=False), carpeta / f"{mes}.parquet")
        guardar(lambda ruta: ruta.write_text(huella, encoding="utf-8"), carpeta / f"{mes}.huella.txt")
    except Exception as error:
        print(f"ATENCIÓN: no se pudieron guardar las features de {mes} ({error})", flush=True)


def features_guardadas(meses, carpeta_historia=CARPETA_HISTORIA, ruta_esquema=ESQUEMA, historia_completa=False,
                       comportamiento=False, carpeta=CARPETA_FEATURES):
    """Lo mismo que calcular_features, pero guarda las features de cada mes en datos/features/ y las reusa mientras
    su huella no cambie, en lugar de recalcularlas cada vez. Las de un mes no dependen de los otros meses pedidos, así
    que calcularlas juntas o de a una da lo mismo. Si leer o guardar falla, se calculan como siempre."""
    opciones = {"historia_completa": historia_completa, "comportamiento": comportamiento}
    carpeta = Path(carpeta) / etiqueta_de_opciones(opciones)
    partes, faltan = {}, {}
    for mes in sorted(set(meses)):
        huella = huella_de_features(mes, carpeta_historia, ruta_esquema, opciones)
        guardadas = leer_guardadas(mes, huella, carpeta)
        if guardadas is None:
            faltan[mes] = huella
        else:
            partes[mes] = guardadas
    if faltan:
        calculadas = calcular_features(list(faltan), carpeta_historia, ruta_esquema, **opciones)
        for mes, huella in faltan.items():
            del_mes = calculadas[calculadas["foto_mes"] == mes].reset_index(drop=True)
            partes[mes] = del_mes
            if len(del_mes):
                escribir_guardadas(del_mes, mes, huella, carpeta)
    return pd.concat([partes[m] for m in sorted(partes)], ignore_index=True)


def suma_de(componentes):
    """Suma de los montos. NULL si el cliente no tiene ninguno o si alguno viene vacío para todo el mes (anulado):
    tomarlo como cero daría un valor falso que el modelo no distinguiría de uno real."""
    vacio = " OR ".join(vacia_en_el_mes(c) for c in componentes)
    todos_nulos = " AND ".join(f'"{c}" IS NULL' for c in componentes)
    suma = " + ".join(f'coalesce("{c}", 0)' for c in componentes)
    return f"CASE WHEN {vacio} THEN NULL WHEN {todos_nulos} THEN NULL ELSE {suma} END"


def comportamiento_del_cliente(meses, carpeta_historia=CARPETA_HISTORIA):
    """Comportamiento del cliente contra su propio pasado:
    - productos_sin_tener: cuántos de PRODUCTOS están en 0 (los NULL no cuentan);
    - productos_cerrados: cuántos están en 0 y tuvieron valor en alguno de los 3 meses anteriores;
    - dinero_entra y dinero_sale (ENTRADAS y SALIDAS), su diferencia y cada uno contra su promedio de 3 meses;
    - <variable>_meses_desde_maximo6: hace cuántos meses tuvo su máximo de los últimos 6, para las variables de la
      historia curada y el dinero que entra y sale."""
    hasta = max(periodo(m) for m in meses)
    desde = min(periodo(m) for m in meses) - 6
    curadas = variables_de_historia_curada()
    leidas = list(dict.fromkeys(PRODUCTOS + ENTRADAS + SALIDAS + curadas))
    sin_tener = " + ".join(f'CASE WHEN "{p}" = 0 THEN 1 ELSE 0 END' for p in PRODUCTOS)
    cerrados = " + ".join(f'CASE WHEN "{p}" = 0 AND max("{p}") OVER anteriores_3 > 0 THEN 1 ELSE 0 END' for p in PRODUCTOS)
    con_maximo = curadas + ["dinero_entra", "dinero_sale"]
    meses_desde_maximo = [f'periodo - arg_max(periodo, "{v}") OVER ultimos_6 AS "{v}{SUFIJO_MESES_DESDE_MAXIMO}"'
                          for v in con_maximo]
    columnas = list(COLUMNAS_COMPORTAMIENTO) + [f"{v}{SUFIJO_MESES_DESDE_MAXIMO}" for v in con_maximo]
    consulta = f"""
        WITH datos AS (
            SELECT numero_de_cliente, foto_mes, (foto_mes // 100) * 12 + foto_mes % 100 AS periodo,
                   {", ".join(f'"{v}"' for v in leidas)}
            FROM read_parquet('{(carpeta_historia / "*.parquet").as_posix()}')
            WHERE (foto_mes // 100) * 12 + foto_mes % 100 BETWEEN {desde} AND {hasta}
        ),
        del_mes AS (
            SELECT numero_de_cliente, foto_mes, periodo, {", ".join(f'"{v}"' for v in curadas)},
                   {sin_tener} AS productos_sin_tener,
                   {cerrados} AS productos_cerrados,
                   {suma_de(ENTRADAS)} AS dinero_entra,
                   {suma_de(SALIDAS)} AS dinero_sale
            FROM datos
            WINDOW anteriores_3 AS (PARTITION BY numero_de_cliente ORDER BY periodo
                                    RANGE BETWEEN 3 PRECEDING AND 1 PRECEDING)
        ),
        con_historia AS (
            SELECT numero_de_cliente, foto_mes, productos_sin_tener, productos_cerrados, dinero_entra, dinero_sale,
                   dinero_entra - dinero_sale AS dinero_neto,
                   dinero_entra / nullif(avg(dinero_entra) OVER anteriores_3, 0) AS dinero_entra_razon_promedio3,
                   dinero_sale / nullif(avg(dinero_sale) OVER anteriores_3, 0) AS dinero_sale_razon_promedio3,
                   {", ".join(meses_desde_maximo)}
            FROM del_mes
            WINDOW anteriores_3 AS (PARTITION BY numero_de_cliente ORDER BY periodo
                                    RANGE BETWEEN 3 PRECEDING AND 1 PRECEDING),
                   ultimos_6 AS (PARTITION BY numero_de_cliente ORDER BY periodo
                                 RANGE BETWEEN 5 PRECEDING AND CURRENT ROW)
        )
        SELECT numero_de_cliente, foto_mes, {", ".join(f'CAST("{c}" AS FLOAT) AS "{c}"' for c in columnas)}
        FROM con_historia
        WHERE foto_mes IN ({", ".join(str(m) for m in meses)})
    """
    with duckdb.connect() as con:
        return con.execute(consulta).df()


def variables_de_historia_curada(ruta_config=CONFIG):
    """Lista `historia_curada` de config.yaml; vacía si no está."""
    if not ruta_config.exists():
        return []
    return yaml.safe_load(ruta_config.read_text(encoding="utf-8")).get("historia_curada", [])


def historia_curada(meses, carpeta_historia=CARPETA_HISTORIA, variables=None):
    """Razones de cada variable de la historia curada contra su propia historia, y su máximo y rango de 6 meses.
    Usa toda la historia guardada (la razón contra la historia completa la necesita). Una razón con denominador 0 queda
    NULL. Sin `variables`, las de config.yaml. None si no hay variables."""
    variables = variables_de_historia_curada() if variables is None else variables
    if not variables:
        return None
    hasta = max(periodo(m) for m in meses)
    calculos = []
    for v in variables:
        calculos += [f'"{v}" / nullif(avg("{v}") OVER anteriores_3, 0) AS "{v}_razon_promedio3"',
                     f'"{v}" / nullif(max("{v}") OVER anteriores_4, 0) AS "{v}_razon_maximo4"',
                     f'"{v}" / nullif(avg("{v}") OVER toda_la_historia, 0) AS "{v}_razon_historia"',
                     f'max("{v}") OVER ultimos_6 AS "{v}_maximo6"',
                     f'max("{v}") OVER ultimos_6 - min("{v}") OVER ultimos_6 AS "{v}_rango6"']
    columnas = [c.rsplit(" AS ", 1)[1] for c in calculos]
    consulta = f"""
        WITH datos AS (
            SELECT numero_de_cliente, foto_mes, (foto_mes // 100) * 12 + foto_mes % 100 AS periodo,
                   {", ".join(f'"{v}"' for v in variables)}
            FROM read_parquet('{(carpeta_historia / "*.parquet").as_posix()}')
            WHERE (foto_mes // 100) * 12 + foto_mes % 100 <= {hasta}
        ),
        con_historia AS (
            SELECT numero_de_cliente, foto_mes, {", ".join(calculos)}
            FROM datos
            WINDOW anteriores_3 AS (PARTITION BY numero_de_cliente ORDER BY periodo
                                    RANGE BETWEEN 3 PRECEDING AND 1 PRECEDING),
                   anteriores_4 AS (PARTITION BY numero_de_cliente ORDER BY periodo
                                    RANGE BETWEEN 4 PRECEDING AND 1 PRECEDING),
                   toda_la_historia AS (PARTITION BY numero_de_cliente ORDER BY periodo
                                        RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                   ultimos_6 AS (PARTITION BY numero_de_cliente ORDER BY periodo
                                 RANGE BETWEEN 5 PRECEDING AND CURRENT ROW)
        )
        SELECT numero_de_cliente, foto_mes, {", ".join(f"CAST({c} AS FLOAT) AS {c}" for c in columnas)}
        FROM con_historia
        WHERE foto_mes IN ({", ".join(str(m) for m in meses)})
    """
    with duckdb.connect() as con:
        return con.execute(consulta).df()


def features_vacias(features, mes):
    """Features en NULL para todos los clientes de `mes`, por ejemplo el lag de una variable que la validación
    anuló el mes anterior. El modelo no puede aprovecharlas, así que se puede entrenar sin ellas."""
    del_mes = features[features["foto_mes"] == mes].drop(columns=["numero_de_cliente", "foto_mes"])
    # Sin filas, isna().all() daría True en todas las columnas y se entrenaría sin ninguna feature
    if del_mes.empty:
        raise ValueError(f"No hay features de {mes}")
    return del_mes.columns[del_mes.isna().all()].tolist()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Uso: python -m pipeline.features [--guardar] <yyyymm> [<yyyymm> ...]")
    # Con --guardar, calcula y guarda en datos/features/ los meses que falten (por ejemplo, antes de la clase)
    guardar_meses = sys.argv[1] == "--guardar"
    meses_pedidos = [int(m) for m in sys.argv[2 if guardar_meses else 1:]]
    tabla = features_guardadas(meses_pedidos) if guardar_meses else calcular_features(meses_pedidos)
    columnas = [c for c in tabla.columns if c not in ("numero_de_cliente", "foto_mes")]
    print(f"{len(tabla)} filas, {len(columnas)} features")
    print(tabla.groupby("foto_mes").size().to_string())
    nulos = tabla[columnas].isna().mean().sort_values(ascending=False)
    print("\nFeatures con más nulos:\n", nulos.head(10).round(3).to_string())
