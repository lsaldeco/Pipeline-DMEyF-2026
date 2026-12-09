"""Backtest en 2019 de las estrategias de corte y de las variantes de calibración.

Para cada mes de prueba (por defecto 201908, 201909 y 201910) hace lo mismo que el pipeline: entrena el
modelo con m-5 a m-3 y lo aplica al mes y a los meses conocidos. Después compara, con las bajas reales del mes,
la ganancia de cada estrategia:
- proporción fija (2,5%) y proporción óptima de m-2;
- umbral 0,025 con cada método de calibración (grupos, isotónica, Platt), en tres variantes:
  - solo_m2: calibrado con m-2, como hoy;
  - varios_meses: calibrado con m-2 y con m-6 y m-7, anteriores a la ventana de entrenamiento;
  - nivel_largo: la calibración de m-2, corregida para que la tasa de BAJA+2 sea la promedio de todos
    los meses conocidos y no solo la de m-2.
Nota: 201908 es el mes con que la búsqueda eligió los hiperparámetros, y de donde salió el 2,5%, así que ahí los
resultados son optimistas. 201909 y 201910 son comparaciones limpias.
Con --meses se eligen otros meses. En 201906 y 201907 el modelo entrena con 201901 y 201902, que no tienen
todos los lags porque falta 2018, y los meses conocidos anteriores a 201901 se saltean (sin ellos no hay
variante varios_meses).
El modelo se elige con --modelo (por defecto, ponderado) entre los de config.yaml. Si tiene
sacar_features_vacias, entrena sin las features vacías del mes, como correr_mes.py; si tiene
excluir_meses_con_criticas_anuladas, saltea los meses con variables críticas anuladas, como entrenar().
Entrena con las funciones del pipeline (los modelos quedan en modelos/<modelo>/<mes>/ y en el registro),
pero no escribe en output/ ni en datos/. Guarda experimentos/resultados/backtest_2019_<modelo>_<meses>.csv,
con los meses en el nombre para no pisar los resultados de corridas anteriores.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.calibracion import calibrar, corregir_nivel
from pipeline.scoring import aplicar, cargar_modelos, leer_clase, tasa_promedio
from pipeline.entrenamiento import entrenar, leer_config, mes_de_periodo, opciones_de_features
from pipeline.features import calcular_features, features_vacias, periodo
from pipeline.ganancia import COSTO_ESTIMULO, GANANCIA_ACIERTO, ganancia_suavizada
from pipeline.validacion_datos import CARPETA_HISTORIA

MESES_PRUEBA = [201908, 201909, 201910]
MESES_ATRAS_EXTRA = [6, 7]   # meses conocidos anteriores a la ventana de entrenamiento (m-5 a m-3)
UMBRAL = 0.025
PROPORCION = 0.025
CLIENTES_POR_GRUPO = 2000
CARPETA_RESULTADOS = Path("experimentos/resultados")


def atras(mes, meses):
    return mes_de_periodo(periodo(mes) - meses)


def con_clase(modelos, features, mes):
    """Score del mes y si cada cliente fue BAJA+2."""
    tabla = aplicar(modelos, features[features["foto_mes"] == mes]).merge(leer_clase(mes), on="numero_de_cliente")
    return tabla.assign(baja2=tabla["clase_ternaria"] == "BAJA+2")


def ganancia(tabla, envios):
    """Ganancia real de enviar a los `envios` clientes de mayor score."""
    elegidos = tabla.sort_values(["score", "numero_de_cliente"], ascending=[False, True]).head(envios)
    aciertos = int(elegidos["baja2"].sum())
    return aciertos * GANANCIA_ACIERTO - (envios - aciertos) * COSTO_ESTIMULO


def probar_mes(mes, config, modelo):
    clientes_por_grupo = CLIENTES_POR_GRUPO
    conocidos = [atras(mes, 2)] + [atras(mes, meses) for meses in MESES_ATRAS_EXTRA]
    # Para 201906 y 201907, m-6 y m-7 caen antes de 201901: se saltean
    conocidos = [m for m in conocidos if (CARPETA_HISTORIA / f"{m}.parquet").exists()]
    features = calcular_features([mes] + conocidos, **opciones_de_features(config["modelos"][modelo]))
    sacar = features_vacias(features, mes) if config["modelos"][modelo].get("sacar_features_vacias") else []
    entrenar(mes, modelo, config, sacar)
    modelos = cargar_modelos(mes, modelo)

    del_mes = con_clase(modelos, features, mes)
    del_m2 = con_clase(modelos, features, conocidos[0])
    varios = pd.concat([del_m2] + [con_clase(modelos, features, m) for m in conocidos[1:]])
    tasa_larga = tasa_promedio(conocidos[0])

    envios = {"proporcion_fija": round(PROPORCION * len(del_mes))}
    _, envios_m2 = ganancia_suavizada(del_m2["score"].to_numpy(), del_m2["baja2"].to_numpy())
    envios["optimo_m2"] = round(envios_m2 / len(del_m2) * len(del_mes))
    variantes = [("solo_m2", del_m2), ("nivel_largo", del_m2)]
    if len(conocidos) > 1:
        variantes.append(("varios_meses", varios))
    for variante, base in variantes:
        traducciones = calibrar(base["score"].to_numpy(), base["baja2"].to_numpy(), clientes_por_grupo)
        for metodo, traducir in traducciones.items():
            probabilidad = traducir(del_mes["score"].to_numpy())
            if variante == "nivel_largo":
                probabilidad = corregir_nivel(probabilidad, base["baja2"].mean(), tasa_larga)
            envios[f"umbral_{metodo}_{variante}"] = int((probabilidad >= UMBRAL).sum())

    filas = [{"mes": mes, "estrategia": e, "envios": n, "ganancia": ganancia(del_mes, n)} for e, n in envios.items()]
    maximo, envios_maximo = ganancia_suavizada(del_mes["score"].to_numpy(), del_mes["baja2"].to_numpy())
    filas.append({"mes": mes, "estrategia": "maximo_de_la_curva", "envios": envios_maximo, "ganancia": maximo})
    print(f"{mes}: {int(del_mes['baja2'].sum())} BAJA+2; m-2 con tasa {del_m2['baja2'].mean():.4f}, "
          f"promedio largo {tasa_larga:.4f}, {len(sacar)} features sacadas", flush=True)
    return filas


def main():
    config = leer_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", choices=list(config["modelos"]), default="ponderado")
    parser.add_argument("--meses", nargs="+", type=int, default=MESES_PRUEBA)
    args = parser.parse_args()
    modelo = args.modelo
    meses = "-".join(str(m) for m in args.meses)
    resultado = CARPETA_RESULTADOS / f"backtest_2019_{modelo}_{meses}.csv"

    resultados = pd.DataFrame([fila for mes in args.meses for fila in probar_mes(mes, config, modelo)])
    resultado.parent.mkdir(parents=True, exist_ok=True)
    resultados.to_csv(resultado, index=False)
    print(f"\nModelo {modelo}")

    tabla = resultados.pivot(index="estrategia", columns="mes", values="ganancia") / 1e6
    tabla["total"] = tabla.sum(axis=1)
    limpios = [m for m in (201909, 201910) if m in tabla.columns]
    tabla["total_201909_201910"] = tabla[limpios].sum(axis=1)
    print("\nGanancia (millones):")
    orden = "total_201909_201910" if limpios else "total"
    print(tabla.sort_values(orden, ascending=False).round(1).to_string())
    print("\nEnvíos:")
    print(resultados.pivot(index="estrategia", columns="mes", values="envios").to_string())


if __name__ == "__main__":
    main()
