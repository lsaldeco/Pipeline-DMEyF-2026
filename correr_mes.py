"""Procesa un mes de punta a punta: python correr_mes.py input/<yyyymm>.csv [--forzar "<motivo>"]

Etapas: ingesta; validación de datos; clases; features; entrenamiento, scoring y calibración de cada modelo;
segundas etapas que reordenan el score de un modelo; decisión de envíos; desempeño real de m-2, cuyas bajas ya se conocen; métricas; y dashboard. Mide el tiempo de cada etapa.
Si todas las etapas hasta las métricas terminan, anota el mes en datos/meses_procesados.csv; si una falla, frena y
el mes se puede volver a correr. El dashboard va después de anotar el mes: si falla, la salida ya está lista.
Antes de empezar avisa si hay otros procesos usando CPU.
Con --forzar, un mes que la validación frenaría por los clientes (archivo que parece incompleto) sigue igual, y el
control y el motivo quedan en datos/meses_forzados.csv, en el log y en el dashboard. Usarlo solo después de revisar
el archivo.
Antes de guardar las métricas mide el drift contra los meses de entrenamiento del campeón (pipeline/drift.py), que
solo informa: si falla, el mes sigue.
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime

from pipeline.dashboard import armar_dashboard
from pipeline.decision import decidir
from pipeline.drift import medir_drift_contra_entrenamiento
from pipeline.desempeno import estabilidad_del_score, medir
from pipeline.entrenamiento import entrenar, leer_config, opciones_para_modelos
from pipeline.features import features_guardadas, features_vacias
from pipeline.ingesta import MESES_PROCESADOS, ingestar
from pipeline.reporte import agregar_metricas
from pipeline.scoring import mes_conocido, puntuar
from pipeline.segunda_etapa import aplicar_segunda_etapa
from pipeline.target import calcular_clases
from pipeline.validacion_datos import anotar_forzado, validar

LIMITE_SEGUNDOS = 15 * 60
# Carga del último minuto a partir de la cual se avisa: con la VM libre está cerca de 0
CARGA_QUE_AVISA = 1.0


def medir_drift(mes, config):
    """Fila de métricas con cuántas variables tienen drift contra el entrenamiento. Solo informa: si falla, avisa y
    devuelve una lista vacía."""
    try:
        ventana, fuertes = medir_drift_contra_entrenamiento(mes, config)
    except Exception as error:
        print(f"No se pudo medir el drift contra el entrenamiento: {error!r}. Para medirlo: "
              f"python -m pipeline.drift {mes}", flush=True)
        return []
    print(f"Drift contra el entrenamiento ({ventana}): {fuertes} variables con PSI mayor a 0,25", flush=True)
    return [(mes, None, "variables_drift_entrenamiento", fuertes)]


class Cronometro:
    """Corre cada etapa, mide cuánto tarda y, si falla, dice en cuál fue."""

    def __init__(self):
        self.inicio = time.time()
        self.etapas = {}

    def medir(self, etapa, funcion, *args, **opciones):
        print(f"[{etapa}] empieza", flush=True)
        comienzo = time.time()
        try:
            resultado = funcion(*args, **opciones)
        except Exception:
            print(f"[{etapa}] falló: el mes no queda procesado", flush=True)
            raise
        self.etapas[etapa] = round(time.time() - comienzo)
        print(f"[{etapa}] {self.etapas[etapa]} s", flush=True)
        return resultado

    def total(self):
        return round(time.time() - self.inicio)


def avisar_si_hay_carga():
    """Avisa, sin frenar, si antes de empezar ya hay procesos usando CPU: LightGBM se reparte los núcleos con
    ellos y puede tardar mucho más. En Windows no se puede medir y no hace nada."""
    if not hasattr(os, "getloadavg"):
        return
    carga = os.getloadavg()[0]
    if carga > CARGA_QUE_AVISA:
        print(f"ATENCIÓN: antes de empezar, la carga de CPU del último minuto es {carga:.1f}. Revisar con top qué "
              "proceso la usa. El escritorio remoto ya hizo a LightGBM unas 20 veces más lento: "
              "sudo systemctl stop gnome-remote-desktop", flush=True)


def anotar_procesado(mes, sha256, segundos):
    nuevo = not MESES_PROCESADOS.exists()
    with open(MESES_PROCESADOS, "a", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        if nuevo:
            escritor.writerow(["foto_mes", "sha256", "fecha", "segundos"])
        escritor.writerow([mes, sha256, datetime.now().isoformat(timespec="seconds"), segundos])


def correr_mes(ruta_csv, forzar=None):
    avisar_si_hay_carga()
    config = leer_config()
    reloj = Cronometro()

    ingesta = reloj.medir("ingesta", ingestar, ruta_csv)
    mes = ingesta["foto_mes"]
    validacion = reloj.medir("validacion", validar, mes, forzar=forzar)
    forzado = validacion["forzado"]
    if forzado:
        print(f"ATENCIÓN: {mes} se procesa forzado. Control: {forzado['control']}. Motivo: {forzar}", flush=True)
    elif forzar:
        print("--forzar no hizo falta: la validación pasó sin frenar. No queda registrado como forzado", flush=True)
    reloj.medir("clases", calcular_clases)
    # Las features del mes y del mes conocido (m-2), que se usa para calibrar, con las opciones que pidan los modelos
    modelos = sorted({e["modelo"] for e in config["estrategias"].values()})
    features = reloj.medir("features", lambda: features_guardadas([mes, mes_conocido(mes)],
                                                                 **opciones_para_modelos(config, modelos)))
    # Features en NULL para todos los clientes, por una variable anulada o faltante en m, m-1 o m-2.
    # Las del mes se sacan del entrenamiento en los modelos con sacar_features_vacias.
    # Las del mes conocido solo se informan: afectan la calibración, no los envíos.
    vacias = features_vacias(features, mes)
    vacias_conocido = features_vacias(features, mes_conocido(mes))
    # Alarma: variables críticas anuladas en el mes. Un mes así no entra al entrenamiento de los siguientes
    criticas = [v for v in config.get("variables_criticas", []) if v in validacion["anuladas"]]

    predicciones = {}
    for modelo in [m for m in modelos if "segunda_etapa_de" not in config["modelos"][m]]:
        sacar = vacias if config["modelos"][modelo].get("sacar_features_vacias") else []
        reloj.medir(f"entrenamiento_{modelo}", entrenar, mes, modelo, config, sacar)
        predicciones[modelo] = reloj.medir(f"scoring_{modelo}", puntuar, mes, modelo, features)
    # Las segundas etapas van después: reordenan el score de un modelo ya puntuado
    for modelo in [m for m in modelos if "segunda_etapa_de" in config["modelos"][m]]:
        predicciones[modelo] = reloj.medir(f"segunda_etapa_{modelo}", aplicar_segunda_etapa, mes, modelo,
                                           predicciones, features, config)
    decisiones = reloj.medir("decision", decidir, mes, predicciones, config)
    # Cuánto cambió la distribución del score contra el mes anterior: no necesita esperar las bajas
    estabilidad = estabilidad_del_score(mes)
    # Cuando llega m se conocen las bajas de m-2: su desempeño real
    medidas = reloj.medir("desempeno", medir, mes_conocido(mes))

    total = reloj.total()
    envios = decisiones.groupby("estrategia")["enviar"].sum()
    # Todas las métricas del mes van en una sola llamada: agregar_metricas reemplaza las filas previas de esta
    # corrida y este mes, así que una segunda llamada borraría las de la primera
    agregar_metricas(mes, [(mes, None, f"segundos_{etapa}", s) for etapa, s in reloj.etapas.items()]
                     + [(mes, None, "segundos_total", total),
                        (mes, None, "clientes", ingesta["clientes"]),
                        (mes, None, "variables_anuladas", len(validacion["anuladas"])),
                        (mes, None, "variables_faltantes", len(validacion["faltantes"])),
                        # Proporción de los clientes del mes anterior que siguen; sin dato en el primer mes
                        (mes, None, "permanencia", (validacion["clientes"] or {}).get("permanencia")),
                        (mes, None, "variables_criticas_anuladas", len(criticas)),
                        (mes, None, "variables_con_aviso", len(validacion["avisos"])),
                        (mes, None, "features_vacias", len(vacias)),
                        (mes, None, "features_vacias_mes_conocido", len(vacias_conocido)),
                        (mes, None, "forzado", int(bool(forzado)))]
                     + [(mes, estrategia, "envios", int(n)) for estrategia, n in envios.items()]
                     + estabilidad + medidas + medir_drift(mes, config))
    # El mes se anota antes del dashboard: si el dashboard falla, la salida ya está lista y no hay que reprocesar
    anotar_procesado(mes, ingesta["sha256"], total)
    if forzado:
        anotar_forzado(mes, forzado["control"], forzar)
    try:
        armar_dashboard()
    except Exception as error:
        print(f"\nEl mes quedó procesado y output/churn_{mes}.csv está listo, pero el dashboard falló: {error!r}. "
              "Para rearmarlo: python -m pipeline.dashboard", flush=True)
    total = reloj.total()

    print(f"\n{mes} procesado en {total} s. Anuladas: {validacion['anuladas'] or 'ninguna'}. "
          f"Faltantes, incluidas en las anuladas: {validacion['faltantes'] or 'ninguna'}. "
          f"Columnas que sobran, no se usan: {validacion['columnas_que_sobran'] or 'ninguna'}. "
          f"Avisos: {validacion['avisos'] or 'ninguno'}", flush=True)
    if criticas:
        print(f"ATENCIÓN: {mes} trae variables críticas anuladas: {criticas}. "
              "No va a entrar al entrenamiento de los meses siguientes", flush=True)
    if vacias:
        print(f"{len(vacias)} features vienen vacías en {mes}", flush=True)
    if vacias_conocido:
        print(f"ATENCIÓN: la probabilidad se calibró con {mes_conocido(mes)}, que tiene {len(vacias_conocido)} "
              "features vacías. Los envíos no cambian: salen del score", flush=True)
    if total > LIMITE_SEGUNDOS:
        print(f"ATENCIÓN: pasó el límite de {LIMITE_SEGUNDOS // 60} minutos", flush=True)


if __name__ == "__main__":
    lector = argparse.ArgumentParser(description="Procesa un mes de punta a punta")
    lector.add_argument("archivo", help="input/<yyyymm>.csv")
    lector.add_argument("--forzar", metavar="MOTIVO",
                        help="sigue aunque la validación frene por los clientes; el motivo queda registrado")
    argumentos = lector.parse_args()
    if argumentos.forzar is not None and not argumentos.forzar.strip():
        sys.exit("--forzar necesita un motivo")
    correr_mes(argumentos.archivo, argumentos.forzar)
