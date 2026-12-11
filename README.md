# Pipeline de bajas de clientes

Trabajo final de Data Mining en Economía y Finanzas (UBA, 2026).

Cada mes, el pipeline recibe los datos de los clientes, estima quiénes se van a dar de baja dentro de dos meses (BAJA+2), decide a quiénes conviene contactar con un estímulo de retención y actualiza un dashboard de seguimiento. 

## Procesar un mes

    cd ~/Pipeline-DMEyF-2026
    python correr_mes.py input/202007.csv

Al terminar quedan:
- `output/churn_<yyyymm>.csv`: la recomendación de la estrategia principal, con `numero_de_cliente`, `probabilidad`, `enviar` (1 o 0) y `rentabilidad_anual` (lo que el banco ganó con el cliente en el último año; vacío si la variable llegó rota).
- `reportes/dashboard.html`: el dashboard, que se abre con cualquier navegador y funciona sin conexión.
- `reportes/metricas.csv`: la tabla histórica de la que sale el dashboard.

Cada archivo se procesa una sola vez y en orden: para procesar un mes tiene que estar procesado el anterior. Si una etapa falla, el pipeline frena, dice cuál falló y el mes no se registra como procesado, así que se puede volver a correr el mismo comando después de resolverlo. Todo el proceso debería tardar menos de 15 minutos. Si tarda más, el log y el dashboard lo avisan.

**Si el archivo parece incompleto.** La validación frena el procesamiento del mes si sigue una parte demasiado chica de los clientes activos del mes anterior, o si los que no siguen se concentran en un mismo tramo de clientes. Después de revisar el archivo, se puede procesar igual dejando escrito el motivo. El mes queda anotado como forzado en `datos/meses_forzados.csv`, en el log y en el dashboard. Sin `--forzar`, el control sigue frenando el procesamiento del mes. 

**Si falla el dashboard.** El mes se procesa igual. Para rearmar el dashboard tras detectar por qué falló: `python -m pipeline.dashboard`.

## Pasos del pipeline

 Etapa | Script | Qué hace |
|---|---|---|
| Ingesta | `pipeline/ingesta.py` | Valida el nombre, el mes y la cantidad de clientes del archivo. Luego guarda una copia. |
| Validación | `pipeline/validacion_datos.py` | Convierte en `NULL` los ceros anómalos, trata como anuladas las variables faltantes, detiene el proceso si el archivo parece incompleto y alerta sobre cambios en las distribuciones contra el mes anterior mediante PSI. Los umbrales están definidos en `docs/umbrales.md`. |
| Clases | `pipeline/target.py` | Recalcula las etiquetas BAJA+1, BAJA+2 y BAJA+3 a partir del nuevo mes. |
| Features | `pipeline/features.py` | Calcula valores actuales, *lags*, *deltas*, cambios relativos de 1 y 2 meses, tendencias de 4 meses, sumas de las tarjetas y el historial de 6 meses de 22 variables. |
| Entrenamiento | `pipeline/entrenamiento.py` | Reentrena cada modelo con su ventana de tres meses. |
| Scoring | `pipeline/scoring.py`, `pipeline/calibracion.py` | Calcula los scores de los clientes y los transforma en probabilidades calibradas. |
| Segunda etapa | `pipeline/segunda_etapa.py` | Reordena la franja de clientes con mayor incertidumbre del ranking de un modelo, como estrategia en prueba. |
| Decisión | `pipeline/decision.py` | Determina qué clientes se seleccionan en cada estrategia y genera la salida de la principal. |
| Desempeño | `pipeline/desempeno.py`, `pipeline/ganancia.py` | Evalúa las estrategias en el mes de hace dos meses, cuyas bajas ya se conocen, y calcula sus ganancias. |
| Reporte | `pipeline/reporte.py`, `pipeline/dashboard.py` | Actualiza la tabla histórica de métricas y genera el dashboard. |
| Drift | `pipeline/drift.py` | Mide el PSI de cada variable del mes contra los meses con que se entrenó el modelo principal. Solo informa: no cambia ninguna decisión. |

`correr_mes.py` corre las etapas en orden y mide el tiempo de cada una. El drift contra el entrenamiento se puede medir aparte para meses ya procesados: `python -m pipeline.drift 202001 202002`.

## Modelos y estrategias

Todo está en `config.yaml`.

| Estrategia | Rol | Modelo |
|---|---|---|
| `ponderado_proporcion` | Principal: su recomendación es la que se entrega | LightGBM con BAJA+2 como positivo y BAJA+1 y BAJA+3 con pesos buscados por Optuna; entrena con m−5 a m−3; historia curada; 20 semillas |
| `sin_baja3_reciente_proporcion` | Competidor | LightGBM con BAJA+2 y BAJA+1 con peso; entrena con m−4 a m−2; 20 semillas |
| `ponderado_reordenado_proporcion` | En prueba | El principal con su franja dudosa (del 1,5% al 5% de la cartera) reordenada por la segunda etapa |
| `sin_baja3_reciente_reordenado_proporcion` | En prueba | Lo mismo sobre el competidor |

Todas contactan al 2,5% de los clientes de mayor score, el corte que ganó el backtest de 2019. Un competidor pasa a ser elmodelo principal si gana en al menos 3 de los últimos 4 meses medidos y, en el acumulado de esos meses, por más de 6 M (el ruido medido en 2019 entre modelos equivalentes). El cambio lo decide una persona, en `config.yaml`.

**Meses con datos rotos.** Cada modelo se entrena sin las features que llegan vacías para todos los clientes del mes a puntuar, y un mes con alguna de las `variables_criticas` de `config.yaml` anulada no entra a la ventana de entrenamiento (se usa uno anterior).

## Instalar en una VM nueva

La VM usa la imagen del curso, con Python 3.14 en `/home/ds/.venv`.

    source /home/ds/.venv/bin/activate
    git clone https://github.com/FSteeb1/Pipeline-DMEyF-2026.git ~/Pipeline-DMEyF-2026
    cd ~/Pipeline-DMEyF-2026
    pip install -r requirements.txt

Después, una de dos:
- **Restaurar el respaldo** del bucket, que trae la historia, los modelos y los reportes hasta el último mes procesado:
      tar xzf ~/buckets/b1/respaldo_<fecha>.tar.gz
- **Empezar de cero:** carga inicial con 2019 y, si hacen falta, los archivos de prueba de 2020:
      python carga_inicial.py --crudo ~/buckets/b1/datasets/competencia_02_crudo.csv.gz --desde 201901 --hasta 201912
      python -m experimentos.generar_archivos_de_prueba --crudo ~/buckets/b1/datasets/competencia_02_crudo.csv.gz --meses 202001 202002 202003 202004 202005 202006
  Las segundas etapas necesitan además los scores fuera de muestra del principal y del competidor de m−3 y m−2 para los primeros meses (`datos/scores_fuera_de_muestra/<modelo>/`), que deja `experimentos/franja_dudosa.py --modelo <modelo> --meses ...`. Sin ellos no frenan: avisan y quedan iguales a su modelo base hasta que el pipeline guarda sus propios scores.
  
## Carpetas

| Carpeta | Contenido |
|---|---|
| `pipeline/` | Scripts del pipeline mensual: una etapa por archivo. |
| `experimentos/` | Búsqueda de hiperparámetros, backtests, diagnósticos y pruebas descartadas, junto con sus resultados. |
| `docs/` | Documentación y criterios de validación. |
| `input/` | Archivo del mes, con formato `yyyymm.csv`. |
| `output/` | Recomendación del mes, en formato `churn_yyyymm.csv`. |
| `datos/` | Copias de los archivos, historia validada, calidad, clases, predicciones, decisiones, meses procesados, meses forzados y, en `datos/features/`, las features de cada mes ya calculadas. |
| `modelos/` | Modelos entrenados por mes y `registro.csv`, con los meses y parámetros de entrenamiento de cada modelo. |
| `reportes/` | Tabla histórica de métricas, curvas de ganancia y dashboard. |

## Features guardadas

Las features de cada mes se calculan una vez y se guardan en `datos/features/<opciones>/<mes>.parquet`. Junto a cada mes queda una huella de todo lo que las define (el código de `pipeline/features.py`, el esquema, la lista de `historia_curada`, las opciones del modelo y los archivos de historia de ese mes y los anteriores): si algo cambia, el mes se recalcula solo. Si leer o guardar falla, se calculan como siempre y el mes sigue. Para prearmar meses: `python -m pipeline.features --guardar <yyyymm> ...`.

## Reproducibilidad

Las semillas están en `pipeline/semillas.py` y las versiones de las librerías, en `requirements.txt`. Los hiperparámetros de cada modelo salen de `experimentos/resultados/optimizacion_<modelo>.json`, y la evidencia que respalda las decisiones sale de los backtests de la misma carpeta.
