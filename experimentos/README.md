# Pruebas y diagnósticos

Todo lo que se probó para armar el pipeline, incluido lo que se descartó. Los scripts de esta carpeta no son parte del procesamiento mensual: leen los datos de `datos/` y guardan sus resultados en `resultados/`.

## Cómo se compara

- **Meses de prueba:** 201909 y 201910. Las decisiones se tomaron solo con 2019. Algunas pruebas suman 201906, 201907 o 201908 (está aclarado en cada caso).
- **Ganancia:** la de contactar al 2,5% de los clientes de mayor score (la regla de envíos del pipeline), en millones, sumando los dos meses.
- **Criterio preestablecido:** un cambio se adopta si gana más de 6 M en la suma, que es el ruido medido en 2019 entre modelos equivalentes, y si el mes sigue entrando en 15 minutos. Las reglas que protegen contra datos rotos se adoptan si no pierden más de 6 o 7 M, porque 2019 no tiene roturas del tamaño de las de 2020.
- **Modelos de prueba:** los que siguen en `config.yaml` están fuera de las estrategias, así que no se entrenan en el mes. Se corren con `python -m experimentos.backtest --modelo <modelo> --meses 201909 201910`. Los que se adoptaron o se borraron ya no están en `config.yaml`, pero su resultado queda en `resultados/`.

## Regla de envíos

| Prueba | Resultado | Decisión | Archivos |
|---|---|---|---|
| Umbral 0,025 sobre la probabilidad calibrada con grupos, isotónica o Platt; corte óptimo de m−2; proporción fija del 2,5% | Proporción fija 541,0 M; Platt con nivel largo 537,0; Platt solo m−2 533,2; grupos e isotónica 510–514 | Proporción fija del 2,5% | `backtest.py`; `backtest_2019_ponderado.csv`, `backtest_2019_sin_baja3.csv` |
| Calibración de la probabilidad (Brier en 201909 y 201910) | La media igualada a la tasa larga de bajas y la predicción guardada de m−2 no son peores en ninguno de los dos meses, con ningún modelo; las diferencias rondan el 1% del Brier | Adoptadas. No cambian los envíos, solo la columna `probabilidad` | `calibracion_2019.py`; `calibracion_2019_ponderado.csv`, `calibracion_2019_sin_baja3.csv` |

## Ventana de entrenamiento y meses rotos

| Prueba | Resultado | Decisión | Archivos |
|---|---|---|---|
| Saltear los meses con más de 5 variables anuladas (`ponderado_sin_meses_rotos`) | +9,9 M (+2,2 y +7,7) | Adoptada la idea, con otra regla: un mes no entra si se anuló alguna variable crítica (lista fija en `config.yaml`), por principio. Esa regla no actúa en 201909 ni en 201910, así que este resultado no la mide | `backtest_2019_ponderado_sin_meses_rotos_201909-201910.csv` |
| Entrenar sin las features vacías en el mes a puntuar (`ponderado_sin_vacias`, en 201906, 201907 y 201910) | +1,1 M (+1,1, −6,6 y +6,6); criterio: no perder más de 7 M | Adoptada | `backtest_2019_ponderado_sin_vacias_201906-201907-201910.csv`; base: `backtest_2019_ponderado_201906-201907-201909-201910.csv` |
| Ventana de 5 meses (`ponderado_5_meses`) | +3,3 M; de 100 a 150 s más por mes | Descartada | `backtest_2019_ponderado_5_meses_201908-201909-201910.csv` |
| Ventanas de 4 y 6 meses, 5 meses salteando los rotos y 6 meses con peso por mes | −1,1, +1,1, −1,1 y −2,2 M; las largas tardan de 480 a 620 s en entrenar | Descartadas: la ventana no mueve la ganancia. Queda la de 3 meses | `backtest_2019_ponderado_{4_meses,6_meses,5_meses_sin_rotos,6_meses_pesos}_201909-201910.csv` |

## Variables

| Prueba | Resultado | Decisión | Archivos |
|---|---|---|---|
| Historia curada de las 22 variables más importantes: razones contra el promedio de 3 meses y el máximo de 4, máximo y rango de 6 meses (`ponderado_historia`) | +7,7 M (gana los dos meses) | Adoptada en el modelo principal | `backtest_2019_ponderado_historia_201909-201910.csv` |
| Historia curada de todas las variables (`ponderado_historia_completa`) | +1,1 M; entrenar tarda de 577 a 653 s contra 323 a 368 s | Descartada: no entra en el tiempo del mes | `backtest_2019_ponderado_historia_completa_201909-201910.csv` |
| Comportamiento contra el propio pasado: productos sin tener y cerrados, dinero que entra y sale, meses desde el máximo (`ponderado_comportamiento`) | +5,5 M | Descartada, debajo del margen de 6 M | `backtest_2019_ponderado_comportamiento_201909-201910.csv` |
| Lo mismo en el competidor (`sin_baja3_reciente_comportamiento`) | −11,0 M | Descartada | `backtest_2019_sin_baja3_reciente_comportamiento_201909-201910.csv` |
| Sacar la historia del resumen de tarjeta (derivadas de `Visa_*` y `Master_*`): primero se midió su drift | Las derivadas de los montos casi no se mueven; el cambio fuerte está en las de cuatro fechas (`fechaalta` y `Fvencimiento` de Visa y Master), que dependen del calendario y no del cliente | Se sacaron solo las 20 derivadas de esas fechas, por principio y sin backtest | `drift_resumen_tarjeta.py`; `drift_resumen_tarjeta.csv` |

## Hilos

| Prueba | Resultado | Decisión | Archivos |
|---|---|---|---|
| Entrenar el principal para 201910 con 4, 7 y 8 hilos (3-dic, VM de 8 vCPU) | 80 a 82 s con los tres | `hilos: 8` en todos los modelos, para que el valor quede escrito y el resultado no dependa de la máquina | Sin archivo: se midió a mano |

## Clases y pesos

| Prueba | Resultado | Decisión | Archivos |
|---|---|---|---|
| Competidor sin BAJA+3, con ventana m−4 a m−2 y `max_bin` 255 (`sin_baja3_reciente`) contra `sin_baja3` | 542,1 contra 543,2 M | Pasa a ser el competidor: empata y se diferencia más del principal | `optimizar.py`; `optimizacion_sin_baja3_reciente*`; `backtest_2019_sin_baja3_201908-201909-201910.csv`, `backtest_2019_sin_baja3_reciente_201908-201909-201910.csv` |
| Sacar de la muestra los CONTINUA más parecidos a una baja (`sin_baja3_reciente_limpio`) | −3,3 M | Descartada | `backtest_2019_sin_baja3_reciente_limpio_201908-201909-201910.csv` |
| Solo BAJA+2 como positivo, con búsqueda propia (`solo_baja2`) | 522,3 M, 28,6 M debajo del competidor; 3 semillas tardan de 287 a 360 s | Descartada | `optimizacion_solo_baja2*`; `backtest_2019_solo_baja2_201908-201909-201910.csv` |
| Solo BAJA+2 sacando del entrenamiento BAJA+1 (`solo_baja2_sin_baja1`) o BAJA+1 y BAJA+3 (`solo_baja2_sin_otras_bajas`) | 535,5 y 541,0 M, contra 550,9 del competidor | Descartadas | `backtest_2019_solo_baja2_sin_baja1_201908-201909-201910.csv`, `backtest_2019_solo_baja2_sin_otras_bajas_201908-201909-201910.csv` |
| La segunda, con búsqueda propia | 549,8 M con 3 semillas; de 132 a 174 s por mes | Empata con el competidor y tarda más: sigue el competidor | `optimizacion_solo_baja2_sin_otras_bajas*` |
| La misma con 10 semillas y el 15% de los CONTINUA en cada árbol (`solo_baja2_sin_otras_bajas_rapido`) | 539,9 M; de 234 a 276 s por mes | Descartada | `backtest_2019_solo_baja2_sin_otras_bajas_rapido_201908-201909-201910.csv` |

## Semillas

| Prueba | Resultado | Decisión | Archivos |
|---|---|---|---|
| 5 semillas, cada una con su propia muestra de CONTINUA (`ponderado_5_semillas`), contra 1 | 556,4 contra 547,6 M (+8,8) | Adoptada. Después se pasó a 10 semillas: 550,9 M, dentro del ruido | `backtest_2019_ponderado_5_semillas_201909-201910.csv`, `backtest_2019_ponderado_201909-201910.csv` |
| 20 semillas en el principal, el competidor y sus segundas etapas, contra 10 (202001–202004, solo para mirar) | Ganancia dentro del ruido (principal +4,4 M, competidor −1,1 M); AUC igual; de 10 a 20 cambian de 60 a 100 envíos por mes. 202005 en 801 s en una VM de 12 vCPU con Ice Lake | Adoptada por estabilidad y porque entra en el tiempo | Sin archivo: comparación de `reportes/metricas.csv` |

## Segunda etapa

Un segundo modelo, entrenado con los scores fuera de muestra del primero, reordena la franja dudosa del ranking.

| Prueba | Resultado | Decisión | Archivos |
|---|---|---|---|
| Dónde está la franja dudosa (201906 a 201910) | La tasa de bajas cae debajo del 5% cerca del 2% de la cartera y queda en 2–4% hasta el 4,5–5% | Franja del 1,5% al 5% | `franja_dudosa.py`; `franja_dudosa_2019.csv`, `franja_dudosa_ponderado.csv`, `franja_dudosa_sin_baja3_reciente.csv` |
| Segunda etapa sobre el principal | Primera corrida −6,6 M, con variables que distinguían meses; corregida, −3,3 M | Queda como estrategia en prueba en 2020, sin reemplazar a nadie | `segunda_etapa_backtest.py`; `segunda_etapa_2019.csv`, `segunda_etapa_variables.json` |
| Segunda etapa sobre el competidor | +1,1 M | Queda como estrategia en prueba en 2020 | `segunda_etapa_2019_sin_baja3_reciente.csv`, `segunda_etapa_variables_sin_baja3_reciente.json` |
| Segunda etapa entrenada con todos los meses con score guardado (hasta 8), en lugar de m−3 y m−2 (202003 y 202004, solo para mirar) | Contra el modelo base: principal reordenado +3,3 M con dos meses y −1,1 M con todos; competidor reordenado −2,2 M y +2,2 M. Diferencias para lados opuestos, dentro del ruido | Descartada: sigue con m−3 y m−2 | `segunda_etapa_mas_meses.py` |

## Ensambles

| Prueba | Resultado | Decisión | Archivos |
|---|---|---|---|
| Diversidad de 13 modelos de prueba: correlación de scores, coincidencia de envíos y ensamble de cada par (78 pares) | Coinciden entre el 77% y el 97% de los envíos. Con el principal, el mejor par suma +5,5 M | Ninguno se adopta | `diversidad.py`; `diversidad_201909_201910_13_modelos.csv` |
| Ensamble del principal y el competidor (promedio de puestos) | En 2019 coinciden en el 83–84% de los envíos y el ensamble gana +4,4 M contra el principal (0 en 201909, +4,4 en 201910). En el ensayo de 201911 a 202004, −7,7 M contra el principal y +23,1 M contra el competidor | Estuvo en el pipeline como estrategia en prueba y se sacó: no reemplaza a ninguno | `ensamble_principal_y_competidor.py`; `diversidad_201909_201910.csv` (2019, junto con el competidor con comportamiento), `ensamble_principal_y_competidor.csv` (ensayo) |

## Tiempo del mes

| Prueba | Resultado | Decisión | Archivos |
|---|---|---|---|
| Guardar las features de cada mes y reusarlas en lugar de recalcularlas, con una huella que recalcula el mes si cambia el código, el esquema, la historia curada, las opciones o la historia | 202005: de 801 a 670 s la segunda vez. Corrida completa 201911–202006 en Ice Lake: de 529 a 636 s por mes. Envíos idénticos en los 8 meses, y también en una segunda corrida completa en otra VM. Unos 230 MB por mes | Adoptada (`cd9f8a5`) | Sin archivo: tiempos de `reportes/metricas.csv` |

## Búsqueda de hiperparámetros

`optimizar.py` busca con Optuna, midiendo en 201908. `optimizacion_<modelo>.json` tiene la prueba elegida y `optimizacion_<modelo>_pruebas.csv`, todas las pruebas. Las de `ponderado`, `sin_baja3_reciente`, `solo_baja2` y `solo_baja2_sin_otras_bajas` están arriba; la de `sin_baja3` corresponde al competidor anterior.

## Otros scripts

- `generar_archivos_de_prueba.py`: arma los archivos mensuales de 2020 sin clase, como los que entrega la cátedra.
- `perfiles_2019.py`: revisa si los perfiles de clientes del video a Miranda Wintour (datos de 2021) aparecen igual en los BAJA+2 de 2019.
- `simular_columnas.py`: arma meses de prueba con columnas de menos o de más, para ensayar cómo responde el pipeline.
