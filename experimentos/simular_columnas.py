"""Arma meses de prueba con columnas de menos o de más, para ensayar lo que puede pasar en la clase.

Toma un archivo mensual que ya pasó por el pipeline (por defecto input/202006.csv), le cambia el foto_mes
al mes siguiente (202007) y escribe una variante por escenario en pruebas_columnas/<escenario>/<mes>.csv:

- faltan:     sin mpayroll (variable crítica), sin mcomisiones_mantenimiento (no crítica) y con Master_status
              escrita master_status (un cambio de mayúsculas cuenta como una que falta y otra que sobra).
              Esperado: el mes se procesa; la validación trata las tres como anuladas y avisa la que sobra;
              los modelos entrenan sin esas features; como mpayroll y Master_status son críticas, 202007 no
              va a entrar a la ventana de entrenamiento de los meses siguientes.
- sobran:     con tres columnas de más (clase_ternaria vacía, fecha_proceso y una columna sin nombre útil)
              y las columnas en otro orden. Esperado: el mes se procesa igual que el original; las que sobran
              se informan y no se usan.
- sin_clave:  sin foto_mes. Esperado: la ingesta frena en segundos con "Faltan las columnas ['foto_mes']".

Bajas simuladas: si el mes simulado tuviera exactamente los mismos clientes que el origen, m−2 quedaría sin
ningún BAJA+2 (nadie se fue) y la calibración de Platt frena con "only one class". Por eso se saca al azar,
con semilla fija, una fracción de clientes parecida a la tasa de bajas de 2020 (--bajas, 0,35% por defecto).
Son los mismos clientes en los tres escenarios.

Ojo: si el origen es 202006, el mes simulado arrastra sus 47 variables rotas (7 críticas). Si el crudo trae
202007 de verdad, conviene generarlo con experimentos/generar_archivos_de_prueba.py y pasarlo con --origen
y --bajas 0.

Uso:
    python -m experimentos.simular_columnas
    python -m experimentos.simular_columnas --origen input/202006.csv --mes 202007

Solo usa la biblioteca estándar, así que corre en cualquier entorno.
"""
import argparse
import csv
import random
from pathlib import Path

CARPETA = Path("pruebas_columnas")

QUITAR_EN_FALTAN = ["mpayroll", "mcomisiones_mantenimiento"]
RENOMBRAR_EN_FALTAN = {"Master_status": "master_status"}
AGREGAR_EN_SOBRAN = {"clase_ternaria": "", "fecha_proceso": "2020-08-03", "Unnamed: 0": "0"}


def escenarios(columnas):
    """Para cada escenario: las columnas de salida, cada una como (nombre nuevo, columna de origen o valor fijo)."""
    faltan = [(RENOMBRAR_EN_FALTAN.get(c, c), c) for c in columnas if c not in QUITAR_EN_FALTAN]
    # Las de más van al principio y el resto en orden inverso, para probar también que el orden no importa
    sobran = [(nombre, ("fijo", valor)) for nombre, valor in AGREGAR_EN_SOBRAN.items()]
    sobran += [(c, c) for c in reversed(columnas)]
    sin_clave = [(c, c) for c in columnas if c != "foto_mes"]
    return {"faltan": faltan, "sobran": sobran, "sin_clave": sin_clave}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--origen", type=Path, default=Path("input/202006.csv"))
    parser.add_argument("--mes", default="202007", help="foto_mes que va a tener el mes simulado")
    parser.add_argument("--bajas", type=float, default=0.0035,
                        help="fracción de clientes del origen que no aparecen en el mes simulado")
    args = parser.parse_args()
    sorteo = random.Random(130399)
    if not args.origen.exists():
        raise SystemExit(f"No existe {args.origen}")

    with open(args.origen, newline="", encoding="utf-8") as entrada:
        lector = csv.reader(entrada)
        columnas = next(lector)
        faltan = [c for c in QUITAR_EN_FALTAN + list(RENOMBRAR_EN_FALTAN) + ["foto_mes"] if c not in columnas]
        if faltan:
            raise SystemExit(f"El origen no tiene las columnas {faltan}")
        posicion = {c: i for i, c in enumerate(columnas)}
        planes = escenarios(columnas)

        salidas = {}
        for nombre, plan in planes.items():
            destino = CARPETA / nombre / f"{args.mes}.csv"
            destino.parent.mkdir(parents=True, exist_ok=True)
            archivo = open(destino, "w", newline="", encoding="utf-8")
            escritor = csv.writer(archivo)
            escritor.writerow([nuevo for nuevo, _ in plan])
            salidas[nombre] = (archivo, escritor, destino)

        filas = sacados = 0
        for fila in lector:
            if sorteo.random() < args.bajas:
                sacados += 1
                continue
            fila[posicion["foto_mes"]] = args.mes
            for nombre, plan in planes.items():
                salidas[nombre][1].writerow(
                    [origen[1] if isinstance(origen, tuple) else fila[posicion[origen]] for _, origen in plan])
            filas += 1

    for archivo, _, destino in salidas.values():
        archivo.close()
        print(f"Escrito {destino} ({filas} clientes)")
    print(f"Sacados al azar, para simular bajas: {sacados} clientes ({sacados / (filas + sacados):.2%})")


if __name__ == "__main__":
    main()
