import argparse
import time
from pathlib import Path

import joblib

from caracteristicas_f import COLUNAS_EXTRAIDAS, Caracteristicas
from common_f import caminho, carregar_config
from modelos_f import MODELOS, calibrar_limiar, extrair_com_cache, montar_modelo, selecionar_humanos


def principal():
    config = carregar_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--humanos", default=str(caminho(config, "humanos")))
    parser.add_argument("--saida", default=str(caminho(config, "tabelas")),
                        help="pasta do cache de características")
    parser.add_argument("--modelos", default=str(caminho(config, "modelos")))
    parser.add_argument("--recalcular", action="store_true", help="refaz a extração em vez de usar o cache CSV")
    args = parser.parse_args()

    inicio = time.time()
    extrator = Caracteristicas.de_config(config)

    print("Extraindo características dos humanos...")
    H = selecionar_humanos(
        extrair_com_cache(Path(args.humanos), Path(args.saida) / "caracteristicas_humanos.csv",
                          extrator, args.recalcular), config)
    X = H[COLUNAS_EXTRAIDAS]
    print(f"Humanos: {len(H)} sessões")

    destino = Path(args.modelos)
    destino.mkdir(parents=True, exist_ok=True)
    for nome, rotulo in MODELOS.items():
        modelo = montar_modelo(nome, config).fit(X)
        limiar = calibrar_limiar(modelo, X, config["fpr_alvo"])
        joblib.dump({"modelo": modelo, "limiar": limiar}, destino / f"{nome}_f.joblib")
        print(f"  {rotulo}: limiar {limiar:.4f}")

    print(f"\nModelos em {destino} | {time.time() - inicio:.0f} s")


if __name__ == "__main__":
    principal()
