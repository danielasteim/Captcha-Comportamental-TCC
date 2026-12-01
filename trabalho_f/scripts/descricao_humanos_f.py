import json

import numpy as np
import pandas as pd

from caracteristicas_f import CARACTERISTICAS, Caracteristicas
from common_f import caminho, carregar_config
from modelos_f import selecionar_humanos


def basicas(pasta, arquivos, extrator: Caracteristicas) -> pd.DataFrame:
    linhas = []
    for arquivo in arquivos:
        with open(pasta / arquivo, encoding="utf-8") as f:
            d = extrator._preparar(json.load(f))
        P, t, c = d["P"], d["t"], d["c"]
        passos = np.linalg.norm(np.diff(P, axis=0), axis=1)
        D_m, T_m = float(passos.sum()), float(t[-1] - t[0])
        k = extrator._cinematica(d)
        linhas.append({
            "arquivo": arquivo,
            "n_eventos": len(P),
            "amplitude_px": float(np.linalg.norm(c - P[0])),
            "distancia_px": D_m + float(np.linalg.norm(c - P[-1])),
            "tempo_movimento": float(d["tc"] - t[0]),
            "duracao_mov": T_m,
            "velocidade_media": D_m / T_m if T_m > 0 else np.nan,
            "velocidade_pico": float(k["v"].max()) if k else np.nan,
            "intervalo_ms": 1000 * float(np.median(np.diff(t))),
        })
    return pd.DataFrame(linhas).set_index("arquivo")


def principal():
    config = carregar_config()
    tabelas = caminho(config, "tabelas")
    H = selecionar_humanos(pd.read_csv(tabelas / "caracteristicas_humanos.csv", index_col="arquivo"), config)
    extrator = Caracteristicas.de_config(config)

    print(f"Lendo {len(H)} sessões humanas...")
    B = basicas(caminho(config, "humanos"), H.index, extrator)

    b, a = np.polyfit(H["indice_dificuldade"], H["tempo_movimento"], 1)
    previsto = a + b * H["indice_dificuldade"]
    r2 = 1 - ((H["tempo_movimento"] - previsto) ** 2).sum() / ((H["tempo_movimento"] - H["tempo_movimento"].mean()) ** 2).sum()
    H = H.assign(residuo_fitts=H["tempo_movimento"] - previsto)

    dados = B.join(H[CARACTERISTICAS + ["indice_dificuldade"]])
    resumo = dados.agg(["mean", "std", "median"]).T
    for q in (5, 25, 75, 95):
        resumo[f"p{q}"] = dados.quantile(q / 100)
    resumo = resumo.rename(columns={"mean": "media", "std": "desvio", "median": "mediana"})
    resumo = resumo[["media", "desvio", "p5", "p25", "mediana", "p75", "p95"]]
    resumo.index.name = "grandeza"
    resumo.to_csv(tabelas / "descricao_humanos.csv")

    pd.set_option("display.width", 200)
    print(resumo.round(3).to_string())
    print(f"\nLei de Fitts (toda a base): MT = {a:.3f} + {b:.3f}·ID   R² = {r2:.3f}")
    print(f"Sessões com um único submovimento: {(H['n_submovimentos'] == 1).mean():.1%}; "
          f"com dois: {(H['n_submovimentos'] == 2).mean():.1%}; com três ou mais: {(H['n_submovimentos'] >= 3).mean():.1%}")
    print(f"Salvo em {tabelas / 'descricao_humanos.csv'}")


if __name__ == "__main__":
    principal()
