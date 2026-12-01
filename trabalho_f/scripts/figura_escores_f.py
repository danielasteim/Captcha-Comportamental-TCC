import importlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common_f import caminho, carregar_config
from modelos_f import MODELOS, selecionar_humanos

avaliacao = importlib.import_module("04_avaliar_f")

COR_HUMANO, COR_BOT = "#222222", "#800020"
RELATIVO = "--relativo" in sys.argv


def principal():
    config = carregar_config()
    tabelas = caminho(config, "tabelas")
    H = selecionar_humanos(pd.read_csv(tabelas / "caracteristicas_humanos.csv", index_col="arquivo"), config)
    B = pd.read_csv(tabelas / "caracteristicas_bots.csv", index_col="arquivo")
    nivel = config.get("nivel_principal")
    if nivel:
        B = B[avaliacao.nivel_dos_bots(B) == nivel]
    print(f"Humanos: {len(H)} | bots {nivel or ''}: {len(B)}")

    _, escores = avaliacao.avaliar(H, B, config, guardar_escores=True)

    pasta = caminho(config, "figuras")
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, rotulo in MODELOS.items():
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        if RELATIVO:
            humanos = np.concatenate([p[nome]["fh"] - p[nome]["limiar"] for p in escores])
            bots = np.concatenate([p[nome]["fb"] - p[nome]["limiar"] for p in escores])
            limiar, rejeita_esquerda = 0.0, True
            eixo_x = "pontuação de decisão − limiar"
        elif nome == "floresta":
            humanos = np.concatenate([0.5 - p[nome]["fh"] for p in escores])
            bots = np.concatenate([0.5 - p[nome]["fb"] for p in escores])
            limiares = np.array([0.5 - p[nome]["limiar"] for p in escores])
            limiar, rejeita_esquerda = limiares.mean(), False
            eixo_x = "pontuação de anomalia s(x)"
        else:
            humanos = np.concatenate([p[nome]["fh"] for p in escores])
            bots = np.concatenate([p[nome]["fb"] for p in escores])
            limiares = np.array([p[nome]["limiar"] for p in escores])
            limiar, rejeita_esquerda = limiares.mean(), True
            eixo_x = "função de decisão f(x)"
        if not RELATIVO:
            print(f"{rotulo}: limiar por partição {np.round(limiares, 4)} (média {limiar:.4f})")
        if rejeita_esquerda:
            x_min, x_max = np.percentile(bots, 1), humanos.max()
        else:
            x_min, x_max = humanos.min(), np.percentile(bots, 99)
        caixas = np.linspace(x_min, x_max, 70)
        ax.hist(humanos, bins=caixas, weights=np.full(len(humanos), 1 / len(humanos)), color=COR_HUMANO,
                alpha=0.55, label="Humanas")
        ax.hist(bots, bins=caixas, weights=np.full(len(bots), 1 / len(bots)), color=COR_BOT, alpha=0.60,
                label=f"Automatizadas ({nivel})" if nivel else "Automatizadas")
        ax.axvline(limiar, color="black", lw=1.0, ls="--", label="limiar de decisão")
        ax.set_xlabel(eixo_x, fontsize=9)
        ax.set_ylabel("fração das sessões", fontsize=9)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.10g}".replace(".", ",").replace("-", "−"))
        ax.set_yticks([])
        ax.tick_params(labelsize=8)
        topo = ax.get_ylim()[1]
        esquerda, direita = ("← rejeitada ", " aceita →") if rejeita_esquerda else ("← aceita ", " rejeitada →")
        ax.text(limiar, topo * 0.97, direita, ha="left", va="top", fontsize=8)
        ax.text(limiar, topo * 0.97, esquerda, ha="right", va="top", fontsize=8)
        if RELATIVO:
            print(f"{rotulo}: TPR {np.mean(bots < 0):.3f} | FPR {np.mean(humanos < 0):.3f}")
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))

        destino = pasta / f"distribuicao_escores_{nome}"
        fig.savefig(destino.with_suffix(".pdf"))
        fig.savefig(destino.with_suffix(".png"), dpi=200)
        plt.close(fig)
        print(f"Figura: {destino}.pdf / .png")


if __name__ == "__main__":
    principal()
