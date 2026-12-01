from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from common_f import caminho, carregar_config

ROTULOS = {"svm": "SVM de Uma Classe", "floresta": "Floresta de Isolação"}
CORES = {"svm": "#800020", "floresta": "#C8B08A"}
FORMAS = {"linear": "Linear", "quadratica": "Quadrática", "exponencial": "Exponencial"}
PERFIS = {"constante": "Perfil constante", "crescente": "Perfil crescente", "gaussiano": "Perfil gaussiano"}


def principal():
    config = carregar_config()
    F = pd.read_csv(caminho(config, "tabelas") / "deteccao_familias.csv")

    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    largura, posicoes, rotulos_x, centros = 0.38, [], [], []
    x = 0.0
    for perfil in PERFIS:
        inicio = x
        for forma in FORMAS:
            for k, nome in enumerate(ROTULOS):
                linha = F[(F["perfil"] == perfil) & (F["forma"] == forma) & (F["modelo"] == nome)].iloc[0]
                ax.bar(x + (k - 0.5) * largura, linha["tpr_mean"], largura, yerr=linha["tpr_std"],
                       color=CORES[nome], error_kw={"lw": 0.9, "capsize": 2.5},
                       label=ROTULOS[nome] if not posicoes and forma == "linear" else None)
                ax.text(x + (k - 0.5) * largura, linha["tpr_mean"] + linha["tpr_std"] + 0.015,
                        f"{100 * linha['tpr_mean']:.0f}", ha="center", va="bottom", fontsize=7)
            posicoes.append(x)
            rotulos_x.append(FORMAS[forma])
            x += 1.0
        centros.append(((inicio + x - 1.0) / 2, PERFIS[perfil]))
        x += 0.5

    ax.set_xticks(posicoes)
    ax.set_xticklabels(rotulos_x, fontsize=8)
    for centro, texto in centros:
        ax.text(centro, -0.16, texto, ha="center", va="top", fontsize=9, transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylabel("taxa de verdadeiros positivos (TPR)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9, frameon=False)
    fig.tight_layout()

    destino = caminho(config, "figuras") / "deteccao_familias"
    Path(destino).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino.with_suffix(".pdf"))
    fig.savefig(destino.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"Figura: {destino}.pdf / .png")


if __name__ == "__main__":
    principal()
