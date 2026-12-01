import argparse
import importlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_curve

from common_f import caminho, carregar_config
from modelos_f import selecionar_humanos

avaliacao = importlib.import_module("04_avaliar_f")

ROTULOS = {"svm": "SVM de Uma Classe", "floresta": "Floresta de Isolação"}
CORES = {"svm": "#800020", "floresta": "#C8B08A"}
ESTILOS = {"svm": "-", "floresta": "-"}


def principal():
    config = carregar_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--fpr-max", type=float, default=0.10, help="maior FPR exibida (fração)")
    parser.add_argument("--saida", default=str(caminho(config, "figuras") / "curva_roc"))
    args = parser.parse_args()

    tabelas = caminho(config, "tabelas")
    H = selecionar_humanos(pd.read_csv(tabelas / "caracteristicas_humanos.csv", index_col="arquivo"), config)
    B = pd.read_csv(tabelas / "caracteristicas_bots.csv", index_col="arquivo")
    nivel = config.get("nivel_principal")
    if nivel:
        B = B[avaliacao.nivel_dos_bots(B) == nivel]
    print(f"Humanos: {len(H)} | bots {nivel or ''}: {len(B)}")
    _, escores = avaliacao.avaliar(H, B, config, guardar_escores=True)

    grade = np.linspace(0.0, args.fpr_max, int(round(args.fpr_max * 1000)) + 1)
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    for nome, rotulo in ROTULOS.items():
        tprs, pontos = [], []
        for p in escores:
            fh, fb, limiar = p[nome]["fh"], p[nome]["fb"], p[nome]["limiar"]
            rotulos = np.r_[np.zeros(len(fh)), np.ones(len(fb))]
            fpr, tpr, _ = roc_curve(rotulos, -np.r_[fh, fb])
            tprs.append(np.interp(grade, fpr, tpr))
            pontos.append((np.mean(fh < limiar), np.mean(fb < limiar)))
        tprs = np.array(tprs)
        media, desvio = tprs.mean(axis=0), tprs.std(axis=0, ddof=1)
        ax.fill_between(grade, media - desvio, np.clip(media + desvio, None, 1), color=CORES[nome], alpha=0.22, lw=0)
        ax.plot(grade, media, ESTILOS[nome], color=CORES[nome], lw=2.0, label=rotulo)
        fpr_op, tpr_op = np.mean(pontos, axis=0)
        ax.scatter(fpr_op, tpr_op, s=45, color=CORES[nome], edgecolor="white", linewidth=0.9, zorder=3)
        valores = ", ".join(f"FPR {x:.0%}: {np.interp(x, grade, media):.1%}"
                            for x in (0.01, 0.02, 0.05, 0.10) if x <= args.fpr_max)
        print(f"{rotulo}: ponto de operação FPR {fpr_op:.1%}, TPR {tpr_op:.1%} | {valores}")

    ax.set_xlim(0, args.fpr_max)
    ax.set_ylim(0, 1.005)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("taxa de falsos positivos (FPR)", fontsize=9)
    ax.set_ylabel("taxa de verdadeiros positivos (TPR)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.tight_layout()

    destino = Path(args.saida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino.with_suffix(".pdf"))
    fig.savefig(destino.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"Figura: {destino}.pdf / .png")


if __name__ == "__main__":
    principal()
