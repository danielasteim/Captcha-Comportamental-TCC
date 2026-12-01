import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common_f import caminho, carregar_config
from gerador_f import trajetoria

FORMAS = {0: "Linear", 1: "Quadrática", 2: "Exponencial"}
PERFIS = {0: "Constante", 1: "Crescente", 2: "Gaussiano"}
PADRAO = {"L": 400.0, "M": 30, "a_quadratica": 0.6, "a_exponencial": 1.0, "b_exponencial": 5.0}
BORDO = "#800020"


def principal():
    config = carregar_config()
    c = {**PADRAO, **config.get("figura_familias", {})}
    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", default=str(caminho(config, "figuras") / "familias_trajetorias"))
    args = parser.parse_args()

    p0, pc = np.array([0.0, 0.0]), np.array([c["L"], 0.0])
    coeficientes = {0: (0.0, 0.0), 1: (c["a_quadratica"], 0.0), 2: (c["a_exponencial"], c["b_exponencial"])}
    curvas = {(f, p): trajetoria(p0, pc, f, p, c["M"], *coeficientes[f]) for f in FORMAS for p in PERFIS}
    y_min = min(k[:, 1].min() for k in curvas.values())
    y_max = max(k[:, 1].max() for k in curvas.values())
    margem = 0.12 * c["L"]

    fig, eixos = plt.subplots(3, 3, figsize=(10, 6.2), sharex=True, sharey=True)
    for perfil in PERFIS:
        for forma in FORMAS:
            ax = eixos[perfil, forma]
            pontos = curvas[(forma, perfil)]
            ax.plot(pontos[:, 0], pontos[:, 1], "-", color=BORDO, lw=0.8, alpha=0.4, zorder=1)
            ax.scatter(pontos[:, 0], pontos[:, 1], s=14, color=BORDO, zorder=2)
            ax.scatter(*pontos[0], s=55, marker="s", color="black", zorder=3)
            ax.scatter(*pontos[-1], s=120, marker="*", color="black", zorder=3)
            ax.set_xlim(-margem, c["L"] + margem)
            ax.set_ylim(y_max + margem, y_min - margem)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            if perfil == 0:
                ax.set_title(f"Forma {FORMAS[forma].lower()}", fontsize=10)
            if forma == 0:
                ax.set_ylabel(f"Perfil {PERFIS[perfil].lower()}\n\ndesvio (px)", fontsize=9)
            if perfil == 2:
                ax.set_xlabel("avanço na direção do alvo (px)", fontsize=9)

    marcas = [plt.Line2D([], [], marker="s", color="black", ls="", ms=7, label="início ($P_1$)"),
              plt.Line2D([], [], marker="*", color="black", ls="", ms=11, label="clique ($P_c$)"),
              plt.Line2D([], [], marker="o", color=BORDO, ls="", ms=5, label="pontos da trajetória")]
    fig.legend(handles=marcas, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    destino = Path(args.saida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino.with_suffix(".pdf"))
    fig.savefig(destino.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"Figura: {destino}.pdf / .png  (L={c['L']:.0f} px, M={c['M']}, "
          f"a_quad={c['a_quadratica']}, a_exp={c['a_exponencial']}, b_exp={c['b_exponencial']})")


if __name__ == "__main__":
    principal()
