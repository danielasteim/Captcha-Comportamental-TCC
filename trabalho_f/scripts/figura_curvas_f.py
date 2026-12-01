import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common_f import caminho, carregar_config
from gerador_f import trajetoria

BORDO, CINZA = "#800020", "#8A8A8A"
P1, PC = np.array([60.0, 330.0]), np.array([390.0, 90.0])
M = 30
FORMAS = {0: ("Linear", 0.0, 0.0), 1: ("Quadrática", 0.6, 0.0), 2: ("Exponencial", 1.0, 5.0)}
PERFIS = {0: "constante", 1: "crescente", 2: "gaussiano"}


def limites(curvas, margem=30):
    todos = np.vstack(curvas + [P1[None, :], PC[None, :]])
    (x0, y0), (x1, y1) = todos.min(axis=0) - margem, todos.max(axis=0) + margem
    return (x0, x1), (y1, y0)


def desenhar(ax, pontos, titulo, lim, vetores=True):
    A = float(np.linalg.norm(PC - P1))
    u = (PC - P1) / A
    v = np.array([-u[1], u[0]])
    ax.plot([P1[0], PC[0]], [P1[1], PC[1]], ls="--", color=CINZA, lw=0.8)
    ax.plot(pontos[:, 0], pontos[:, 1], "-", color=BORDO, lw=0.7, alpha=0.5)
    ax.scatter(pontos[1:-1, 0], pontos[1:-1, 1], s=9, color=BORDO, zorder=2)
    ax.scatter(*P1, s=40, marker="s", color="black", zorder=3)
    ax.scatter(*PC, s=90, marker="*", color="black", zorder=3)
    if vetores:
        for vetor, nome in ((u, "û"), (v, "v̂")):
            ax.annotate("", xy=P1 + 60 * vetor, xytext=P1,
                        arrowprops=dict(arrowstyle="->", color="black", lw=1.1))
            ax.text(*(P1 + 75 * vetor), nome, fontsize=9, ha="center", va="center")
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)
    ax.set_title(titulo, fontsize=9)


def figura_familias(destino):
    curvas = {(f, p): trajetoria(P1, PC, f, p, M, FORMAS[f][1], FORMAS[f][2]) for f in FORMAS for p in PERFIS}
    lim = limites(list(curvas.values()))
    fig, eixos = plt.subplots(3, 3, figsize=(10, 10.6))
    for i, (forma, (nome, a, b)) in enumerate(FORMAS.items()):
        for j, (perfil, nome_perfil) in enumerate(PERFIS.items()):
            desenhar(eixos[i, j], curvas[(forma, perfil)], f"{nome}, perfil {nome_perfil}", lim)
            if i == 2:
                eixos[i, j].set_xlabel("x (px)", fontsize=8)
            if j == 0:
                eixos[i, j].set_ylabel("y (px)", fontsize=8)
    fig.tight_layout()
    salvar(fig, destino)


def figura_variantes(destino):
    variantes = [
        ("Linear", 0, 0.0, 0.0),
        ("Quadrática, α = 0,6", 1, 0.6, 0.0),
        ("Quadrática, α = −0,6", 1, -0.6, 0.0),
        ("Exponencial, α = 1, β = 5", 2, 1.0, 5.0),
        ("Exponencial, α = 1, β = −5", 2, 1.0, -5.0),
        ("Exponencial, α = −1, β = 5", 2, -1.0, 5.0),
    ]
    curvas = [trajetoria(P1, PC, forma, 0, M, a, b) for _, forma, a, b in variantes]
    lim = limites(curvas)
    fig, eixos = plt.subplots(2, 3, figsize=(10, 7.6))
    for ax, (titulo, *_), pontos in zip(eixos.flat, variantes, curvas):
        desenhar(ax, pontos, titulo, lim)
        ax.set_xlabel("x (px)", fontsize=8)
    for ax in eixos[:, 0]:
        ax.set_ylabel("y (px)", fontsize=8)
    fig.tight_layout()
    salvar(fig, destino)


def salvar(fig, destino):
    fig.savefig(f"{destino}.png", dpi=170)
    fig.savefig(f"{destino}.pdf")
    plt.close(fig)
    print(f"Figura: {destino}.png / .pdf")


if __name__ == "__main__":
    pasta = caminho(carregar_config(), "figuras")
    figura_familias(pasta / "curvas_familias")
    figura_variantes(pasta / "curvas_variantes")
