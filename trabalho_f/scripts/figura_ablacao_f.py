from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common_f import caminho, carregar_config

ROTULOS = {"svm": "SVM de Uma Classe", "floresta": "Floresta de Isolação"}
CORES = {"svm": "#800020", "floresta": "#C8B08A"}
NOMES = {
    "razao_trajetoria": "Razão da trajetória", "desvio_maximo": "Desvio máximo",
    "curvatura_media": "Curvatura média", "jerk_adimensional": "Jerk adimensional",
    "n_submovimentos": "Número de submovimentos", "razao_pico_media": "Razão pico/média da velocidade",
    "entropia_velocidade": "Entropia da velocidade", "residuo_fitts": "Resíduo de Fitts",
    "instante_pico": "Instante relativo do pico", "desaceleracao_final": "Razão de desaceleração final",
    "dist_clique": "Distância do clique", "tempo_parado": "Tempo parado antes do clique",
    "grupo geometricas": "Geométricas", "grupo cinematicas": "Cinemáticas",
    "grupo temporais": "Temporais", "grupo aproximacao_clique": "Aproximação e clique",
}


def _virgula(valor: float, casas: int) -> str:
    if abs(valor) < 0.5 * 10 ** -casas:
        return f"{0:.{casas}f}".replace(".", ",")
    return f"{valor:+.{casas}f}".replace(".", ",")


def _salvar(fig, destino: Path):
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino.with_suffix(".pdf"))
    fig.savefig(destino.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"Figura: {destino}.pdf / .png")


def _acabamento(fig, ax, tabela, rotulo_y, rotulo_x, texto_esq, texto_dir, limite):
    ax.axvline(0, color="black", lw=0.9)
    ax.set_xlim(-limite, limite)
    ax.set_yticks(np.arange(len(tabela)))
    ax.set_yticklabels([NOMES[c.replace("sem ", "")] for c in tabela.index], fontsize=9)
    ax.set_ylabel(rotulo_y, fontsize=9)
    ax.set_xlabel(rotulo_x, fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    ax.text(0.25, 1.02, texto_esq, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5)
    ax.text(0.75, 1.02, texto_dir, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))


def figura_tpr(dados: pd.DataFrame, rotulo_y: str, pronome: str, artigo: str, altura: float, destino: Path):
    tabela = dados.pivot(index="caso", columns="modelo", values="delta_deteccao") * 100
    tabela = tabela.loc[tabela.mean(axis=1).sort_values(ascending=False).index]
    y = np.arange(len(tabela))
    limite = 1.18 * np.abs(tabela.to_numpy()).max()

    fig, ax = plt.subplots(figsize=(8.2, altura))
    for k, nome in enumerate(ROTULOS):
        posicao = y + (0.5 - k) * 0.38
        ax.barh(posicao, tabela[nome], 0.38, color=CORES[nome], label=ROTULOS[nome])
        for yi, valor in zip(posicao, tabela[nome]):
            ax.text(valor + (0.5 if valor >= 0 else -0.5), yi, _virgula(valor, 1) + "%",
                    ha="left" if valor >= 0 else "right", va="center", fontsize=7)
    _acabamento(fig, ax, tabela, rotulo_y,
                f"Diferença entre a TPR sem {artigo} e a TPR do modelo completo",
                f"← detecta menos sem {pronome}", f"detecta mais sem {pronome} →", limite)
    ax.xaxis.set_major_formatter(lambda v, _: "0%" if abs(v) < 1e-9 else f"{v:+.0f}%".replace("-", "−"))
    _salvar(fig, destino)


def principal():
    config = carregar_config()
    A = pd.read_csv(caminho(config, "tabelas") / "ablacao.csv")
    figuras = caminho(config, "figuras")
    figura_tpr(A[A["tipo"] == "caracteristica"], "Característica removida", "ela", "a característica", 5.6,
               figuras / "ablacao_caracteristicas")
    figura_tpr(A[A["tipo"] == "grupo"], "Grupo removido", "ele", "o grupo", 3.3, figuras / "ablacao_grupos")
    for nome in ("ablacao", "ablacao_familias", "ablacao_auc", "previa_ablacao", "previa_ablacao_opcoes"):
        for extensao in (".png", ".pdf"):
            (figuras / (nome + extensao)).unlink(missing_ok=True)


if __name__ == "__main__":
    principal()
