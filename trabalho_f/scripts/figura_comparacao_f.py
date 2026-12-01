import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from caracteristicas_f import Caracteristicas
from common_f import caminho, carregar_config, para_sistema_local

FORMAS = {0: "linear", 1: "quadrática", 2: "exponencial"}
PERFIS = {0: "constante", 1: "crescente", 2: "gaussiano"}
COR_HUMANO, COR_BOT = "#222222", "#800020"
COLUNAS_TIPICAS = ["indice_dificuldade", "desvio_maximo", "razao_trajetoria",
                   "tempo_movimento", "instante_pico", "n_submovimentos"]


def humano_tipico(H: pd.DataFrame) -> str:
    Z = (H[COLUNAS_TIPICAS] - H[COLUNAS_TIPICAS].median()) / H[COLUNAS_TIPICAS].std()
    return (Z ** 2).sum(axis=1).idxmin()


def bot_parecido(B: pd.DataFrame, familia: str, referencia: pd.Series, H: pd.DataFrame) -> str:
    candidatos = B[B["familia"] == familia]
    if candidatos.empty:
        raise SystemExit(f"Nenhum bot da família {familia} no cache de características.")
    cols = ["indice_dificuldade", "tempo_movimento"]
    Z = (candidatos[cols] - referencia[cols]) / H[cols].std()
    return (Z ** 2).sum(axis=1).idxmin()


def carregar(pasta: Path, arquivo: str, extrator: Caracteristicas) -> dict:
    with open(pasta / arquivo, encoding="utf-8") as f:
        d = extrator._preparar(json.load(f))
    P, t, c = d["P"], d["t"], d["c"]
    polilinha = np.vstack([P, c])
    s, z, L = para_sistema_local(polilinha, P[0], c)
    k = extrator._cinematica(d)
    rel = polilinha - P[0]
    return {"u": s * L, "w": z * L, "x": rel[:, 0], "y": rel[:, 1], "L": L, "n": len(P),
            "tv": np.arange(len(k["v"])) * extrator.dt, "v": k["v"],
            "duracao": d["tc"] - t[0], "t_clique": d["tc"] - t[0]}


def principal():
    config = carregar_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--perfil", type=int, default=2, choices=list(PERFIS), help="perfil de velocidade dos bots")
    parser.add_argument("--nivel", default=config.get("nivel_principal", "T1"), help="nível de tempo dos bots")
    parser.add_argument("--humano", default=None, help="arquivo da sessão humana (padrão: a mais típica)")
    parser.add_argument("--so-percurso", action="store_true",
                        help="só a linha dos percursos, sem a velocidade (saída: comparacao_percursos)")
    parser.add_argument("--tela", action="store_true",
                        help="percurso em coordenadas de tela (x, y a partir do início), sem girar "
                             "(saída com sufixo _tela)")
    parser.add_argument("--horizontal", action="store_true",
                        help="uma coluna por sessão (percurso em cima, velocidade embaixo); "
                             "o padrão é uma linha por sessão")
    parser.add_argument("--saida", default=None)
    args = parser.parse_args()
    if args.saida is None:
        nome = "comparacao_percursos" if args.so_percurso else "comparacao_humano_bots"
        if args.tela:
            nome += "_tela"
        args.saida = str(caminho(config, "figuras") / nome)

    tabelas = caminho(config, "tabelas")
    H = pd.read_csv(tabelas / "caracteristicas_humanos.csv", index_col="arquivo")
    B = pd.read_csv(tabelas / "caracteristicas_bots.csv", index_col="arquivo")
    extrator = Caracteristicas.de_config(config)

    arquivo_humano = args.humano or humano_tipico(H)
    referencia = H.loc[arquivo_humano]
    paineis = [("Humano", COR_HUMANO, carregar(caminho(config, "humanos"), arquivo_humano, extrator), arquivo_humano)]
    for forma, nome in FORMAS.items():
        familia = f"shape={forma}_vp={args.perfil}_{args.nivel}"
        arquivo = bot_parecido(B, familia, referencia, H)
        paineis.append((f"Sintética {nome}", COR_BOT,
                        carregar(caminho(config, "bots_sessoes"), arquivo, extrator), arquivo))

    w_lim = 1.25 * max(np.abs(p[2]["w"]).max() for p in paineis) + 10
    u_max = max(p[2]["L"] for p in paineis)
    r_tela = 1.12 * max(max(np.abs(p[2]["x"]).max(), np.abs(p[2]["y"]).max()) for p in paineis)
    t_max = max(p[2]["tv"][-1] for p in paineis)
    v_max = 1.08 * max(p[2]["v"].max() for p in paineis)

    vertical = not (args.horizontal or args.so_percurso)
    if vertical:
        fig, eixos = plt.subplots(len(paineis), 2, figsize=(6.0, 10.4 if args.tela else 9.0), squeeze=False)
        pares = [(eixos[j, 0], eixos[j, 1]) for j in range(len(paineis))]
    else:
        linhas = 1 if args.so_percurso else 2
        altura = (3.4 if args.so_percurso else 5.9) if args.tela else (2.9 if args.so_percurso else 5.2)
        fig, eixos = plt.subplots(linhas, len(paineis), figsize=(3.1 * len(paineis), altura), squeeze=False)
        pares = [(eixos[0, j], None if args.so_percurso else eixos[1, j]) for j in range(len(paineis))]
    eixos_tempo = [v for _, v in pares if v is not None]
    for j, (titulo, cor, d, arquivo) in enumerate(paineis):
        rotular = vertical or j == 0
        ax = pares[j][0]
        hx, hy = (d["x"], d["y"]) if args.tela else (d["u"], d["w"])
        ax.plot(hx, hy, "-", color=cor, lw=0.7, alpha=0.5, zorder=1)
        ax.scatter(hx[:-1], hy[:-1], s=7, color=cor, zorder=2)
        ax.scatter(hx[0], hy[0], s=45, marker="s", color="black", zorder=3)
        ax.scatter(hx[-1], hy[-1], s=105, marker="*", color="black", zorder=3)
        if args.tela:
            ax.set_xlim(-r_tela, r_tela)
            ax.set_ylim(r_tela, -r_tela)
            ax.set_aspect("equal")
            ax.set_xlabel("x (px)", fontsize=8)
            if rotular:
                ax.set_ylabel("y (px)", fontsize=8)
        else:
            ax.set_xlim(-0.06 * u_max, 1.06 * u_max)
            ax.set_ylim(w_lim, -w_lim)
            ax.set_xlabel("avanço na direção do alvo (px)", fontsize=8)
            if rotular:
                ax.set_ylabel("desvio (px)", fontsize=8)
        if not vertical:
            ax.set_title(titulo, fontsize=10)
        ax.tick_params(labelsize=7)
        ax.text(0.03, 0.05, f"{d['n']} eventos", transform=ax.transAxes, fontsize=7, color="0.3")
        print(f"{titulo:<22} {arquivo}  A={d['L']:.0f} px  eventos={d['n']}  duração={d['duracao']:.2f} s")
        if args.so_percurso:
            continue

        ax = pares[j][1]
        ax.plot(d["tv"], d["v"], "-", color=cor, lw=1.2)
        ax.axvline(d["t_clique"], color="0.35", lw=0.8, ls="--")
        ax.set_xlim(0, max(t_max, max(p[2]["t_clique"] for p in paineis)) * 1.04)
        ax.set_ylim(0, v_max)
        ax.set_xlabel("tempo (s)", fontsize=8)
        ax.tick_params(labelsize=7)
        if rotular:
            ax.set_ylabel("velocidade (px/s)", fontsize=8)

    for ax in eixos.flat:
        for eixo in (ax.xaxis, ax.yaxis):
            eixo.set_major_formatter(lambda v, _: f"{v:.10g}".replace(".", ",").replace("-", "−"))
    if vertical and not args.tela:
        for ax_p, ax_v in pares:
            ax_p.xaxis.set_major_locator(MultipleLocator(50))
            ax_p.yaxis.set_major_locator(MultipleLocator(20))
            ax_v.yaxis.set_major_locator(MultipleLocator(200))
    for ax in eixos_tempo:
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))

    marcas = [plt.Line2D([], [], marker="s", color="black", ls="", ms=6, label="início"),
              plt.Line2D([], [], marker="*", color="black", ls="", ms=10, label="clique"),
              plt.Line2D([], [], color="0.35", ls="--", lw=0.8, label="instante do clique")]
    if args.so_percurso:
        marcas = marcas[:2]
    fig.legend(handles=marcas, loc="lower center", ncol=len(marcas), fontsize=8, frameon=False)
    if vertical:
        fig.tight_layout(rect=(0, 0.035, 1, 0.985), h_pad=3.0, w_pad=2.0)
        for (ax, _), (titulo, *_resto) in zip(pares, paineis):
            fig.text(0.5, ax.get_position().y1 + 0.006, titulo, ha="center", va="bottom", fontsize=10)
    else:
        fig.tight_layout(rect=(0, 0.09 if args.so_percurso else 0.05, 1, 1))

    destino = Path(args.saida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino.with_suffix(".pdf"))
    fig.savefig(destino.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"Perfil dos bots: {PERFIS[args.perfil]}, nível {args.nivel}")
    print(f"Figura: {destino}.pdf / .png")


if __name__ == "__main__":
    principal()
