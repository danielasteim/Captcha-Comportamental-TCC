import math

import numpy as np

from gerador_f import desvio_forma, posicoes_perfil, trajetoria


def trajetoria_xy(x1, y1, xc, yc, forma, perfil, M, a=0.0, b=0.0):
    dx = xc - x1
    dy = yc - y1
    A = math.sqrt(dx ** 2 + dy ** 2)
    if A == 0:
        return [(x1, y1)] * M
    theta = math.atan2(dy, dx)
    cos_t = math.cos(theta)
    sen_t = math.sin(theta)

    s_pontos = posicoes_perfil(M, perfil)
    z_pontos = desvio_forma(s_pontos, forma, a, b)

    pontos = []
    for s, z in zip(s_pontos, z_pontos):
        x_deitado = s * A
        y_deitado = z * A
        x = x1 + x_deitado * cos_t - y_deitado * sen_t
        y = y1 + x_deitado * sen_t + y_deitado * cos_t
        pontos.append((x, y))
    return pontos


def conferir(n_casos=2000, semente=0):
    rng = np.random.default_rng(semente)
    maior = 0.0
    for _ in range(n_casos):
        x1, y1, xc, yc = rng.uniform(0, 1366, 4)
        forma, perfil = int(rng.integers(3)), int(rng.integers(3))
        M = int(rng.integers(10, 200))
        a, b = rng.uniform(-1.5, 1.5), rng.uniform(-8, 8)
        xy = np.array(trajetoria_xy(x1, y1, xc, yc, forma, perfil, M, a, b))
        vet = trajetoria((x1, y1), (xc, yc), forma, perfil, M, a, b)
        maior = max(maior, float(np.abs(xy - vet).max()))
    return maior


def exemplo():
    x1, y1, xc, yc, alfa = 0.0, 0.0, 180.0, 240.0, 0.6
    A = math.hypot(xc - x1, yc - y1)
    theta = math.atan2(yc - y1, xc - x1)
    s = 0.5
    z = alfa * s * (s - 1)
    x = x1 + A * (s * math.cos(theta) - z * math.sin(theta))
    y = y1 + A * (s * math.sin(theta) + z * math.cos(theta))
    print("Exemplo: início (0, 0), clique (180, 240), quadrática com α = 0,6")
    print(f"  A = {A:.0f} px, θ = {math.degrees(theta):.1f}°, cos θ = {math.cos(theta):.2f}, sen θ = {math.sin(theta):.2f}")
    print(f"  ponto do meio: s = {s}, z = {z:.2f}")
    print(f"  x = {A:.0f} × ({s} × {math.cos(theta):.2f} − ({z:.2f}) × {math.sin(theta):.2f}) = {x:.0f}")
    print(f"  y = {A:.0f} × ({s} × {math.sin(theta):.2f} + ({z:.2f}) × {math.cos(theta):.2f}) = {y:.0f}")
    dist = abs((xc - x1) * (y - y1) - (yc - y1) * (x - x1)) / A
    print(f"  distância do ponto à reta início-clique: {dist:.0f} px (= |z| × A = {abs(z) * A:.0f} px)")


def figura(destino):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    formas = {0: ("Linear", 0.0, 0.0), 1: ("Quadrática", 0.5, 0.0), 2: ("Exponencial", 0.8, 3.0)}
    perfis = {0: "constante", 1: "crescente", 2: "gaussiano"}
    A, M = 250.0, 30
    fig, eixos = plt.subplots(3, 3, figsize=(10, 10.4))
    for i, (forma, (nome, a, b)) in enumerate(formas.items()):
        for j, (perfil, nome_perfil) in enumerate(perfis.items()):
            ax = eixos[i, j]
            for ang in range(0, 360, 45):
                th = math.radians(ang)
                xc, yc = A * math.cos(th), A * math.sin(th)
                pts = np.array(trajetoria_xy(0.0, 0.0, xc, yc, forma, perfil, M, a, b))
                ax.plot(pts[:, 0], pts[:, 1], "-", color="#800020", lw=0.6, alpha=0.45)
                ax.scatter(pts[:-1, 0], pts[:-1, 1], s=5, color="#800020")
                ax.scatter(xc, yc, s=45, marker="*", color="black", zorder=3)
            ax.scatter(0, 0, s=35, marker="s", color="black", zorder=3)
            ax.set_xlim(-300, 300)
            ax.set_ylim(300, -300)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            ax.set_title(f"{nome}, perfil {nome_perfil}", fontsize=9)
            if i == 2:
                ax.set_xlabel("x (px)", fontsize=8)
            if j == 0:
                ax.set_ylabel("y (px)", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{destino}.png", dpi=170)
    fig.savefig(f"{destino}.pdf")
    plt.close(fig)
    print(f"Figura: {destino}.png / .pdf")


def regerar_bots(pasta, pasta_trajetorias, destino_figura):
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arquivos = sorted(pasta.glob("*.json"))
    iguais, maior, exemplos = 0, 0.0, {}
    largura = altura = None
    for arq in arquivos:
        with open(arq, encoding="utf-8") as f:
            d = json.load(f)
        p = d["bot_params"]
        forma, perfil = int(d["shape"]), int(d["vp"])
        novo = np.rint(np.array(trajetoria_xy(p["p0"][0], p["p0"][1], p["pc"][0], p["pc"][1],
                                              forma, perfil, int(p["M"]), p["a"], p["b"])))
        original = np.loadtxt(pasta_trajetorias / p["trajetoria"], ndmin=2)[:, :2]
        dif = float(np.abs(novo - original).max()) if novo.shape == original.shape else float("inf")
        maior = max(maior, dif)
        iguais += dif == 0
        if d.get("timing") == "T1" and len(exemplos.setdefault((forma, perfil), [])) < 3:
            exemplos[(forma, perfil)].append(novo)
        if largura is None and d.get("window_size"):
            largura, altura = d["window_size"]["width"], d["window_size"]["height"]
    print(f"\nSessões de bot: {len(arquivos)} | idênticas à trajetória executada: {iguais} | "
          f"maior diferença: {maior:.0f} px")

    formas = {0: "Linear", 1: "Quadrática", 2: "Exponencial"}
    perfis = {0: "constante", 1: "crescente", 2: "gaussiano"}
    cores = ["#800020", "#C8B08A", "#444444"]
    fig, eixos = plt.subplots(3, 3, figsize=(12, 7.6))
    for (forma, perfil), lista in exemplos.items():
        ax = eixos[forma, perfil]
        for k, pts in enumerate(lista):
            ax.plot(pts[:, 0], pts[:, 1], "-o", ms=2, lw=0.8, color=cores[k])
            ax.scatter(*pts[0], s=30, marker="s", color=cores[k], zorder=3)
            ax.scatter(*pts[-1], s=70, marker="*", color="black", zorder=3)
        if largura:
            ax.set_xlim(0, largura)
            ax.set_ylim(altura, 0)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_title(f"{formas[forma]}, perfil {perfis[perfil]}", fontsize=9)
        if forma == 2:
            ax.set_xlabel("x (px)", fontsize=8)
        if perfil == 0:
            ax.set_ylabel("y (px)", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{destino_figura}.png", dpi=170)
    fig.savefig(f"{destino_figura}.pdf")
    plt.close(fig)
    print(f"Figura: {destino_figura}.png / .pdf")


if __name__ == "__main__":
    import sys
    from common_f import caminho, carregar_config

    exemplo()
    print(f"\nMaior diferença em relação a gerador_f.trajetoria (2.000 casos): {conferir():.2e} px")
    config = carregar_config()
    if "--figura" in sys.argv:
        figura(caminho(config, "figuras") / "trajetorias_xy")
    if "--bots" in sys.argv:
        regerar_bots(caminho(config, "bots_sessoes"), caminho(config, "bots_trajetorias"),
                     caminho(config, "figuras") / "bots_xy")
