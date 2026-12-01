import math

import numpy as np


def desvio_forma(s, forma, a=0.0, b=0.0):
    s = np.asarray(s, dtype=float)
    if forma == 0:
        return np.zeros_like(s)
    if forma == 1:
        return a * s * (s - 1.0)
    if forma == 2:
        if abs(b) < 1e-6:
            return np.zeros_like(s)
        return a * (np.expm1(b * s) / np.expm1(b) - s)
    raise ValueError(f"forma desconhecida: {forma}")


def posicoes_perfil(M, perfil):
    i = np.arange(1, M, dtype=float)
    if perfil == 0:
        d = np.ones_like(i)
    elif perfil == 1:
        d = np.log1p(i)
    elif perfil == 2:
        sigma = (M - 1) / 4.0
        d = np.exp(-((i - M / 2.0) ** 2) / (2.0 * sigma ** 2))
    else:
        raise ValueError(f"perfil desconhecido: {perfil}")
    d = d / d.sum()
    return np.concatenate([[0.0], np.cumsum(d)])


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
        x = x1 + A * (s * cos_t - z * sen_t)
        y = y1 + A * (s * sen_t + z * cos_t)
        pontos.append((x, y))
    return pontos
