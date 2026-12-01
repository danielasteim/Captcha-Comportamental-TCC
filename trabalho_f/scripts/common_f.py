import json
import sys
from pathlib import Path

import numpy as np
import yaml

PASTA_F = Path(__file__).resolve().parents[1]
RAIZ = PASTA_F.parent
sys.path.append(str(RAIZ))

JANELA_V1 = (500, 400)
CENTRO_ALVO_V1 = (172.0, 204.0)

FAMILIAS_FORMA = {0: "linear", 1: "quadratica", 2: "exponencial"}
FAMILIAS_PERFIL = {0: "constante", 1: "crescente", 2: "gaussiano"}


def carregar_config(caminho: Path = PASTA_F / "config_f.yaml") -> dict:
    with open(caminho, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def caminho(config: dict, chave: str) -> Path:
    return RAIZ / config["caminhos"][chave]


def carregar_sessoes(diretorio: Path, limite: int = None, semente: int = 0):
    arquivos = sorted(Path(diretorio).glob("*.json"))
    if limite is not None and limite < len(arquivos):
        rng = np.random.default_rng(semente)
        arquivos = [arquivos[i] for i in sorted(rng.choice(len(arquivos), limite, replace=False))]
    for arquivo in arquivos:
        with open(arquivo, "r", encoding="utf-8") as f:
            yield arquivo.name, json.load(f)


def tamanho_janela(sessao: dict):
    tamanho = sessao.get("window_size", {})
    return (tamanho.get("width", JANELA_V1[0]),
            tamanho.get("height", JANELA_V1[1]))


def centro_alvo(sessao: dict):
    alvo = sessao.get("target")
    if alvo:
        return np.array([alvo["center_x"], alvo["center_y"]], dtype=float)
    return np.array(CENTRO_ALVO_V1, dtype=float)


def pontos_e_tempos(sessao: dict):
    movimentos = sessao.get("mouse_movements", [])
    pontos = np.array([[m["x"], m["y"]] for m in movimentos], dtype=float)
    tempos = np.array(sessao.get("timestamps", []), dtype=float)
    return pontos, tempos


def para_sistema_local(pontos: np.ndarray, p0: np.ndarray, pc: np.ndarray):
    direcao = pc - p0
    L = float(np.linalg.norm(direcao))
    u_hat = direcao / L
    v_hat = np.array([-u_hat[1], u_hat[0]])
    rel = pontos - p0
    return rel @ u_hat / L, rel @ v_hat / L, L


def setor_direcao(p0: np.ndarray, pc: np.ndarray, n_setores: int = 8) -> int:
    angulo = np.arctan2(pc[1] - p0[1], pc[0] - p0[0]) % (2 * np.pi)
    largura = 2 * np.pi / n_setores
    return int(((angulo + largura / 2) // largura) % n_setores)
