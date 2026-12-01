import argparse
import pickle
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold

from caracteristicas_f import CARACTERISTICAS, COLUNAS_EXTRAIDAS, GRUPOS, Caracteristicas
from common_f import FAMILIAS_FORMA, FAMILIAS_PERFIL, caminho, carregar_config
from modelos_f import MODELOS, calibrar_limiar, extrair_com_cache, montar_modelo, selecionar_humanos

GRADE_FPR = np.linspace(0.0, 1.0, 101)


def _razao(numerador: float, denominador: float) -> float:
    return float(numerador / denominador) if denominador else float("nan")


def f_beta(precisao: float, revocacao: float, beta: float) -> float:
    if np.isnan(precisao) or np.isnan(revocacao):
        return float("nan")
    return _razao((1 + beta ** 2) * precisao * revocacao, beta ** 2 * precisao + revocacao)


def metricas_ponto_operacao(humano_rejeitado: np.ndarray, bot_rejeitado: np.ndarray) -> dict:
    vp, fn = int(bot_rejeitado.sum()), int((~bot_rejeitado).sum())
    fp, vn = int(humano_rejeitado.sum()), int((~humano_rejeitado).sum())
    revocacao = _razao(vp, vp + fn)
    precisao = _razao(vp, vp + fp)
    return {
        "vp": vp, "fn": fn, "fp": fp, "vn": vn,
        "deteccao": revocacao,
        "precisao": precisao,
        "f1": f_beta(precisao, revocacao, 1.0),
        "f2": f_beta(precisao, revocacao, 2.0),
    }


def auc_roc(fh: np.ndarray, fb: np.ndarray) -> float:
    rotulos = np.r_[np.zeros(len(fh)), np.ones(len(fb))]
    return float(roc_auc_score(rotulos, -np.r_[fh, fb]))


def memoria_modelo(modelo) -> dict:
    estimador = modelo[-1]
    return {
        "tamanho_modelo_kb": len(pickle.dumps(modelo)) / 1024.0,
        "n_vetores_suporte": (len(estimador.support_) if hasattr(estimador, "support_") else np.nan),
        "n_nos_arvores": (sum(a.tree_.node_count for a in estimador.estimators_)
                          if hasattr(estimador, "estimators_") else np.nan),
    }


def avaliar(H: pd.DataFrame, B: pd.DataFrame, config: dict, colunas=None, guardar_escores=False):
    kf = KFold(config["k_folds"], shuffle=True, random_state=config["semente"])
    linhas, escores = [], []
    XB = B[COLUNAS_EXTRAIDAS] if B is not None and len(B) else None
    for particao, (tr, te) in enumerate(kf.split(H)):
        escores_particao = {}
        Xtr, Xte = H.iloc[tr][COLUNAS_EXTRAIDAS], H.iloc[te][COLUNAS_EXTRAIDAS]
        for nome in MODELOS:
            t0 = time.perf_counter()
            modelo = montar_modelo(nome, config, colunas).fit(Xtr)
            tempo_treino = time.perf_counter() - t0
            limiar = calibrar_limiar(modelo, Xtr, config["fpr_alvo"])

            t0 = time.perf_counter()
            fh = modelo.decision_function(Xte)
            fb = modelo.decision_function(XB) if XB is not None else None
            tempo_inferencia = time.perf_counter() - t0
            n_inferidas = len(fh) + (len(fb) if fb is not None else 0)

            humano_rejeitado = fh < limiar
            linha = {"modelo": nome, "particao": particao, "limiar": limiar,
                     "n_humanos_teste": len(fh),
                     "fpr": float(np.mean(humano_rejeitado)),
                     "fpr_limiar_padrao": float(np.mean(fh < 0)),
                     "tempo_treino_s": tempo_treino,
                     "tempo_inferencia_ms_por_sessao": 1000.0 * tempo_inferencia / n_inferidas,
                     **memoria_modelo(modelo)}
            if fb is not None:
                bot_rejeitado = fb < limiar
                linha["n_bots_teste"] = len(fb)
                linha["prevalencia_bots"] = len(fb) / (len(fb) + len(fh))
                linha.update(metricas_ponto_operacao(humano_rejeitado, bot_rejeitado))
                linha["deteccao_limiar_padrao"] = float(np.mean(fb < 0))
                linha["auc"] = auc_roc(fh, fb)
                for familia, idx in B.groupby("familia").indices.items():
                    linha[f"det:{familia}"] = float(np.mean(bot_rejeitado[idx]))
                    linha[f"auc:{familia}"] = auc_roc(fh, fb[idx])
            linhas.append(linha)
            escores_particao[nome] = {"limiar": limiar, "fh": fh, "fb": fb, "indices_humanos": te}
        if guardar_escores:
            escores.append(escores_particao)
    return pd.DataFrame(linhas), escores


def resumir(df: pd.DataFrame) -> pd.DataFrame:
    metricas = [c for c in df.columns if c not in ("modelo", "particao")]
    agg = df.groupby("modelo")[metricas].agg(["mean", "std"])
    agg.columns = [f"{m}_{e}" for m, e in agg.columns]
    return agg


def curva_roc_media(escores, cenarios: dict) -> pd.DataFrame:
    linhas = []
    for cenario, idx in cenarios.items():
        for nome in MODELOS:
            tprs = []
            for p in escores:
                fh, fb = p[nome]["fh"], p[nome]["fb"][idx]
                rotulos = np.r_[np.zeros(len(fh)), np.ones(len(fb))]
                fpr, tpr, _ = roc_curve(rotulos, -np.r_[fh, fb])
                tprs.append(np.interp(GRADE_FPR, fpr, tpr))
            tprs = np.array(tprs)
            for x, media, desvio in zip(GRADE_FPR, tprs.mean(axis=0), tprs.std(axis=0, ddof=1)):
                linhas.append({"cenario": cenario, "modelo": nome, "fpr": x, "tpr_mean": media, "tpr_std": desvio})
    return pd.DataFrame(linhas)


PADRAO_FAMILIA = re.compile(r"shape=(\d+)_vp=(\d+)(?:_(T\d+))?")


def fatores_da_familia(familia: str) -> dict:
    m = PADRAO_FAMILIA.fullmatch(familia)
    if not m:
        return {"forma": familia, "perfil": "", "nivel": ""}
    return {"forma": FAMILIAS_FORMA[int(m.group(1))], "perfil": FAMILIAS_PERFIL[int(m.group(2))],
            "nivel": m.group(3) or ""}


def deteccao_por_familia(particoes: pd.DataFrame) -> pd.DataFrame:
    familias = [c[4:] for c in particoes.columns if c.startswith("det:")]
    linhas = []
    for familia in familias:
        for nome, grupo in particoes.groupby("modelo"):
            linhas.append({"familia": familia, **fatores_da_familia(familia), "modelo": nome,
                           "tpr_mean": grupo[f"det:{familia}"].mean(), "tpr_std": grupo[f"det:{familia}"].std(),
                           "auc_mean": grupo[f"auc:{familia}"].mean(), "auc_std": grupo[f"auc:{familia}"].std()})
    return pd.DataFrame(linhas)


def deteccao_por_fator(escores, B: pd.DataFrame) -> pd.DataFrame:
    fatores = pd.DataFrame([fatores_da_familia(f) for f in B["familia"]])
    linhas = []
    for fator in ("forma", "perfil", "nivel"):
        if fatores[fator].nunique() < 2:
            continue
        for valor, idx in fatores.groupby(fator).indices.items():
            if valor == "":
                continue
            for nome in MODELOS:
                tprs = [float(np.mean(p[nome]["fb"][idx] < p[nome]["limiar"])) for p in escores]
                aucs = [auc_roc(p[nome]["fh"], p[nome]["fb"][idx]) for p in escores]
                linhas.append({"fator": fator, "valor": valor, "n_bots": len(idx), "modelo": nome,
                               "tpr_mean": np.mean(tprs), "tpr_std": np.std(tprs, ddof=1),
                               "auc_mean": np.mean(aucs), "auc_std": np.std(aucs, ddof=1)})
    return pd.DataFrame(linhas)


METRICAS_CENARIO = ["deteccao", "fpr", "precisao", "f1", "f2", "auc"]


def nivel_dos_bots(B: pd.DataFrame) -> np.ndarray:
    return np.array([fatores_da_familia(f)["nivel"] for f in B["familia"]])


def cenarios_de_teste(B: pd.DataFrame) -> dict:
    niveis = nivel_dos_bots(B)
    cenarios = {nivel: np.flatnonzero(niveis == nivel) for nivel in sorted(set(niveis) - {""})}
    return cenarios or {"todos": np.arange(len(B))}


def metricas_por_cenario(escores, cenarios: dict) -> pd.DataFrame:
    linhas = []
    for particao, p in enumerate(escores):
        for cenario, idx in cenarios.items():
            for nome in MODELOS:
                fh, fb, limiar = p[nome]["fh"], p[nome]["fb"][idx], p[nome]["limiar"]
                linha = {"modelo": nome, "cenario": cenario, "particao": particao,
                         "n_humanos_teste": len(fh), "n_bots_teste": len(fb),
                         "prevalencia_bots": len(fb) / (len(fb) + len(fh)),
                         "fpr": float(np.mean(fh < limiar))}
                linha.update(metricas_ponto_operacao(fh < limiar, fb < limiar))
                linha["auc"] = auc_roc(fh, fb)
                linhas.append(linha)
    return pd.DataFrame(linhas)


def resumir_cenarios(df: pd.DataFrame) -> pd.DataFrame:
    metricas = [c for c in df.columns if c not in ("modelo", "cenario", "particao")]
    agg = df.groupby(["cenario", "modelo"])[metricas].agg(["mean", "std"])
    agg.columns = [f"{m}_{e}" for m, e in agg.columns]
    return agg.reset_index()


def variacao_bots(escores, config: dict, cenarios: dict) -> pd.DataFrame:
    c = config["variacao_bots"]
    rng = np.random.default_rng(config["semente"])
    linhas = []
    for cenario, idx_cenario in cenarios.items():
        for prevalencia in c["prevalencias"]:
            for particao, p in enumerate(escores):
                n_h = len(p["svm"]["fh"])
                n_b = int(round(prevalencia / (1 - prevalencia) * n_h))
                if not 1 <= n_b <= len(idx_cenario):
                    print(f"  {cenario}, prevalência {prevalencia}: exigiria {n_b} bots "
                          f"(há {len(idx_cenario)}); ignorada")
                    break
                for repeticao in range(c["repeticoes"]):
                    idx = rng.choice(idx_cenario, n_b, replace=False)
                    for nome in MODELOS:
                        fh, fb, limiar = p[nome]["fh"], p[nome]["fb"][idx], p[nome]["limiar"]
                        linha = {"cenario": cenario, "modelo": nome, "prevalencia": prevalencia, "n_bots": n_b,
                                 "particao": particao, "repeticao": repeticao,
                                 "fpr": float(np.mean(fh < limiar)), "auc": auc_roc(fh, fb)}
                        linha.update(metricas_ponto_operacao(fh < limiar, fb < limiar))
                        linhas.append(linha)
    if not linhas:
        return pd.DataFrame()
    df = pd.DataFrame(linhas)
    grupos = df.groupby(["cenario", "modelo", "prevalencia"])
    agg = grupos[METRICAS_CENARIO].agg(["mean", "std"])
    agg.columns = [f"{m}_{e}" for m, e in agg.columns]
    agg.insert(0, "n_bots", grupos["n_bots"].mean().round().astype(int))
    return agg.reset_index()


def ablacao(H, B, config, base: pd.DataFrame, base_cenarios: pd.DataFrame = None, cenarios: dict = None):
    referencia = base.groupby("modelo").mean(numeric_only=True)
    metricas = [m for m in ("auc", "deteccao", "fpr") if m in referencia.columns]
    familias = [c for c in referencia.columns if c.startswith("det:")]
    ref_cenarios = (base_cenarios.groupby(["cenario", "modelo"])[["auc", "deteccao"]].mean()
                    if base_cenarios is not None else None)
    casos = [(f"sem {c}", "caracteristica", [x for x in CARACTERISTICAS if x != c]) for c in CARACTERISTICAS]
    casos += [(f"sem grupo {g}", "grupo", [x for x in CARACTERISTICAS if x not in cols]) for g, cols in GRUPOS.items()]
    linhas, linhas_familias, linhas_cenarios = [], [], []
    for i, (rotulo, tipo, colunas) in enumerate(casos, 1):
        print(f"  ablação {i}/{len(casos)}: {rotulo}", end="\r")
        particoes, escores = avaliar(H, B, config, colunas, guardar_escores=ref_cenarios is not None)
        media = particoes.groupby("modelo").mean(numeric_only=True)
        for nome in MODELOS:
            linha = {"caso": rotulo, "tipo": tipo, "modelo": nome}
            for m in metricas:
                linha[m] = media.loc[nome, m]
                linha[f"delta_{m}"] = media.loc[nome, m] - referencia.loc[nome, m]
            linhas.append(linha)
            for coluna in familias:
                linhas_familias.append({"caso": rotulo, "tipo": tipo, "modelo": nome, "familia": coluna[4:],
                                        "tpr": media.loc[nome, coluna],
                                        "delta_tpr": media.loc[nome, coluna] - referencia.loc[nome, coluna]})
        if ref_cenarios is not None:
            media_c = metricas_por_cenario(escores, cenarios).groupby(["cenario", "modelo"])[["auc", "deteccao"]].mean()
            for (cenario, nome), valores in media_c.iterrows():
                ref = ref_cenarios.loc[(cenario, nome)]
                linhas_cenarios.append({"caso": rotulo, "tipo": tipo, "cenario": cenario, "modelo": nome,
                                        "auc": valores["auc"], "delta_auc": valores["auc"] - ref["auc"],
                                        "tpr": valores["deteccao"], "delta_tpr": valores["deteccao"] - ref["deteccao"]})
    print()
    return pd.DataFrame(linhas), pd.DataFrame(linhas_familias), pd.DataFrame(linhas_cenarios)


def principal():
    config = carregar_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--humanos", default=str(caminho(config, "humanos")))
    parser.add_argument("--bots", default=str(caminho(config, "bots_sessoes")))
    parser.add_argument("--saida", default=str(caminho(config, "tabelas")))
    parser.add_argument("--recalcular", action="store_true", help="refaz a extração em vez de usar o cache CSV")
    parser.add_argument("--sem-ablacao", action="store_true")
    args = parser.parse_args()

    inicio = time.time()
    saida = Path(args.saida)
    extrator = Caracteristicas.de_config(config)

    print("Características dos humanos...")
    H = selecionar_humanos(
        extrair_com_cache(Path(args.humanos), saida / "caracteristicas_humanos.csv", extrator, args.recalcular), config)
    pasta_bots = Path(args.bots)
    if pasta_bots.is_dir() and any(pasta_bots.glob("*.json")):
        print("Características dos bots...")
        B = extrair_com_cache(pasta_bots, saida / "caracteristicas_bots.csv", extrator, args.recalcular, com_familia=True)
        n_arquivos = sum(1 for _ in pasta_bots.glob("*.json"))
        if len(B) < 0.9 * n_arquivos:
            print(f"  AVISO: o cache tem {len(B)} bots, mas a pasta tem {n_arquivos} sessões. "
                  f"Rode com --recalcular para refazer a extração.")
    else:
        B = None
        print(f"Sem sessões de bots em {pasta_bots}: avaliação só com humanos (FPR).")
    print(f"Humanos: {len(H)} sessões" + (f" | bots: {len(B)} sessões, {B['familia'].nunique()} famílias" if B is not None else ""))

    comparacao = None
    principal_nivel = config.get("nivel_principal")
    if B is not None and len(set(nivel_dos_bots(B)) - {""}) > 1:
        print("Comparação entre os níveis de tempo...")
        _, escores_todos = avaliar(H, B, config, guardar_escores=True)
        niveis = cenarios_de_teste(B)
        por_particao = metricas_por_cenario(escores_todos, niveis)
        por_particao.to_csv(saida / "comparacao_niveis_particoes.csv", index=False)
        comparacao = resumir_cenarios(por_particao)
        comparacao.to_csv(saida / "comparacao_niveis.csv", index=False)
        curva_roc_media(escores_todos, niveis).to_csv(saida / "curva_roc_niveis.csv", index=False)
        if principal_nivel:
            B = B[nivel_dos_bots(B) == principal_nivel]
            if not len(B):
                raise SystemExit(f"Nenhum bot do nível principal '{principal_nivel}'.")
            print(f"Demais análises: só bots {principal_nivel} ({len(B)} sessões, {B['familia'].nunique()} famílias)")

    print(f"Validação cruzada ({config['k_folds']} partições)...")
    particoes, escores = avaliar(H, B, config, guardar_escores=True)
    particoes.to_csv(saida / "avaliacao_particoes.csv", index=False)
    resumo = resumir(particoes)
    resumo.to_csv(saida / "resumo_modelos.csv")
    cenarios = None
    if B is not None:
        cenarios = {principal_nivel or "todos": np.arange(len(B))}
        deteccao_por_familia(particoes).to_csv(saida / "deteccao_familias.csv", index=False)
        deteccao_por_fator(escores, B).to_csv(saida / "deteccao_fatores.csv", index=False)
        curva_roc_media(escores, cenarios).to_csv(saida / "curva_roc.csv", index=False)

    if B is not None and "variacao_bots" in config:
        print("Variação da quantidade de bots...")
        variacao_bots(escores, config, cenarios).to_csv(saida / "variacao_bots.csv", index=False)

    if not args.sem_ablacao:
        print("Ablação...")
        geral, por_familia, _ = ablacao(H, B, config, particoes)
        geral.to_csv(saida / "ablacao.csv", index=False)
        if len(por_familia):
            por_familia.to_csv(saida / "ablacao_familias.csv", index=False)

    print(f"\nResumo{' - bots ' + principal_nivel if principal_nivel and B is not None else ''}"
          f" (média ± desvio entre partições):")
    for nome, rotulo in MODELOS.items():
        r = resumo.loc[nome]
        print(f"  {rotulo}:")
        print(f"    FPR {r['fpr_mean']:.3f} ± {r['fpr_std']:.3f} (limiar padrão: {r['fpr_limiar_padrao_mean']:.3f})"
              f" | treino {r['tempo_treino_s_mean']:.2f} s"
              f" | inferência {r['tempo_inferencia_ms_por_sessao_mean']:.3f} ms/sessão"
              f" | modelo {r['tamanho_modelo_kb_mean']:.0f} kB")
        if B is not None:
            print("    " + " | ".join(f"{rot} {r[m + '_mean']:.3f} ± {r[m + '_std']:.3f}" for rot, m in
                                      [("TPR", "deteccao"), ("precisão", "precisao"),
                                       ("F1", "f1"), ("F2", "f2"), ("AUC", "auc")]))
            print(f"    prevalência de bots no teste: {r['prevalencia_bots_mean']:.1%}")
    if comparacao is not None:
        print("\nComparação entre os níveis de tempo (média entre partições):")
        colunas = ["cenario", "modelo", "n_bots_teste_mean", "prevalencia_bots_mean"] + \
                  [f"{m}_mean" for m in METRICAS_CENARIO]
        print(comparacao[colunas].round(3).to_string(index=False))
    print(f"\nTabelas em {saida} | {time.time() - inicio:.0f} s")


if __name__ == "__main__":
    principal()
