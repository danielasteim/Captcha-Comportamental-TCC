# CAPTCHA comportamental com modelos de uma classe

Código do TCC. O trabalho compara dois modelos de detecção de anomalias, SVM de Uma Classe e Floresta de Isolação, para separar humanos de bots usando apenas o movimento do mouse até o clique em um checkbox.

Os modelos são treinados só com sessões humanas. Os bots entram apenas no teste: são trajetórias sintéticas (3 formas x 3 perfis de velocidade = 9 famílias) executadas com o cursor real na mesma interface em que os humanos foram coletados.

## Estrutura

```
data_collection.py        interface de coleta (tela cheia, checkbox em posição aleatória)
captcha_data_f/           sessões humanas, um JSON por sessão
requirements.txt
trabalho_f/
  config_f.yaml           todos os parâmetros dos experimentos
  scripts/                código do trabalho
  dados/bot/trajetorias/  trajetórias sintéticas geradas (txt) e indice.csv
  dados/bot/sessoes/      sessões dos bots capturadas pela interface (JSON)
  modelos/                modelos treinados (.joblib)
  resultados/tabelas/     CSVs da avaliação
  resultados/figuras/     figuras em PDF e PNG
```

## Instalação

Python 3.11 ou mais novo.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Como rodar

Todos os comandos são executados na raiz do repositório. Os scripts numerados seguem a ordem do experimento, e cada um usa a saída do anterior.

| Passo | Comando | O que faz |
|---|---|---|
| Coleta | `python data_collection.py` | Abre a interface e salva uma sessão em `captcha_data_f/` a cada clique no checkbox |
| Conferência | `python trabalho_f/scripts/verificar_sessoes_f.py` | Verifica a integridade das sessões e resume as distribuições |
| 0 | `python trabalho_f/scripts/00_estimar_parametros_f.py` | Estima nos humanos os parâmetros do gerador e salva `resultados/params_humanos.json` |
| 1 | `python trabalho_f/scripts/01_gerar_trajetorias_f.py` | Gera as trajetórias sintéticas das 9 famílias |
| 2 | `python trabalho_f/scripts/02_treinar_f.py` | Extrai as características dos humanos e treina os dois modelos |
| 3 | `python trabalho_f/scripts/03_bot_replay_f.py` | Executa as trajetórias na interface de coleta e salva as sessões dos bots |
| 4 | `python trabalho_f/scripts/04_avaliar_f.py` | Validação cruzada, detecção por família, variação da quantidade de bots e ablação |

O passo 3 move o cursor de verdade (no Windows, por `SendInput`) e precisa da mesma resolução da coleta humana: 1366x768, escala 100%. Esc interrompe, e ao rodar de novo ele continua de onde parou. Com `--teste` ele executa só algumas sessões.

Os passos 2 e 4 guardam as características extraídas em CSV. Para refazer a extração, use `--recalcular`. No passo 4, `--sem-ablacao` pula a parte mais demorada.

As sessões dos bots já estão no repositório, então para reproduzir os resultados basta rodar os passos 2 e 4.

## Características

De cada sessão são extraídas 12 características (`caracteristicas_f.py`):

| Grupo | Características |
|---|---|
| Geométricas | `razao_trajetoria`, `desvio_maximo`, `curvatura_media` |
| Cinemáticas | `jerk_adimensional`, `n_submovimentos`, `razao_pico_media`, `entropia_velocidade` |
| Temporais | `residuo_fitts`, `instante_pico` |
| Aproximação e clique | `desaceleracao_final`, `dist_clique`, `tempo_parado` |

## Modelos e avaliação

Cada modelo é um Pipeline do scikit-learn: resíduo da lei de Fitts, winsorização, padronização e o classificador (`modelos_f.py`). O limiar de decisão é calibrado para rejeitar 5% dos humanos de treino (`fpr_alvo`), de modo que os dois modelos sejam comparados no mesmo ponto de operação.

A avaliação usa validação cruzada de 5 partições sobre os humanos. Em cada partição, o teste junta os humanos separados e as sessões dos bots. Bot é a classe positiva: TPR é a fração de bots rejeitados e FPR a fração de humanos rejeitados.

Os bots têm dois níveis de tempo. No T0 o intervalo entre pontos é fixo e o clique é imediato. No T1 o intervalo e a pausa antes do clique são sorteados das distribuições humanas. Os dois níveis são comparados uma vez, e o restante da análise usa só o T1.

Tabelas geradas em `trabalho_f/resultados/tabelas/`:

| Arquivo | Conteúdo |
|---|---|
| `resumo_modelos.csv` | média e desvio de cada métrica por modelo |
| `avaliacao_particoes.csv` | métricas por modelo e partição |
| `deteccao_familias.csv`, `deteccao_fatores.csv` | TPR e AUC por família, por forma e por perfil |
| `comparacao_niveis.csv`, `curva_roc_niveis.csv` | comparação entre T0 e T1 |
| `curva_roc.csv` | curva ROC média |
| `variacao_bots.csv` | métricas para diferentes proporções de bots no teste |
| `ablacao.csv`, `ablacao_familias.csv` | efeito de retirar cada característica ou grupo |

## Figuras

Cada script `figura_*_f.py` gera uma figura do texto em `trabalho_f/resultados/figuras/`, a partir das tabelas acima:

| Script | Figura |
|---|---|
| `figura_familias_f.py` | as 9 famílias de trajetórias |
| `figura_curvas_f.py` | curvas produzidas pela equação do gerador |
| `figura_comparacao_f.py` | trajetória humana ao lado das sintéticas |
| `figura_roc_f.py` | curva ROC dos dois modelos |
| `figura_escores_f.py` | distribuição das pontuações de humanos e bots |
| `figura_deteccao_familias_f.py` | TPR por família |
| `figura_ablacao_f.py` | resultado da ablação |

`descricao_humanos_f.py` gera a tabela descritiva das sessões humanas, e `trajetoria_xy_f.py` refaz a geração das trajetórias ponto a ponto em x e y para conferir com `gerador_f.py`.

## Demonstração

```
python trabalho_f/scripts/app_svm_f.py
python trabalho_f/scripts/app_floresta_f.py
```

Abrem a mesma interface da coleta e, depois do clique, mostram se a sessão foi aceita como humana ou rejeitada pelo modelo treinado. Enter faz uma nova tentativa e Esc sai.

## Configuração

Tudo que pode ser ajustado está em `trabalho_f/config_f.yaml`: semente, caminhos, número de sessões humanas, hiperparâmetros dos modelos, parâmetros da extração das características, do gerador e do replay.
