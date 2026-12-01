# CAPTCHA comportamental com modelos de uma classe

Código do meu Trabalho de Conclusão de Curso da graduação em Engenharia da Computação. O trabalho compara dois modelos de detecção de anomalias baseados em uma classe, SVM de Uma Classe e Floresta de Isolação, para separar humanos de bots usando apenas o movimento do mouse até o clique em um checkbox.

Os modelos são treinados só com sessões humanas. Os bots entram apenas no teste: são trajetórias sintéticas (3 formas e 3 perfis de velocidade, resultando em 9 famílias) executadas com o cursor real na mesma interface em que os humanos foram coletados.

## Instalação

Python 3.11 ou mais novo.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Como rodar

Todos os comandos são executados na terminal do repositório e os scripts estão na ordem do experimento

| Passo | Comando | O que faz |
|---|---|---|
| Coleta | `python data_collection.py` | Abre a interface e salva uma sessão em `captcha_data_f/` a cada clique no checkbox |
| Conferência | `python trabalho_f/scripts/verificar_sessoes_f.py` | Verifica a integridade das sessões e resume as distribuições |
| 0 | `python trabalho_f/scripts/00_estimar_parametros_f.py` | Estima nos humanos os parâmetros do gerador e salva `resultados/params_humanos.json` |
| 1 | `python trabalho_f/scripts/01_gerar_trajetorias_f.py` | Gera as trajetórias sintéticas das 9 famílias |
| 2 | `python trabalho_f/scripts/02_treinar_f.py` | Extrai as características dos humanos e treina os dois modelos |
| 3 | `python trabalho_f/scripts/03_bot_replay_f.py` | Executa as trajetórias na interface de coleta e salva as sessões dos bots |
| 4 | `python trabalho_f/scripts/04_avaliar_f.py` | Validação cruzada, detecção por família, variação da quantidade de bots e ablação |

## Demonstração

```
python trabalho_f/scripts/app_svm_f.py
python trabalho_f/scripts/app_floresta_f.py
```

Interface da coleta com cada modelo implementado, mostram se a sessão foi aceita como humana ou rejeitada pelo modelo treinado.

## Configuração

Tudo que pode ser ajustado está em `trabalho_f/config_f.yaml`: semente, caminhos, número de sessões humanas, hiperparâmetros dos modelos, parâmetros da extração das características, do gerador e do replay.
