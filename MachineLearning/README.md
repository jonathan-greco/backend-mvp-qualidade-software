# Modelo Classificação de Risco com Machine Learning

Projeto de Machine Learning do MVP da Pós-Graduação em Engenharia de Software (PUC-Rio). Esta pasta
reúne o processo de criação de um modelo de classificação em Python com Scikit-Learn. O back-end que
carrega o modelo exportado fica na raiz do repositório; veja o [README principal](../README.md).

## Problema

Classificar o nível de risco geomagnético de uma observação de telemetria de satélite
(`Risk_Level_Target`: **Low**, **Moderate**, **High**, **Critical**) a partir de variáveis de
clima espacial, como intensidade do campo geomagnético, desvio de sinal GPS e fluxo de radiação solar.

## Dataset

- **Nome:** Satellite Geomagnetic Risk & Anomalies (2027)
- **Fonte:** [Kaggle – muhammadahmeddata](https://www.kaggle.com/datasets/muhammadahmeddata/satellite-geomagnetic-risk-and-anomalies-2027/data)
- **Licença:** Apache 2.0
- **Arquivo:** `MachineLearning/data/global_satellite_geomagnetic_risk_2027.csv`
- **Tamanho:** 15.000 linhas × 11 colunas, sem valores ausentes e sem linhas duplicadas
- **Natureza:** dados sintéticos com base física, com ruído gaussiano proposital e sobreposição entre classes

| Classe | Registros | % |
| --- | ---: | ---: |
| Moderate | 8.288 | 55,3% |
| High | 4.852 | 32,3% |
| Low | 1.119 | 7,5% |
| Critical | 741 | 4,9% |

As classes são desbalanceadas, então o projeto usa holdout e validação cruzada estratificados e
reporta F1-macro além da acurácia.

O notebook carrega o dataset pela URL raw deste repositório, sem nenhuma configuração:

```
https://raw.githubusercontent.com/jonathan-greco/backend-mvp-qualidade-software/main/MachineLearning/data/global_satellite_geomagnetic_risk_2027.csv
```

## Estrutura

```
MachineLearning/
├── data/        # dataset original e conjuntos de teste exportados (X_test, y_test)
├── models/      # modelos treinados (.pkl)
├── notebooks/   # notebook do Colab com o processo completo
├── pipelines/   # pipeline completo (pré-processamento + modelo) exportado (.pkl)
├── scalers/     # scalers/transformadores ajustados no treino (.pkl)
└── README.md
```

As dependências ficam no `requirements.txt` da raiz do repositório, compartilhado com o back-end.

## Como executar

**Acessar via Google Colab**
[https://colab.research.google.com/github/jonathan-greco/backend-mvp-qualidade-software/blob/main/MachineLearning/notebooks/satellite_risk_classification.ipynb](https://colab.research.google.com/github/jonathan-greco/backend-mvp-qualidade-software/blob/main/MachineLearning/notebooks/satellite_risk_classification.ipynb)

Abra o notebook pelo botão acima e use *Ambiente de execução > Executar tudo*. Ele roda do início ao fim
sem ajustes (cerca de 2 minutos) e grava os artefatos em `/content/MachineLearning`, de onde podem ser
baixados pelo painel de arquivos.

**Acessar Localmente**, a partir da raiz do repositório:

> [!IMPORTANT]
> **Use Python 3.13** (testado com o **Python 3.13.14**; mínimo 3.12). O `scikit-learn==1.10.0`, usado para
> exportar os `.pkl`, não instala em versões inferiores. Confira com `python --version`.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook MachineLearning/notebooks
```

## Etapas do notebook

1. Carga dos dados e análise exploratória
2. Separação treino/teste (holdout estratificado, 80/20)
3. Transformação dos dados (padronização e normalização) em pipelines
4. Modelagem com KNN, Árvore de Classificação, Naive Bayes e SVM, com validação cruzada
5. Otimização de hiperparâmetros (GridSearchCV)
6. Avaliação e comparação dos modelos no conjunto de teste
7. Exportação do modelo, do scaler e do pipeline vencedor, e do melhor pipeline de cada algoritmo
8. Simulação com dados não vistos, carregando o pipeline exportado

## Resultados

O melhor modelo, escolhido pela F1-macro na validação cruzada, foi uma **Árvore de Classificação**
(`max_depth=10`, `min_samples_leaf=30`, atributos numéricos sem escala).

| Métrica | Validação cruzada (treino) | Conjunto de teste |
| --- | ---: | ---: |
| F1-macro | 0,480 | 0,469 |
| Acurácia | 0,742 | 0,736 |

Comparação dos quatro algoritmos otimizados no conjunto de teste:

| Algoritmo | Transformação numérica | F1-macro (CV) | F1-macro (teste) | Acurácia (teste) |
| --- | --- | ---: | ---: | ---: |
| Árvore (CART) | original | 0,480 | 0,469 | 0,736 |
| SVM | padronizada | 0,433 | 0,422 | 0,710 |
| Naive Bayes | original | 0,426 | 0,426 | 0,594 |
| KNN | padronizada | 0,393 | 0,395 | 0,630 |

As classes *Moderate* e *High* são bem reconhecidas. *Low* e *Critical* têm precisão alta, mas recall
baixo. O dataset tem ruído e sobreposição entre classes propositais, o que limita o desempenho.

## Artefatos exportados

| Arquivo | Conteúdo |
| --- | --- |
| `MachineLearning/pipelines/satellite_risk_pipeline.pkl` | Pipeline completo (pré-processamento + modelo), para uso no back-end |
| `MachineLearning/models/satellite_risk_classifier.pkl` | Classificador treinado |
| `MachineLearning/scalers/satellite_risk_preprocessor.pkl` | Pré-processador ajustado (one-hot + scaler) |
| `MachineLearning/pipelines/satellite_risk_knn_pipeline.pkl` | Melhor pipeline otimizado do KNN, para comparação nos testes do back-end |
| `MachineLearning/pipelines/satellite_risk_nb_pipeline.pkl` | Melhor pipeline otimizado do Naive Bayes, para comparação nos testes do back-end |
| `MachineLearning/pipelines/satellite_risk_svm_pipeline.pkl` | Melhor pipeline otimizado do SVM, para comparação nos testes do back-end |
| `MachineLearning/data/*_satellite_risk.csv` | Conjunto de teste (`X_test`, `y_test`, `test_dataset`) |

Os `.pkl` foram gerados com `scikit-learn==1.10.0`; use a mesma versão para carregá-los.

## Autor

* Jonathan Greco Leite [@jonathan-greco](https://www.github.com/jonathan-greco)

Repositório do projeto MVP da disciplina de Qualidade de Software (Back-End e Machine Learning) de Pós-graduação de Engenharia de Software, em 2026, da PUC-Rio.