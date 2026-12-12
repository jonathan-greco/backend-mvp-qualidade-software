# Satellite Geomagnetic Risk – Classificação de Risco com Machine Learning

MVP da Pós-Graduação em Engenharia de Software (PUC-Rio). Este repositório reúne, na pasta
`MachineLearning/`, o processo de criação de um modelo de classificação em Python com
Scikit-Learn. Em etapas futuras, o mesmo repositório receberá a API (back-end) que consome o
modelo exportado.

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
backend-mvp-qualidade-software/
├── MachineLearning/
│   ├── data/        # dataset original e conjuntos de teste exportados (X_test, y_test)
│   ├── models/      # modelos treinados (.pkl)
│   ├── notebooks/   # notebook do Colab com o processo completo
│   ├── pipelines/   # pipeline completo (pré-processamento + modelo) exportado (.pkl)
│   └── scalers/     # scalers/transformadores ajustados no treino (.pkl)
├── requirements.txt
└── README.md
```

## Como executar

**Google Colab (recomendado):** abra o notebook em `MachineLearning/notebooks/` pelo Colab e use
*Ambiente de execução > Executar tudo*. O notebook roda do início ao fim sem ajustes.

**Localmente:**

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
7. Exportação do modelo, do scaler e do pipeline
