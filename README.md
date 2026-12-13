# Satellite Geomagnetic Risk – API de Classificação de Risco

MVP da Pós-Graduação em Engenharia de Software (PUC-Rio). Este repositório reúne dois projetos que
trabalham juntos:

| Projeto | Pasta | O que faz |
| --- | --- | --- |
| Machine Learning | [`MachineLearning/`](MachineLearning/README.md) | Notebook do Colab que treina, compara e exporta o modelo de classificação |
| Back-end | raiz do repositório | API REST em Flask que carrega o modelo exportado e classifica novas observações |

O modelo prevê o nível de risco geomagnético de uma observação de telemetria de satélite
(**Low**, **Moderate**, **High** ou **Critical**). Os detalhes do dataset, do treinamento e dos
resultados estão no [README do Machine Learning](MachineLearning/README.md).

## Back-end

A API carrega o pipeline exportado em `MachineLearning/pipelines/satellite_risk_pipeline.pkl`
(pré-processamento + modelo), que fica embarcado no back-end. Ela recebe os dados de uma nova
observação, devolve a classe prevista em JSON e guarda o resultado num banco SQLite. A API foi
pensada para ser consumida por um front-end separado.

> **Em construção.** Esta seção será completada a cada etapa: rotas, schemas, banco de dados e testes.

## Estrutura

```
backend-mvp-qualidade-software/
├── MachineLearning/   # projeto de ML: dados, notebook e artefatos .pkl (tem README próprio)
├── logger.py          # configuração de logs (console e pasta log/)
├── requirements.txt   # dependências do ML e do back-end
└── README.md
```

As pastas `database/` e `log/` são criadas ao executar a API e não vão para o repositório.

## Instalação

É necessário **Python 3.12 ou mais novo**, exigido pelo `scikit-learn==1.10.0`, a mesma versão
usada para exportar os `.pkl`.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

O mesmo ambiente serve para rodar o notebook localmente e, nas próximas etapas, a API e os testes.
