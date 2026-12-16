# API Telemetria Geomagnética de Classificação de Riscos com Machine Learning

MVP da Pós-Graduação em Engenharia de Software (PUC-Rio). Este repositório reúne dois projetos que
trabalham juntos:

| Projeto | Pasta | O que faz |
| --- | --- | --- |
| Machine Learning | [`MachineLearning/`](MachineLearning/README.md) | Notebook do Colab que treina, compara e exporta o modelo de classificação |
| Back-end | raiz do repositório | API REST em Flask que carrega o modelo exportado e classifica novas observações |

O modelo prevê o nível de risco geomagnético de uma observação de telemetria de satélite
(**Low**, **Moderate**, **High** ou **Critical**). Os detalhes do dataset, do treinamento e dos
resultados estão no [README do Machine Learning](MachineLearning/README.md).

> [!IMPORTANTE]
> **Use Python 3.13** (o projeto foi desenvolvido e testado com o **Python 3.13.14**). A versão mínima é a
> 3.12, exigida pelo `scikit-learn==1.10.0`, que também foi usado para exportar os `.pkl`. Com Python 3.11
> ou inferior, o `pip install -r requirements.txt` falha. Confira a sua versão com `python --version`.

## Back-end

A API carrega o pipeline exportado em `MachineLearning/pipelines/satellite_risk_pipeline.pkl`
(pré-processamento + modelo), que fica embarcado no back-end. Ela recebe os dados de uma nova
observação, devolve a classe prevista em JSON e guarda o resultado num banco SQLite. A API foi
pensada para ser consumida por um front-end separado.

### Rotas

| Método | Rota | O que faz | Respostas |
| --- | --- | --- | --- |
| GET | `/` e `/docs` | Atalhos que redirecionam para o Swagger em `/openapi/swagger` (não aparecem no Swagger) | 302 |
| GET | `/opcoes` | Setores orbitais, fases do ciclo solar, níveis de risco e limites numéricos aceitos | 200 |
| GET | `/observacoes` | Lista as observações classificadas | 200 |
| POST | `/observacao` | Classifica o risco de uma nova observação e a salva | 200, 409, 422 |
| GET | `/observacao?identificador=` | Busca uma observação | 200, 404, 422 |
| DELETE | `/observacao?identificador=` | Remove uma observação | 200, 404, 422 |

Exemplo de corpo do `POST /observacao`:

```json
{
  "identificador": "SAT-042-2027-03",
  "orbital_sector": "South Atlantic Anomaly (SAA)",
  "solar_cycle_phase": "Rising Activity Phase",
  "geomagnetic_field_strength_nt": 24000.0,
  "pole_shift_velocity_km_yr": 37.5,
  "monthly_satellite_glitches": 6,
  "gps_signal_deviation_meters": 6.5,
  "solar_radiation_flux_index": 70.0,
  "grid_vulnerability_score": 65.0
}
```

A resposta repete os campos e acrescenta `id`, `risk_level` (a classe prevista) e `data_insercao`.

### Integração com um front-end

A API foi preparada para ser consumida por um front-end em outro projeto:

- **CORS liberado**, para que uma página em outra porta ou domínio chame a API pelo navegador.
- **Entrada e saída em JSON**, com os mesmos nomes de campo.
- **Erros sempre no formato** `{"message": "...", "detalhes": [...]}`. Dados inválidos (categoria fora da
  lista, número fora dos limites, campo faltando) voltam com status 422 e um item em `detalhes` para cada
  campo com problema.
- **`GET /opcoes`** devolve os valores aceitos, para o front-end montar listas de seleção e validar os
  campos sem repetir essas regras.

## Estrutura

```
backend-mvp-qualidade-software/
├── MachineLearning/    # projeto de ML: dados, notebook e artefatos .pkl dos 4 algoritmos (tem README próprio)
├── model/              # classes de ML (Carregador, PreProcessador, Model, Pipeline, Avaliador)
│                       # e do banco (Base, Observacao); configura o SQLite
├── schemas/            # schemas pydantic: validação das requisições e documentação OpenAPI
├── tests/              # testes automatizados (pytest)
│   ├── conftest.py     # fixtures: cliente Flask e banco de teste temporário
│   ├── test_api.py     # testes das rotas da API
│   └── test_modelos.py # teste de desempenho do modelo
├── .python-version     # versão do Python do projeto (3.13)
├── app.py              # API Flask: rotas e carga do pipeline
├── logger.py           # configuração de logs (console e pasta log/)
├── pytest.ini          # configuração do pytest
├── requirements.txt    # dependências do ML e do back-end
└── README.md
```

As pastas `database/` e `log/` são criadas ao executar a API e não vão para o repositório.

## Instalação

Requisito: **Python 3.13** (mínimo 3.12), conforme o aviso no início deste README. No Windows, se houver
mais de uma versão instalada, crie o ambiente com `py -3.13 -m venv .venv`.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

O mesmo ambiente serve para rodar o notebook localmente, a API e os testes.

### Execução da API

Com o ambiente instalado, abra um terminal no diretório localizado o repositório e execute o seguinte comando:

```bash
flask --app app run
```

outra forma de executar

```bash
python -m flask --app app run
```

A API sobe em [http://127.0.0.1:5000](http://127.0.0.1:5000).
A documentação com o  Swagger fica em [http://127.0.0.1:5000/openapi/swagger](http://127.0.0.1:5000/openapi/swagger)

O banco SQLite é criado automaticamente em `database/observacoes.sqlite3`.

## Teste de desempenho do modelo

O arquivo `tests/test_modelos.py` garante que o modelo embarcado atende aos requisitos de desempenho.
Ele carrega o pipeline pelo mesmo caminho que a API usa e o avalia no conjunto de teste exportado pelo
notebook (`MachineLearning/data/test_dataset_satellite_risk.csv`, 3.000 registros nunca usados no treino).

| Métrica | Por que usar | Modelo atual | Limiar |
| --- | --- | ---: | ---: |
| Acurácia | Acerto geral | 0,736 | ≥ 0,70 |
| F1-macro | Dá o mesmo peso às 4 classes; cai se o modelo ignorar as minoritárias (Low e Critical) | 0,469 | ≥ 0,45 |
| Ganho sobre a linha base | O modelo precisa superar quem sempre responde a classe mais comum (55,3%) | +0,183 | ≥ +0,10 |

Os testes também conferem que o pipeline só prevê as 4 classes esperadas, que o modelo e o
pré-processador exportados separadamente são coerentes com o pipeline e que uma entrada no formato da
API é aceita.

```bash
pytest
```

**Se o modelo for substituído**, rode o teste antes de implantar. Um modelo que não atinja algum limiar
faz o teste falhar e não deve ser implantado. Para avaliar um candidato sem trocar o arquivo oficial,
aponte a variável `CAMINHO_PIPELINE` para ele:

```bash
# Windows (PowerShell)
$env:CAMINHO_PIPELINE="C:\caminho\candidato.pkl"; pytest tests/test_modelos.py
# Linux/macOS
CAMINHO_PIPELINE=caminho/candidato.pkl pytest tests/test_modelos.py
```

Exemplo: um SVM sem ajuste de pesos tem acurácia de 0,72 e passaria num teste só de acurácia. Mas ele quase
não reconhece as classes minoritárias, fica com F1-macro de 0,38 e é barrado.

### Comparação dos 4 algoritmos

O notebook também exporta o melhor pipeline otimizado de cada um dos outros algoritmos (KNN, Naive Bayes e
SVM), em `MachineLearning/pipelines/`. O teste `test_algoritmo_atende_requisitos` avalia os quatro contra os
**mesmos limiares**:

| Algoritmo | Arquivo | Acurácia | F1-macro | Ganho sobre a linha base | Resultado |
| --- | --- | ---: | ---: | ---: | --- |
| Árvore (CART) | `satellite_risk_pipeline.pkl` | 0,736 | 0,469 | +0,183 | Aprovado (embarcado na API) |
| SVM | `satellite_risk_svm_pipeline.pkl` | 0,710 | 0,422 | +0,157 | Reprovado (F1-macro) |
| Naive Bayes | `satellite_risk_nb_pipeline.pkl` | 0,594 | 0,426 | +0,041 | Reprovado (acurácia, F1-macro e ganho) |
| KNN | `satellite_risk_knn_pipeline.pkl` | 0,630 | 0,395 | +0,077 | Reprovado (acurácia, F1-macro e ganho) |

Os reprovados estão marcados como falha esperada (`xfail`): o `pytest` os mostra como `XFAIL`, o que
documenta que esses modelos seriam barrados se alguém tentasse implantá-los. Se um deles passar a atender
aos requisitos depois de um novo treino, o teste acusa falha (`XPASS` estrito), para que a escolha do
modelo seja revista. Para ver os motivos no resumo, rode `pytest -rxX`.

## Testes da API

O arquivo `tests/test_api.py` testa as rotas com o cliente de teste do Flask, sem precisar subir o servidor.
Os testes usam um banco SQLite temporário, criado no início e apagado no fim, então o banco real em
`database/` não é alterado.

| O que é testado | Resultado esperado |
| --- | --- |
| `/` e `/docs` | Redirecionam para o Swagger (302) |
| `GET /opcoes` | Devolve os 7 setores, as 4 fases, as 4 classes e os limites (200) |
| CORS | Resposta com `Access-Control-Allow-Origin` para outra origem |
| Cadastro válido | Salva e devolve `risk_level` entre as 4 classes (200) |
| Predição pela API | Igual à do pipeline para 5 linhas do conjunto de teste |
| Identificador repetido | 409 |
| Setor ou fase inexistente, número fora do limite, texto em campo numérico, identificador vazio, campo faltando | 422, com o campo em `detalhes`, sem salvar nada |
| Busca e remoção | 200 para observação existente e 404 para inexistente |

Para rodar todos os testes (modelo e API) na raiz do repositório:

```bash
pytest
```

Para rodar só uma parte: `pytest tests/test_api.py` ou `pytest tests/test_modelos.py`.

## Autor

* Jonathan Greco Leite [@jonathan-greco](https://www.github.com/jonathan-greco)

Repositório do projeto MVP da disciplina de Qualidade de Software (Back-End e Machine Learning) de Pós-graduação de Engenharia de Software, em 2026, da PUC-Rio.