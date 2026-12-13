"""Pacote model: classes de Machine Learning e do banco de dados.

Os caminhos dos artefatos ficam aqui, num único lugar, para que a API e os testes
usem exatamente os mesmos arquivos.
"""
import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from model.base import Base
from model.observacao import Observacao
from model.carregador import Carregador
from model.preprocessador import PreProcessador
from model.modelo import Model
from model.pipeline import Pipeline
from model.avaliador import Avaliador

# Raiz do repositório (pasta acima de model/), para funcionar de qualquer diretório
RAIZ_PROJETO = Path(__file__).resolve().parent.parent
PASTA_ML = RAIZ_PROJETO / "MachineLearning"

# Pipeline embarcado na API. A variável de ambiente CAMINHO_PIPELINE permite avaliar
# um modelo candidato com o teste de desempenho ANTES de substituir o arquivo oficial.
CAMINHO_PIPELINE = Path(os.environ.get(
    "CAMINHO_PIPELINE", PASTA_ML / "pipelines" / "satellite_risk_pipeline.pkl"
))
CAMINHO_MODELO = PASTA_ML / "models" / "satellite_risk_classifier.pkl"
CAMINHO_PREPROCESSADOR = PASTA_ML / "scalers" / "satellite_risk_preprocessor.pkl"
CAMINHO_DADOS_TESTE = PASTA_ML / "data" / "test_dataset_satellite_risk.csv"

# Banco de dados SQLite. A variável DATABASE_URL permite usar outro banco (por exemplo, nos testes).
PASTA_BANCO = RAIZ_PROJETO / "database"
DATABASE_URL = os.environ.get("DATABASE_URL")
if DATABASE_URL is None:
    PASTA_BANCO.mkdir(exist_ok=True)
    DATABASE_URL = f"sqlite:///{(PASTA_BANCO / 'observacoes.sqlite3').as_posix()}"

engine = create_engine(DATABASE_URL, echo=False)
Session = sessionmaker(bind=engine)

# Cria o banco e as tabelas, caso ainda não existam
Base.metadata.create_all(engine)
