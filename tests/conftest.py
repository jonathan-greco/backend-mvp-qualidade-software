"""Configuração compartilhada dos testes.

Os testes da API usam um banco SQLite temporário, separado do banco real em
database/. A variável DATABASE_URL precisa ser definida ANTES de importar o pacote
model, porque é na importação que a conexão com o banco é criada.
"""
import os
import shutil
import tempfile

import pytest

PASTA_BANCO_TESTE = tempfile.mkdtemp(prefix="banco_teste_")
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(PASTA_BANCO_TESTE, 'teste.sqlite3')}"

from app import app as aplicacao  # noqa: E402  (import depois de definir DATABASE_URL)
from model import Observacao, Session, engine  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def remover_banco_teste():
    """Apaga o banco temporário ao final da execução."""
    yield
    engine.dispose()
    shutil.rmtree(PASTA_BANCO_TESTE, ignore_errors=True)


@pytest.fixture
def client():
    """Cliente de teste do Flask, com a tabela de observações vazia a cada teste."""
    with Session() as session:
        session.query(Observacao).delete()
        session.commit()
    aplicacao.config["TESTING"] = True
    with aplicacao.test_client() as cliente:
        yield cliente


@pytest.fixture
def observacao_valida():
    """Observação válida no formato do corpo do POST /observacao."""
    return {
        "identificador": "SAT-TESTE-001",
        "orbital_sector": "South Atlantic Anomaly (SAA)",
        "solar_cycle_phase": "Rising Activity Phase",
        "geomagnetic_field_strength_nt": 24000.0,
        "pole_shift_velocity_km_yr": 37.5,
        "monthly_satellite_glitches": 6,
        "gps_signal_deviation_meters": 6.5,
        "solar_radiation_flux_index": 70.0,
        "grid_vulnerability_score": 65.0,
    }
