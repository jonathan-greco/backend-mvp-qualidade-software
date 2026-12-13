"""Teste de desempenho do modelo embarcado na API.

Funciona como um portão de qualidade: se o .pkl do pipeline for substituído por um
modelo que não atinge os limiares abaixo, o teste falha e o modelo NÃO deve ser
implantado.

Para avaliar um modelo candidato sem substituir o arquivo oficial:
    Windows (PowerShell): $env:CAMINHO_PIPELINE="caminho/candidato.pkl"; pytest tests/test_modelos.py
    Linux/macOS:          CAMINHO_PIPELINE=caminho/candidato.pkl pytest tests/test_modelos.py

Executar: pytest tests/test_modelos.py
"""
import numpy as np
import pytest

from model import (
    CAMINHO_DADOS_TESTE, CAMINHO_MODELO, CAMINHO_PIPELINE, CAMINHO_PREPROCESSADOR,
    Avaliador, Carregador, Model, Pipeline, PreProcessador,
)

# ---------------------------------------------------------------------------
# Requisitos de desempenho (limiares)
# Valores do modelo atual no conjunto de teste: acurácia 0,736 | F1-macro 0,469 |
# linha base (sempre "Moderate") 0,553. Os limiares deixam uma pequena margem.
# ---------------------------------------------------------------------------
# Acerto geral mínimo.
ACURACIA_MINIMA = 0.70
# As classes são desbalanceadas: o F1-macro dá o mesmo peso às 4 classes e cai se
# o modelo deixar de reconhecer as minoritárias (Low e Critical).
F1_MACRO_MINIMO = 0.45
# O modelo precisa superar, com folga, quem sempre chuta a classe mais comum.
GANHO_MINIMO_SOBRE_LINHA_BASE = 0.10


@pytest.fixture(scope="module")
def dados_teste():
    """Conjunto de teste exportado pelo notebook (nunca usado no treino)."""
    dataset = Carregador().carregar_dados(CAMINHO_DADOS_TESTE)
    return PreProcessador().separar_atributos_alvo(dataset)


@pytest.fixture(scope="module")
def pipeline_embarcado():
    """Pipeline lido do mesmo caminho que a API usa."""
    return Pipeline().carrega_pipeline(CAMINHO_PIPELINE)


@pytest.fixture(scope="module")
def metricas(pipeline_embarcado, dados_teste):
    X, y = dados_teste
    return Avaliador().avaliar(pipeline_embarcado, X, y)


def test_acuracia_minima(metricas):
    assert metricas["acuracia"] >= ACURACIA_MINIMA, (
        f"Acurácia {metricas['acuracia']:.3f} abaixo do mínimo {ACURACIA_MINIMA}"
    )


def test_f1_macro_minimo(metricas):
    assert metricas["f1_macro"] >= F1_MACRO_MINIMO, (
        f"F1-macro {metricas['f1_macro']:.3f} abaixo do mínimo {F1_MACRO_MINIMO}"
    )


def test_ganho_sobre_linha_base(metricas, dados_teste):
    _, y = dados_teste
    linha_base = Avaliador().acuracia_linha_base(y)
    ganho = metricas["acuracia"] - linha_base
    assert ganho >= GANHO_MINIMO_SOBRE_LINHA_BASE, (
        f"Ganho de {ganho:.3f} sobre a linha base ({linha_base:.3f}) "
        f"abaixo do mínimo {GANHO_MINIMO_SOBRE_LINHA_BASE}"
    )


def test_preve_apenas_classes_esperadas(pipeline_embarcado, dados_teste):
    X, _ = dados_teste
    classes_previstas = set(pipeline_embarcado.predict(X))
    assert classes_previstas <= set(PreProcessador.CLASSES), (
        f"Classes inesperadas: {classes_previstas - set(PreProcessador.CLASSES)}"
    )


def test_modelo_e_preprocessador_coerentes_com_pipeline(pipeline_embarcado, dados_teste):
    """O modelo e o pré-processador exportados separadamente devem prever o mesmo que o pipeline."""
    X, _ = dados_teste
    preprocessador = Model().carrega_modelo(CAMINHO_PREPROCESSADOR)
    modelo = Model()
    modelo.carrega_modelo(CAMINHO_MODELO)

    predicoes_separadas = modelo.preditor(preprocessador.transform(X))
    predicoes_pipeline = pipeline_embarcado.predict(X)
    assert np.array_equal(predicoes_separadas, predicoes_pipeline)


def test_preparar_form_gera_entrada_valida(pipeline_embarcado):
    """Uma observação no formato da API vira um DataFrame que o pipeline aceita."""
    form = {
        "orbital_sector": "South Atlantic Anomaly (SAA)",
        "solar_cycle_phase": "Rising Activity Phase",
        "geomagnetic_field_strength_nt": 24000.0,
        "pole_shift_velocity_km_yr": 37.5,
        "monthly_satellite_glitches": 6,
        "gps_signal_deviation_meters": 6.5,
        "solar_radiation_flux_index": 70.0,
        "grid_vulnerability_score": 65.0,
    }
    X_input = PreProcessador().preparar_form(form)
    assert list(X_input.columns) == PreProcessador.ATRIBUTOS
    assert pipeline_embarcado.predict(X_input)[0] in PreProcessador.CLASSES
