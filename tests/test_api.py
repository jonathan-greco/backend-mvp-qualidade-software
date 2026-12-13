"""Testes das rotas da API.

Usam o cliente de teste do Flask e um banco temporário (veja conftest.py).
Executar: pytest tests/test_api.py
"""
import pytest

from model import CAMINHO_DADOS_TESTE, Carregador, PreProcessador
from schemas.observacao_schema import FASES_CICLO_SOLAR, SETORES_ORBITAIS


# --- Documentação e opções -------------------------------------------------

@pytest.mark.parametrize("rota", ["/", "/docs"])
def test_redireciona_para_documentacao(client, rota):
    resposta = client.get(rota)
    assert resposta.status_code == 302
    assert resposta.location.endswith("/openapi/swagger")


def test_atalhos_nao_aparecem_no_swagger(client):
    rotas_documentadas = client.get("/openapi/openapi.json").get_json()["paths"]
    assert "/" not in rotas_documentadas
    assert "/docs" not in rotas_documentadas


def test_opcoes_lista_valores_aceitos(client):
    resposta = client.get("/opcoes")
    assert resposta.status_code == 200
    dados = resposta.get_json()
    assert dados["orbital_sector"] == list(SETORES_ORBITAIS)
    assert dados["solar_cycle_phase"] == list(FASES_CICLO_SOLAR)
    assert dados["risk_level"] == PreProcessador.CLASSES
    assert dados["limites"]["grid_vulnerability_score"] == {"minimo": 0, "maximo": 100}


def test_cors_liberado_para_front_end(client):
    resposta = client.get("/observacoes", headers={"Origin": "http://localhost:3000"})
    assert resposta.headers.get("Access-Control-Allow-Origin") in ("*", "http://localhost:3000")


# --- Cadastro e predição ---------------------------------------------------

def test_lista_vazia(client):
    resposta = client.get("/observacoes")
    assert resposta.status_code == 200
    assert resposta.get_json() == {"observacoes": []}


def test_cadastra_observacao_com_predicao(client, observacao_valida):
    resposta = client.post("/observacao", json=observacao_valida)
    assert resposta.status_code == 200
    dados = resposta.get_json()
    for campo, valor in observacao_valida.items():
        assert dados[campo] == valor
    assert dados["risk_level"] in PreProcessador.CLASSES
    assert "id" in dados and "data_insercao" in dados


def test_predicao_da_api_igual_a_do_pipeline(client):
    """Uma linha do conjunto de teste, enviada pela API, recebe a mesma classe que o pipeline dá direto."""
    from app import modelo

    preprocessador = PreProcessador()
    X, _ = preprocessador.separar_atributos_alvo(Carregador().carregar_dados(CAMINHO_DADOS_TESTE))
    for indice in range(5):
        linha = X.iloc[[indice]]
        corpo = {coluna.lower(): valor.item() if hasattr(valor, "item") else valor
                 for coluna, valor in linha.iloc[0].items()}
        corpo["identificador"] = f"SAT-CSV-{indice}"

        resposta = client.post("/observacao", json=corpo)
        assert resposta.status_code == 200
        assert resposta.get_json()["risk_level"] == modelo.predict(linha)[0]


def test_identificador_repetido_retorna_409(client, observacao_valida):
    client.post("/observacao", json=observacao_valida)
    resposta = client.post("/observacao", json=observacao_valida)
    assert resposta.status_code == 409
    assert "já existe" in resposta.get_json()["message"]


def test_lista_observacoes_cadastradas(client, observacao_valida):
    client.post("/observacao", json=observacao_valida)
    client.post("/observacao", json={**observacao_valida, "identificador": "SAT-TESTE-002"})
    resposta = client.get("/observacoes")
    identificadores = [o["identificador"] for o in resposta.get_json()["observacoes"]]
    assert identificadores == ["SAT-TESTE-001", "SAT-TESTE-002"]


# --- Validação dos dados de entrada (422) ----------------------------------

@pytest.mark.parametrize("alteracao, campo_com_erro", [
    ({"orbital_sector": "Órbita de Marte"}, "orbital_sector"),
    ({"solar_cycle_phase": "Fase inexistente"}, "solar_cycle_phase"),
    ({"grid_vulnerability_score": 150}, "grid_vulnerability_score"),
    ({"geomagnetic_field_strength_nt": -1}, "geomagnetic_field_strength_nt"),
    ({"monthly_satellite_glitches": "muitos"}, "monthly_satellite_glitches"),
    ({"identificador": ""}, "identificador"),
])
def test_dado_invalido_retorna_422(client, observacao_valida, alteracao, campo_com_erro):
    resposta = client.post("/observacao", json={**observacao_valida, **alteracao})
    assert resposta.status_code == 422
    dados = resposta.get_json()
    assert dados["message"] == "Dados inválidos"
    assert campo_com_erro in [detalhe["campo"] for detalhe in dados["detalhes"]]


def test_campo_faltando_retorna_422(client, observacao_valida):
    observacao_valida.pop("solar_radiation_flux_index")
    resposta = client.post("/observacao", json=observacao_valida)
    assert resposta.status_code == 422
    assert "solar_radiation_flux_index" in [d["campo"] for d in resposta.get_json()["detalhes"]]


def test_dado_invalido_nao_e_salvo(client, observacao_valida):
    client.post("/observacao", json={**observacao_valida, "grid_vulnerability_score": 150})
    assert client.get("/observacoes").get_json() == {"observacoes": []}


# --- Busca e remoção -------------------------------------------------------

def test_busca_observacao_existente(client, observacao_valida):
    client.post("/observacao", json=observacao_valida)
    resposta = client.get("/observacao", query_string={"identificador": "SAT-TESTE-001"})
    assert resposta.status_code == 200
    assert resposta.get_json()["identificador"] == "SAT-TESTE-001"


def test_busca_observacao_inexistente_retorna_404(client):
    resposta = client.get("/observacao", query_string={"identificador": "NAO-EXISTE"})
    assert resposta.status_code == 404
    assert "não encontrada" in resposta.get_json()["message"]


def test_busca_sem_identificador_retorna_422(client):
    resposta = client.get("/observacao")
    assert resposta.status_code == 422


def test_remove_observacao(client, observacao_valida):
    client.post("/observacao", json=observacao_valida)
    resposta = client.delete("/observacao", query_string={"identificador": "SAT-TESTE-001"})
    assert resposta.status_code == 200
    assert "removida com sucesso" in resposta.get_json()["message"]
    assert client.get("/observacao", query_string={"identificador": "SAT-TESTE-001"}).status_code == 404


def test_remove_observacao_inexistente_retorna_404(client):
    resposta = client.delete("/observacao", query_string={"identificador": "NAO-EXISTE"})
    assert resposta.status_code == 404
