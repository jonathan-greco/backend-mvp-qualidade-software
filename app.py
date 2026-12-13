"""API de classificação de risco geomagnético de satélites.

Executar: flask --app app run   (ou: python app.py)
Documentação: http://127.0.0.1:5000/openapi
"""
import json

from flask import jsonify, make_response, redirect
from flask_cors import CORS
from flask_openapi3 import Info, OpenAPI, Tag
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from logger import logger
from model import CAMINHO_PIPELINE, Observacao, Pipeline, PreProcessador, Session
from schemas import (
    ErrorSchema, ListagemObservacoesSchema, MensagemSchema, ObservacaoBuscaSchema,
    ObservacaoSchema, ObservacaoViewSchema, OpcoesSchema,
    apresenta_observacao, apresenta_observacoes, apresenta_opcoes,
)


def resposta_erro_validacao(erro: ValidationError):
    """Devolve os erros de validação no mesmo formato dos demais erros: {"message": ...}."""
    detalhes = [
        {"campo": ".".join(str(parte) for parte in e["loc"]), "erro": e["msg"]}
        for e in json.loads(erro.json())
    ]
    return make_response(jsonify(message="Dados inválidos", detalhes=detalhes), 422)


info = Info(title="API de Risco Geomagnético de Satélites", version="1.0.0")
app = OpenAPI(__name__, info=info, validation_error_callback=resposta_erro_validacao)
app.json.ensure_ascii = False  # acentos legíveis no JSON
app.json.sort_keys = False     # mantém a ordem dos campos dos schemas
CORS(app)  # permite que um front-end separado (outra origem) consuma a API

# O pipeline (pré-processamento + modelo) é carregado uma única vez, quando a API sobe
preprocessador = PreProcessador()
modelo = Pipeline().carrega_pipeline(CAMINHO_PIPELINE)
logger.info(f"Pipeline carregado de {CAMINHO_PIPELINE}")

opcoes_tag = Tag(name="Opções", description="Valores aceitos pela API, para montar formulários")
observacao_tag = Tag(
    name="Observação",
    description="Classificação de risco, consulta e remoção de observações de satélites",
)


# Atalhos para a documentação: doc_ui=False os esconde do Swagger,
# porque não fazem parte das rotas de negócio da API.
@app.get("/", doc_ui=False)
def home():
    """Redireciona para a documentação da API."""
    return redirect("/openapi/swagger")


@app.get("/docs", doc_ui=False)
def docs():
    """Redireciona para a documentação Swagger em /openapi/swagger."""
    return redirect("/openapi/swagger")


@app.get("/opcoes", tags=[opcoes_tag], responses={"200": OpcoesSchema})
def get_opcoes():
    """Lista os setores orbitais, as fases do ciclo solar, os níveis de risco e os limites numéricos aceitos."""
    return apresenta_opcoes(), 200


@app.get("/observacoes", tags=[observacao_tag], responses={"200": ListagemObservacoesSchema})
def get_observacoes():
    """Lista todas as observações classificadas."""
    with Session() as session:
        observacoes = session.query(Observacao).order_by(Observacao.id).all()
        logger.debug(f"{len(observacoes)} observações encontradas")
        return apresenta_observacoes(observacoes), 200


@app.post(
    "/observacao",
    tags=[observacao_tag],
    responses={"200": ObservacaoViewSchema, "400": ErrorSchema, "409": ErrorSchema, "422": ErrorSchema},
)
def post_observacao(body: ObservacaoSchema):
    """Classifica o nível de risco de uma nova observação e a salva na base.

    Retorna a observação com o risco previsto pelo modelo.
    """
    with Session() as session:
        if session.query(Observacao).filter(Observacao.identificador == body.identificador).first():
            logger.warning(f"Observação '{body.identificador}' já existe")
            return {"message": f"Observação '{body.identificador}' já existe na base"}, 409

        # Predição com o pipeline embarcado
        X_input = preprocessador.preparar_form(body)
        risk_level = str(modelo.predict(X_input)[0])

        observacao = Observacao(**body.model_dump(), risk_level=risk_level)
        try:
            session.add(observacao)
            session.commit()
        except SQLAlchemyError:
            session.rollback()
            logger.exception(f"Erro ao salvar a observação '{body.identificador}'")
            return {"message": "Não foi possível salvar a observação"}, 400

        logger.info(f"Observação '{observacao.identificador}' classificada como {risk_level}")
        return apresenta_observacao(observacao), 200


@app.get(
    "/observacao",
    tags=[observacao_tag],
    responses={"200": ObservacaoViewSchema, "404": ErrorSchema},
)
def get_observacao(query: ObservacaoBuscaSchema):
    """Busca uma observação pelo identificador."""
    with Session() as session:
        observacao = session.query(Observacao).filter(
            Observacao.identificador == query.identificador).first()
        if not observacao:
            return {"message": f"Observação '{query.identificador}' não encontrada"}, 404
        return apresenta_observacao(observacao), 200


@app.delete(
    "/observacao",
    tags=[observacao_tag],
    responses={"200": MensagemSchema, "404": ErrorSchema},
)
def delete_observacao(query: ObservacaoBuscaSchema):
    """Remove uma observação pelo identificador."""
    with Session() as session:
        observacao = session.query(Observacao).filter(
            Observacao.identificador == query.identificador).first()
        if not observacao:
            return {"message": f"Observação '{query.identificador}' não encontrada"}, 404
        session.delete(observacao)
        session.commit()
        logger.info(f"Observação '{query.identificador}' removida")
        return {"message": f"Observação '{query.identificador}' removida com sucesso"}, 200


if __name__ == "__main__":
    app.run(debug=True)
