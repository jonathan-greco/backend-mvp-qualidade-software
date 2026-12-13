from datetime import datetime
from typing import List, Literal

from pydantic import BaseModel, Field

from model.observacao import Observacao

# Valores aceitos, iguais aos do dataset de treino
SETORES_ORBITAIS = (
    "Antarctic High-Radiation Zone",
    "Arctic High-Latitude Auroral Oval",
    "Equatorial Ionospheric Anomaly Belt",
    "Mid-Latitude Standard Sector",
    "North Magnetic Pole Siberian Corridor",
    "Pacific Telemetry Blackout Void",
    "South Atlantic Anomaly (SAA)",
)
FASES_CICLO_SOLAR = (
    "Geomagnetic Storm Peak",
    "Quiet Baseline",
    "Rising Activity Phase",
    "Solar Minimum Transition",
)
NIVEIS_RISCO = ("Low", "Moderate", "High", "Critical")

# Limites numéricos: um pouco além do mínimo e do máximo vistos no dataset,
# para não recusar valores plausíveis.
LIMITES = {
    "geomagnetic_field_strength_nt": (20000, 55000),
    "pole_shift_velocity_km_yr": (25, 50),
    "monthly_satellite_glitches": (0, 20),
    "gps_signal_deviation_meters": (0, 50),
    "solar_radiation_flux_index": (0, 100),
    "grid_vulnerability_score": (0, 100),
}

SetorOrbital = Literal[SETORES_ORBITAIS]
FaseCicloSolar = Literal[FASES_CICLO_SOLAR]
NivelRisco = Literal[NIVEIS_RISCO]


def _faixa(campo: str, exemplo, descricao: str):
    minimo, maximo = LIMITES[campo]
    return Field(ge=minimo, le=maximo, examples=[exemplo],
                 description=f"{descricao} (entre {minimo} e {maximo})")


class ObservacaoSchema(BaseModel):
    """Dados de uma nova observação a ser classificada."""
    identificador: str = Field(min_length=1, max_length=50, examples=["SAT-042-2027-03"],
                               description="Identificador único da observação")
    orbital_sector: SetorOrbital = Field(examples=["South Atlantic Anomaly (SAA)"],
                                         description="Setor orbital")
    solar_cycle_phase: FaseCicloSolar = Field(examples=["Rising Activity Phase"],
                                              description="Fase do ciclo solar")
    geomagnetic_field_strength_nt: float = _faixa(
        "geomagnetic_field_strength_nt", 24000.0, "Intensidade do campo geomagnético, em nT")
    pole_shift_velocity_km_yr: float = _faixa(
        "pole_shift_velocity_km_yr", 37.5, "Velocidade de deslocamento do polo, em km/ano")
    monthly_satellite_glitches: int = _faixa(
        "monthly_satellite_glitches", 6, "Falhas de satélite no mês")
    gps_signal_deviation_meters: float = _faixa(
        "gps_signal_deviation_meters", 6.5, "Desvio do sinal de GPS, em metros")
    solar_radiation_flux_index: float = _faixa(
        "solar_radiation_flux_index", 70.0, "Índice de fluxo de radiação solar")
    grid_vulnerability_score: float = _faixa(
        "grid_vulnerability_score", 65.0, "Índice de vulnerabilidade da rede")


class ObservacaoViewSchema(ObservacaoSchema):
    """Observação retornada pela API, com o risco previsto."""
    id: int = Field(examples=[1])
    risk_level: NivelRisco = Field(examples=["High"], description="Nível de risco previsto pelo modelo")
    data_insercao: datetime


class ListagemObservacoesSchema(BaseModel):
    """Lista de observações."""
    observacoes: List[ObservacaoViewSchema]


class ObservacaoBuscaSchema(BaseModel):
    """Busca (ou remoção) de uma observação pelo identificador."""
    identificador: str = Field(min_length=1, max_length=50,
                               json_schema_extra={"example": "SAT-042-2027-03"})


class FaixaNumericaSchema(BaseModel):
    minimo: float
    maximo: float


class OpcoesSchema(BaseModel):
    """Valores aceitos pela API, para o front-end montar o formulário."""
    orbital_sector: List[str]
    solar_cycle_phase: List[str]
    risk_level: List[str]
    limites: dict[str, FaixaNumericaSchema]


def apresenta_observacao(observacao: Observacao) -> dict:
    """Representação de uma observação, conforme o ObservacaoViewSchema."""
    return ObservacaoViewSchema.model_validate(observacao, from_attributes=True).model_dump(mode="json")


def apresenta_observacoes(observacoes: List[Observacao]) -> dict:
    """Representação de uma lista de observações, conforme o ListagemObservacoesSchema."""
    return {"observacoes": [apresenta_observacao(o) for o in observacoes]}


def apresenta_opcoes() -> dict:
    """Representação dos valores aceitos, conforme o OpcoesSchema."""
    return {
        "orbital_sector": list(SETORES_ORBITAIS),
        "solar_cycle_phase": list(FASES_CICLO_SOLAR),
        "risk_level": list(NIVEIS_RISCO),
        "limites": {campo: {"minimo": mi, "maximo": ma} for campo, (mi, ma) in LIMITES.items()},
    }
