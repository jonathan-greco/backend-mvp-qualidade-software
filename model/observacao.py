from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from model.base import Base


class Observacao(Base):
    """Observação de telemetria de satélite e o nível de risco previsto pelo modelo."""

    __tablename__ = "observacoes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    identificador: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)

    # Atributos de entrada do modelo (mesmos nomes das colunas do dataset, em minúsculas)
    orbital_sector: Mapped[str] = mapped_column(String(60), nullable=False)
    solar_cycle_phase: Mapped[str] = mapped_column(String(40), nullable=False)
    geomagnetic_field_strength_nt: Mapped[float] = mapped_column(Float, nullable=False)
    pole_shift_velocity_km_yr: Mapped[float] = mapped_column(Float, nullable=False)
    monthly_satellite_glitches: Mapped[int] = mapped_column(Integer, nullable=False)
    gps_signal_deviation_meters: Mapped[float] = mapped_column(Float, nullable=False)
    solar_radiation_flux_index: Mapped[float] = mapped_column(Float, nullable=False)
    grid_vulnerability_score: Mapped[float] = mapped_column(Float, nullable=False)

    # Saída do modelo
    risk_level: Mapped[str] = mapped_column(String(10), nullable=False)

    # Sem parênteses: a data é calculada no momento de cada inserção,
    # e não uma única vez quando o servidor sobe.
    data_insercao: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
