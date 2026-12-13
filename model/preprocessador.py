import pandas as pd


class PreProcessador:
    """Prepara os dados no formato que o pipeline exportado espera.

    O pipeline usa um ColumnTransformer que seleciona as colunas pelo NOME. Por isso a
    entrada precisa ser um DataFrame com as colunas abaixo, e não um array NumPy.
    A normalização/padronização e o one-hot já estão dentro do pipeline.
    """

    ATRIBUTO_ALVO = "Risk_Level_Target"
    ATRIBUTOS_CATEGORICOS = ["Orbital_Sector", "Solar_Cycle_Phase"]
    ATRIBUTOS_NUMERICOS = [
        "Geomagnetic_Field_Strength_nT",
        "Pole_Shift_Velocity_Km_Yr",
        "Monthly_Satellite_Glitches",
        "GPS_Signal_Deviation_Meters",
        "Solar_Radiation_Flux_Index",
        "Grid_Vulnerability_Score",
    ]
    ATRIBUTOS = ATRIBUTOS_CATEGORICOS + ATRIBUTOS_NUMERICOS  # mesma ordem do treino
    CLASSES = ["Low", "Moderate", "High", "Critical"]

    def separar_atributos_alvo(self, dataset: pd.DataFrame):
        """Separa os atributos (X) da classe alvo (y)."""
        X = dataset[self.ATRIBUTOS]
        y = dataset[self.ATRIBUTO_ALVO]
        return X, y

    def preparar_form(self, form) -> pd.DataFrame:
        """Monta um DataFrame de 1 linha a partir dos dados recebidos pela API.

        Aceita um objeto (schema pydantic) ou um dicionário cujos campos tenham os
        nomes das colunas em minúsculas, por exemplo orbital_sector.
        """
        dados = form if isinstance(form, dict) else vars(form)
        linha = {coluna: dados[coluna.lower()] for coluna in self.ATRIBUTOS}
        return pd.DataFrame([linha], columns=self.ATRIBUTOS)
