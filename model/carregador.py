import pandas as pd


class Carregador:
    """Carrega datasets em CSV."""

    def carregar_dados(self, caminho) -> pd.DataFrame:
        """Lê um CSV com cabeçalho e devolve um DataFrame.

        Os CSVs exportados pelo notebook já trazem os nomes das colunas na primeira
        linha, por isso não é preciso informar a lista de atributos.
        """
        return pd.read_csv(caminho, sep=",", header=0)
