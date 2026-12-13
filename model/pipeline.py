import pickle


class Pipeline:
    """Carrega o pipeline completo (pré-processamento + modelo) gerado no notebook."""

    def __init__(self):
        self.pipeline = None

    def carrega_pipeline(self, caminho):
        """Carrega o pipeline salvo em .pkl."""
        with open(caminho, "rb") as arquivo:
            self.pipeline = pickle.load(arquivo)
        return self.pipeline
