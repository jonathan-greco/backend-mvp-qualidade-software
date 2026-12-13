import pickle


class Model:
    """Carrega um modelo treinado e faz predições."""

    def __init__(self):
        self.model = None

    def carrega_modelo(self, caminho):
        """Carrega um modelo salvo em .pkl."""
        if not str(caminho).endswith(".pkl"):
            raise ValueError("Formato de arquivo não suportado: use um arquivo .pkl")
        with open(caminho, "rb") as arquivo:
            self.model = pickle.load(arquivo)
        return self.model

    def preditor(self, X_input):
        """Devolve a classe prevista para cada linha de X_input."""
        if self.model is None:
            raise RuntimeError("Modelo não foi carregado. Use carrega_modelo() primeiro.")
        return self.model.predict(X_input)
