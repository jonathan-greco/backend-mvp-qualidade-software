from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


class Avaliador:
    """Calcula as métricas de desempenho de um modelo de classificação."""

    def avaliar(self, modelo, X_test, y_test) -> dict:
        """Faz as predições e devolve as métricas.

        O problema tem 4 classes desbalanceadas, por isso precisão, recall e F1 usam
        average="macro": cada classe tem o mesmo peso, e o resultado cai se o modelo
        ignorar as classes minoritárias (Low e Critical).
        """
        predicoes = modelo.predict(X_test)
        return {
            "acuracia": accuracy_score(y_test, predicoes),
            "f1_macro": f1_score(y_test, predicoes, average="macro", zero_division=0),
            "precisao_macro": precision_score(y_test, predicoes, average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, predicoes, average="macro", zero_division=0),
        }

    def acuracia_linha_base(self, y_test) -> float:
        """Acurácia de um 'modelo' que sempre responde a classe mais frequente."""
        return y_test.value_counts(normalize=True).max()
