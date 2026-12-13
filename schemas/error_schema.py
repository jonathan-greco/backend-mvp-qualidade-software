from typing import Any, Optional

from pydantic import BaseModel


class ErrorSchema(BaseModel):
    """Formato único das mensagens de erro da API."""
    message: str
    detalhes: Optional[Any] = None


class MensagemSchema(BaseModel):
    """Mensagem simples de sucesso."""
    message: str
