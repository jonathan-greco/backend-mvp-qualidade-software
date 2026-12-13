"""Configuração de logs da API.

Os logs vão para o console e para arquivos rotativos na pasta log/,
que é criada automaticamente e fica fora do controle de versão.
"""
from logging.config import dictConfig
import logging
import os

PASTA_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "log")

# Cria a pasta de logs, caso ainda não exista
os.makedirs(PASTA_LOG, exist_ok=True)

dictConfig({
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "padrao": {
            "format": "[%(asctime)s] %(levelname)-7s %(name)s %(funcName)s() L%(lineno)-4d %(message)s",
        },
        "detalhado": {
            "format": "[%(asctime)s] %(levelname)-7s %(name)s %(funcName)s() L%(lineno)-4d %(message)s"
                      " - call_trace=%(pathname)s L%(lineno)-4d",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "padrao",
            "stream": "ext://sys.stdout",
        },
        "arquivo_detalhado": {
            "class": "logging.handlers.RotatingFileHandler",
            "formatter": "detalhado",
            "filename": os.path.join(PASTA_LOG, "api.detailed.log"),
            "maxBytes": 1_000_000,
            "backupCount": 5,
            "encoding": "utf-8",
            "delay": True,
        },
        "arquivo_erros": {
            "class": "logging.handlers.RotatingFileHandler",
            "formatter": "detalhado",
            "filename": os.path.join(PASTA_LOG, "api.error.log"),
            "maxBytes": 1_000_000,
            "backupCount": 5,
            "encoding": "utf-8",
            "delay": True,
            "level": "ERROR",
        },
    },
    "root": {
        "handlers": ["console", "arquivo_detalhado", "arquivo_erros"],
        "level": "INFO",
    },
})

logger = logging.getLogger("api")
