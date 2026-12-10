"""Persistência do pipeline treinado."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline


def salvar_modelo(modelo: Pipeline, caminho: str | Path) -> Path:
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, destino)
    return destino


def carregar_modelo(caminho: str | Path) -> Pipeline:
    origem = Path(caminho)
    if not origem.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {origem}")
    modelo = joblib.load(origem)
    if not isinstance(modelo, Pipeline):
        raise TypeError("O arquivo não contém um Pipeline.")
    return modelo
