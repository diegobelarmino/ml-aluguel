"""Pré-processamento: escala das numéricas e codificação da localização."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAS = ["tamanho", "quartos", "idade", "garagem"]
CATEGORICA = "localizacao"
ALVO = "aluguel"


def construir_preprocessador() -> ColumnTransformer:
    """Numéricas padronizadas, localização em one-hot com o Centro como referência.

    `drop="first"` evita a armadilha das dummies: com três categorias e intercepto,
    manter as três criaria colinearidade perfeita. A categoria omitida (Centro)
    vira a linha de base dos coeficientes.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAS),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), [CATEGORICA]),
        ]
    )


def construir_pipeline() -> Pipeline:
    """Pipeline completo: pré-processamento + regressão linear."""
    return Pipeline(
        steps=[
            ("preprocessamento", construir_preprocessador()),
            ("regressao", LinearRegression()),
        ]
    )


def nomes_das_features(preprocessador: ColumnTransformer) -> list[str]:
    """Nomes das colunas depois do pré-processamento (para interpretar coeficientes)."""
    return list(preprocessador.get_feature_names_out())
