"""Pré-processamento: escala, imputação e codificação da localização."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAS = ["tamanho", "quartos", "idade", "garagem"]
CATEGORICA = "localizacao"
ALVO = "aluguel"


def construir_preprocessador() -> ColumnTransformer:
    """Numéricas imputadas e padronizadas; localização imputada e em one-hot.

    `drop="first"` evita a armadilha das dummies: com três categorias e intercepto,
    manter as três criaria colinearidade perfeita. A categoria omitida (Centro)
    vira a linha de base dos coeficientes.

    A base do desafio não tem valores ausentes, mas o imputer existe por dois
    motivos: o enunciado pede tratamento de nulos, e dados novos podem chegar
    incompletos. A mediana (numéricas) e a moda (categórica) são calculadas
    **no treino**, dentro do pipeline — nada vaza do teste.
    """
    numericas = Pipeline(
        steps=[
            ("imputacao", SimpleImputer(strategy="median")),
            ("escala", StandardScaler()),
        ]
    )
    categoricas = Pipeline(
        steps=[
            ("imputacao", SimpleImputer(strategy="most_frequent")),
            (
                "codificacao",
                OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numericas, NUMERICAS),
            ("cat", categoricas, [CATEGORICA]),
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
