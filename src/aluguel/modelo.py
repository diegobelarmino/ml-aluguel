"""Modelo, métricas, validação cruzada e comparação com a limpeza da referência."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from .preparacao import ALVO, NUMERICAS, construir_pipeline


@dataclass(frozen=True)
class Resultado:
    """Métricas do modelo no conjunto de teste."""

    r2: float
    mse: float
    rmse: float
    mae: float
    mape: float
    n_treino: int
    n_teste: int


def dividir(
    base: pd.DataFrame,
    fracao_teste: float = 0.3,
    semente: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide em treino e teste. As observações são independentes, então é aleatório."""
    if not 0 < fracao_teste < 1:
        raise ValueError("A fração de teste precisa estar entre 0 e 1.")
    treino, teste = train_test_split(base, test_size=fracao_teste, random_state=semente)
    return treino.sort_index(), teste.sort_index()


def treinar(treino: pd.DataFrame) -> Pipeline:
    """Treina o pipeline completo no conjunto de treino."""
    modelo = construir_pipeline()
    modelo.fit(treino[NUMERICAS + ["localizacao"]], treino[ALVO])
    return modelo


def avaliar(modelo: Pipeline, teste: pd.DataFrame) -> dict[str, float]:
    """MSE, RMSE, MAE, MAPE e R² no conjunto de teste."""
    real = teste[ALVO].to_numpy()
    previsto = modelo.predict(teste[NUMERICAS + ["localizacao"]])

    com_valor = real != 0
    mape = (
        float(np.mean(np.abs((real[com_valor] - previsto[com_valor]) / real[com_valor])) * 100)
        if com_valor.any()
        else float("nan")
    )

    return {
        "r2": float(r2_score(real, previsto)),
        "mse": float(mean_squared_error(real, previsto)),
        "rmse": float(np.sqrt(mean_squared_error(real, previsto))),
        "mae": float(mean_absolute_error(real, previsto)),
        "mape": mape,
    }


def treinar_e_avaliar(
    base: pd.DataFrame,
    fracao_teste: float = 0.3,
    semente: int = 42,
) -> tuple[Pipeline, Resultado]:
    """Atalho usado pelo relatório e pela CLI."""
    treino, teste = dividir(base, fracao_teste=fracao_teste, semente=semente)
    modelo = treinar(treino)
    metricas = avaliar(modelo, teste)
    return modelo, Resultado(n_treino=len(treino), n_teste=len(teste), **metricas)


def validacao_cruzada(
    base: pd.DataFrame,
    n_splits: int = 5,
    semente: int = 42,
) -> dict[str, float]:
    """R² e MAE médios em K folds embaralhados (observações independentes)."""
    if n_splits < 2:
        raise ValueError("São necessários pelo menos 2 folds.")

    X = base[NUMERICAS + ["localizacao"]]
    y = base[ALVO]
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=semente)
    r2 = cross_val_score(construir_pipeline(), X, y, cv=folds, scoring="r2")
    mae = -cross_val_score(construir_pipeline(), X, y, cv=folds, scoring="neg_mean_absolute_error")

    return {
        "r2_media": float(r2.mean()),
        "r2_desvio": float(r2.std()),
        "mae_media": float(mae.mean()),
        "mae_desvio": float(mae.std()),
    }


def baseline_media(base: pd.DataFrame, semente: int = 42) -> dict[str, float]:
    """Piso do problema: prever a média do treino para todo mundo."""
    treino, teste = dividir(base, semente=semente)
    media = float(treino[ALVO].mean())
    real = teste[ALVO].to_numpy()
    previsto = np.repeat(media, len(real))
    return {
        "media": media,
        "mae": float(mean_absolute_error(real, previsto)),
        "r2": float(r2_score(real, previsto)),
    }


def avaliar_sem_localizacao(base: pd.DataFrame, semente: int = 42) -> float:
    """R² do modelo sem a variável de localização — o que a referência faz na prática."""
    treino, teste = dividir(base, semente=semente)
    modelo = LinearRegression()
    modelo.fit(treino[NUMERICAS], treino[ALVO])
    return float(r2_score(teste[ALVO], modelo.predict(teste[NUMERICAS])))


def avaliar_com_filtro_do_alvo(
    base: pd.DataFrame,
    quantil: float = 0.95,
    semente: int = 42,
) -> dict[str, float]:
    """Reproduz a limpeza da referência: descartar o topo do alvo **antes** do split.

    Serve para medir o efeito da decisão, não como boa prática.
    """
    corte = float(base[ALVO].quantile(quantil))
    filtrada = base[base[ALVO] < corte]
    _, resultado = treinar_e_avaliar(filtrada, semente=semente)
    return {
        "corte": corte,
        "n_removidos": float(len(base) - len(filtrada)),
        "r2": resultado.r2,
        "mae": resultado.mae,
    }


def erro_por_faixa(
    modelo: Pipeline,
    teste: pd.DataFrame,
    quantidade: int = 4,
) -> pd.DataFrame:
    """MAE e viés por faixa de aluguel real.

    Responde onde o modelo erra mais: barato, intermediário ou caro. É o tipo de
    leitura que uma métrica única esconde.
    """
    previsto = modelo.predict(teste[NUMERICAS + ["localizacao"]])
    dados = teste.copy()
    dados["previsto"] = previsto
    dados["erro"] = dados["previsto"] - dados[ALVO]
    dados["faixa"] = pd.qcut(
        dados[ALVO],
        quantidade,
        labels=[f"q{indice}" for indice in range(1, quantidade + 1)],
    )

    grupo = dados.groupby("faixa", observed=True)
    return pd.DataFrame(
        {
            "n": grupo.size(),
            "aluguel_medio": grupo[ALVO].mean().round(2),
            "mae": grupo["erro"].apply(lambda erros: float(np.abs(erros).mean())).round(2),
            "vies": grupo["erro"].mean().round(2),
        }
    )
