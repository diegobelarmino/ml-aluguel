"""Perfil, correlação e outliers do dataset de aluguel."""

from __future__ import annotations

import pandas as pd

NUMERICAS = ["tamanho", "quartos", "idade", "garagem", "aluguel"]


def descritivas(base: pd.DataFrame) -> pd.DataFrame:
    """Estatísticas descritivas das variáveis numéricas, em formato de tabela."""
    resumo = base[NUMERICAS].describe().T
    resumo["mediana"] = base[NUMERICAS].median()
    resumo["amplitude"] = base[NUMERICAS].max() - base[NUMERICAS].min()
    colunas = ["count", "mean", "std", "min", "25%", "mediana", "75%", "max", "amplitude"]
    return resumo[colunas].rename(
        columns={
            "count": "n",
            "mean": "média",
            "std": "desvio",
            "min": "mínimo",
            "25%": "q1",
            "75%": "q3",
            "max": "máximo",
        }
    )


def correlacoes(base: pd.DataFrame) -> pd.DataFrame:
    """Correlação de Pearson entre as variáveis numéricas (inclui o alvo)."""
    return base[NUMERICAS].corr(method="pearson")


def correlacao_com_alvo(base: pd.DataFrame, metodo: str = "pearson") -> pd.Series:
    """Correlação de cada variável com o aluguel, em ordem decrescente."""
    matriz = base[NUMERICAS].corr(method=metodo)
    return matriz["aluguel"].drop("aluguel").sort_values(ascending=False)


def resumo_por_localizacao(base: pd.DataFrame) -> pd.DataFrame:
    """Média, mediana e contagem de aluguel por localização."""
    grupo = base.groupby("localizacao")["aluguel"]
    return pd.DataFrame(
        {
            "n": grupo.size(),
            "média": grupo.mean().round(2),
            "mediana": grupo.median().round(2),
            "mínimo": grupo.min().round(2),
            "máximo": grupo.max().round(2),
        }
    ).sort_values("média", ascending=False)


def outliers_iqr(base: pd.DataFrame, fator: float = 1.5) -> dict[str, dict[str, float]]:
    """Outliers por variável numérica pela regra de Tukey."""
    resumo: dict[str, dict[str, float]] = {}
    for coluna in NUMERICAS:
        serie = base[coluna].astype(float)
        q1, q3 = float(serie.quantile(0.25)), float(serie.quantile(0.75))
        intervalo = q3 - q1
        inferior, superior = q1 - fator * intervalo, q3 + fator * intervalo
        fora = serie[(serie < inferior) | (serie > superior)]
        resumo[coluna] = {
            "q1": q1,
            "q3": q3,
            "iqr": intervalo,
            "limite_inferior": inferior,
            "limite_superior": superior,
            "n_outliers": float(len(fora)),
            "pct": float(100 * len(fora) / len(serie)),
        }
    return resumo


def faixa_do_alvo(base: pd.DataFrame, quantil: float = 0.95) -> tuple[float, int]:
    """Corte do quantil e quantos imóveis ficam acima dele.

    É o corte que a resolução de referência usa para descartar imóveis caros.
    """
    if not 0 < quantil < 1:
        raise ValueError("O quantil precisa estar entre 0 e 1.")
    corte = float(base["aluguel"].quantile(quantil))
    return corte, int((base["aluguel"] >= corte).sum())
