"""Inferência estatística: coeficientes com incerteza, VIF e coeficientes padronizados."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

from .preparacao import ALVO, NUMERICAS

REFERENCIA = "Centro"


@dataclass(frozen=True)
class Coeficiente:
    """Um coeficiente com a incerteza que o scikit-learn não reporta."""

    nome: str
    coeficiente: float
    erro_padrao: float
    t: float
    p_valor: float
    ic_inferior: float
    ic_superior: float

    @property
    def significante(self) -> bool:
        return bool(self.p_valor < 0.05)


@dataclass(frozen=True)
class Inferencia:
    """Resumo do OLS sobre a matriz de design."""

    r2: float
    r2_ajustado: float
    f_pvalor: float
    n: int
    coeficientes: tuple[Coeficiente, ...]

    def por_nome(self) -> dict[str, Coeficiente]:
        return {item.nome: item for item in self.coeficientes}


def matriz_design(base: pd.DataFrame) -> pd.DataFrame:
    """Numéricas + dummies de localização, com Centro como referência.

    Equivale ao `OneHotEncoder(drop="first")` do pipeline, mas em formato que o
    statsmodels entende — e com nomes legíveis para o relatório.
    """
    matriz = base[NUMERICAS].astype(float).copy()
    matriz["periferia"] = (base["localizacao"] == "Periferia").astype(float)
    matriz["suburbio"] = (base["localizacao"] == "Suburbio").astype(float)
    return matriz


def ajustar_ols(base: pd.DataFrame) -> sm.regression.linear_model.RegressionResultsWrapper:
    """Ajusta o OLS com intercepto."""
    X = sm.add_constant(matriz_design(base))
    return sm.OLS(base[ALVO].astype(float), X).fit()


def resumo(resultado) -> Inferencia:
    """Extrai coeficientes, erros, p-valores e intervalos do resultado do statsmodels."""
    intervalo = resultado.conf_int()
    coeficientes = []
    for nome in resultado.params.index:
        if nome == "const":
            continue
        coeficientes.append(
            Coeficiente(
                nome=nome,
                coeficiente=float(resultado.params[nome]),
                erro_padrao=float(resultado.bse[nome]),
                t=float(resultado.tvalues[nome]),
                p_valor=float(resultado.pvalues[nome]),
                ic_inferior=float(intervalo.loc[nome, 0]),
                ic_superior=float(intervalo.loc[nome, 1]),
            )
        )

    return Inferencia(
        r2=float(resultado.rsquared),
        r2_ajustado=float(resultado.rsquared_adj),
        f_pvalor=float(resultado.f_pvalue),
        n=int(resultado.nobs),
        coeficientes=tuple(coeficientes),
    )


def vif(base: pd.DataFrame) -> dict[str, float]:
    """Fator de inflação de variância por variável do design.

    Acima de 5 já pede atenção; acima de 10 indica colinearidade séria.
    """
    X = sm.add_constant(matriz_design(base))
    valores = {
        coluna: float(variance_inflation_factor(X.to_numpy(), indice))
        for indice, coluna in enumerate(X.columns)
        if coluna != "const"
    }
    return valores


def coeficientes_padronizados(base: pd.DataFrame) -> dict[str, float]:
    """Beta padronizado: variação em desvios-padrão do alvo por desvio da feature.

    Permite comparar a importância de variáveis em escalas diferentes — o
    coeficiente bruto de `tamanho` (R$/m²) não é comparável ao de `garagem` (0/1).
    """
    X = matriz_design(base)
    y = base[ALVO].astype(float)
    desvio_y = float(y.std(ddof=1))
    if desvio_y == 0:
        raise ValueError("Alvo sem variância.")

    return {
        coluna: float(coeficiente * X[coluna].std(ddof=1) / desvio_y)
        for coluna, coeficiente in zip(
            X.columns,
            np.asarray(ajustar_ols(base).params.drop("const")),
            strict=True,
        )
    }


def prever_com_intervalo(
    base: pd.DataFrame,
    tamanho: float,
    quartos: int,
    idade: float,
    garagem: int,
    localizacao: str,
    nivel: float = 0.95,
) -> dict[str, float]:
    """Prevê um imóvel pelo OLS, com IC da média e intervalo de previsão."""
    if localizacao not in ("Centro", "Periferia", "Suburbio"):
        raise ValueError(f"Localização inválida: {localizacao}")
    if not 0 < nivel < 1:
        raise ValueError("O nível de confiança precisa estar entre 0 e 1.")

    linha = pd.DataFrame(
        {
            "const": [1.0],
            "tamanho": [float(tamanho)],
            "quartos": [float(quartos)],
            "idade": [float(idade)],
            "garagem": [float(garagem)],
            "periferia": [1.0 if localizacao == "Periferia" else 0.0],
            "suburbio": [1.0 if localizacao == "Suburbio" else 0.0],
        }
    )
    resultado = ajustar_ols(base)
    previsao = resultado.get_prediction(linha).summary_frame(alpha=1 - nivel)

    return {
        "previsao": float(previsao["mean"].iloc[0]),
        "media_inferior": float(previsao["mean_ci_lower"].iloc[0]),
        "media_superior": float(previsao["mean_ci_upper"].iloc[0]),
        "observacao_inferior": float(previsao["obs_ci_lower"].iloc[0]),
        "observacao_superior": float(previsao["obs_ci_upper"].iloc[0]),
    }


@dataclass(frozen=True)
class Influencia:
    """Pontos que mudam os coeficientes se saírem do modelo (distância de Cook)."""

    n: int
    limiar: float
    cook: tuple[float, ...]
    indices: tuple[int, ...]

    @property
    def quantidade(self) -> int:
        return len(self.indices)


def influencia(base: pd.DataFrame, fator: float = 4.0) -> Influencia:
    """Distância de Cook com limiar `fator / n`.

    Cook mede o quanto os coeficientes mudam quando a observação é removida.
    É o critério correto para "quais pontos importam" — diferente de olhar o
    percentil do alvo, que só diz "quais valores são altos".
    """
    resultado = ajustar_ols(base)
    cook = np.asarray(OLSInfluence(resultado).cooks_distance[0], dtype=float)
    limiar = fator / len(base)
    indices = tuple(int(i) for i in np.where(cook > limiar)[0])
    return Influencia(
        n=len(base),
        limiar=float(limiar),
        cook=tuple(float(valor) for valor in cook),
        indices=indices,
    )
