"""Figuras do relatório (backend Agg)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

AZUL = "#1f4e79"
LARANJA = "#c15f3c"
CINZA = "#4d4d4d"
FUNDO = "#fbfbfb"


def _estilo() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": FUNDO,
            "axes.facecolor": FUNDO,
            "axes.edgecolor": "#cccccc",
            "axes.labelcolor": CINZA,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "xtick.color": CINZA,
            "ytick.color": CINZA,
            "text.color": CINZA,
            "grid.color": "#e6e6e6",
            "font.family": "DejaVu Sans",
            "figure.autolayout": True,
        }
    )


def _salvar(fig: plt.Figure, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    return destino


def distribuicoes(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2))
    eixos[0].hist(base["aluguel"], bins=18, color=AZUL, edgecolor="white")
    eixos[0].set_title("Distribuição do aluguel")
    eixos[0].set_xlabel("R$")
    eixos[0].set_ylabel("Imóveis")
    eixos[1].hist(base["tamanho"], bins=18, color=AZUL, edgecolor="white")
    eixos[1].set_title("Distribuição do tamanho")
    eixos[1].set_xlabel("m²")
    for eixo in eixos:
        eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def heatmap_correlacao(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    colunas = ["tamanho", "quartos", "idade", "garagem", "aluguel"]
    matriz = base[colunas].corr()
    fig, eixo = plt.subplots(figsize=(6.5, 5))
    imagem = eixo.imshow(matriz, cmap="Blues", vmin=-1, vmax=1)
    eixo.set_xticks(range(len(colunas)))
    eixo.set_yticks(range(len(colunas)))
    eixo.set_xticklabels(colunas, rotation=30, ha="right")
    eixo.set_yticklabels(colunas)
    for linha in range(len(colunas)):
        for coluna in range(len(colunas)):
            eixo.text(
                coluna,
                linha,
                f"{matriz.iloc[linha, coluna]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
            )
    fig.colorbar(imagem, ax=eixo, shrink=0.8)
    eixo.set_title("Correlação de Pearson")
    return _salvar(fig, destino)


def aluguel_por_localizacao(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    ordem = base.groupby("localizacao")["aluguel"].median().sort_values().index
    dados = [base.loc[base["localizacao"] == local, "aluguel"].to_numpy() for local in ordem]

    fig, eixo = plt.subplots(figsize=(8, 4.5))
    caixas = eixo.boxplot(
        dados, tick_labels=list(ordem), patch_artist=True, widths=0.5, orientation="vertical"
    )
    for caixa in caixas["boxes"]:
        caixa.set(facecolor="#cfe0ee", edgecolor=AZUL)
    for elemento in ("whiskers", "caps", "medians"):
        for linha in caixas[elemento]:
            linha.set(color=CINZA)
    eixo.set_title("Aluguel por localização")
    eixo.set_ylabel("R$")
    eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def real_versus_previsto(real: np.ndarray, previsto: np.ndarray, destino: Path) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(6.5, 6))
    eixo.scatter(real, previsto, s=26, color=AZUL, alpha=0.7, edgecolor="none")
    limite = [min(real.min(), previsto.min()), max(real.max(), previsto.max())]
    eixo.plot(limite, limite, "--", color=CINZA, linewidth=1, label="ideal (y = x)")
    eixo.set_title("Real × previsto (teste)")
    eixo.set_xlabel("Real (R$)")
    eixo.set_ylabel("Previsto (R$)")
    eixo.grid(linestyle=":", alpha=0.6)
    eixo.legend(frameon=False)
    return _salvar(fig, destino)


def residuos_versus_previsto(previsto: np.ndarray, residuos: np.ndarray, destino: Path) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(9, 4.6))
    eixo.axhline(0, color=CINZA, linewidth=1)
    eixo.scatter(previsto, residuos, s=24, color=LARANJA, alpha=0.75, edgecolor="none")
    eixo.set_title("Resíduos × valores previstos")
    eixo.set_xlabel("Previsto (R$)")
    eixo.set_ylabel("Resíduo (R$)")
    eixo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def qq_plot(residuos: np.ndarray, destino: Path) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(6.5, 5.5))
    (osm, osr), (inclinacao, intercepto, _) = stats.probplot(residuos, dist="norm")
    eixo.scatter(osm, osr, s=22, color=AZUL, alpha=0.75, edgecolor="none")
    eixo.plot(osm, inclinacao * osm + intercepto, "--", color=LARANJA, linewidth=1.4)
    eixo.set_title("Q-Q plot dos resíduos")
    eixo.set_xlabel("Quantis teóricos (normal)")
    eixo.set_ylabel("Quantis observados")
    eixo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def coeficientes_com_intervalo(
    nomes: list[str],
    coeficientes: list[float],
    inferiores: list[float],
    superiores: list[float],
    destino: Path,
) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(9, 4.8))
    posicoes = np.arange(len(nomes))
    erros = [
        [coeficiente - inferior, superior - coeficiente]
        for coeficiente, inferior, superior in zip(
            coeficientes, inferiores, superiores, strict=True
        )
    ]
    eixo.barh(posicoes, coeficientes, color=AZUL, height=0.55)
    eixo.errorbar(
        coeficientes,
        posicoes,
        xerr=np.asarray(erros).T,
        fmt="none",
        ecolor=CINZA,
        capsize=4,
    )
    eixo.axvline(0, color=CINZA, linewidth=1)
    eixo.set_yticks(posicoes)
    eixo.set_yticklabels(nomes)
    eixo.set_title("Coeficientes com intervalo de confiança de 95%")
    eixo.set_xlabel("Efeito no aluguel (R$)")
    eixo.grid(axis="x", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def comparacao_limpeza(
    r2_completo: float,
    r2_sem_localizacao: float,
    r2_filtrado: float,
    destino: Path,
) -> Path:
    _estilo()
    rotulos = [
        "Completo\n(6 features)",
        "Sem localização\n(modelo da referência)",
        "Sem localização\n+ corte de 5%",
    ]
    valores = [r2_completo, r2_sem_localizacao, r2_filtrado]
    cores = [AZUL, LARANJA, LARANJA]

    fig, eixo = plt.subplots(figsize=(8.5, 4.5))
    barras = eixo.bar(rotulos, valores, color=cores, width=0.55)
    eixo.bar_label(barras, fmt="%.4f", padding=4)
    eixo.set_ylim(0, 1.05)
    eixo.set_ylabel("R² no teste")
    eixo.set_title("Impacto de ignorar a localização e cortar o topo do alvo")
    eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def diagnostico_por_faixa(
    faixas: pd.DataFrame,
    aluguel: pd.Series,
    cook: list[float],
    limiar: float,
    removidos: set[int],
    destino: Path,
) -> Path:
    """Dois painéis: erro por faixa de preço e influência dos pontos.

    O segundo painel marca em vermelho os imóveis que a referência descarta —
    e mostra que eles não são os de maior distância de Cook.
    """
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.6))

    posicoes = np.arange(len(faixas))
    barras = eixos[0].bar(posicoes, faixas["mae"], color=AZUL, width=0.55)
    eixos[0].bar_label(barras, fmt="%.0f", padding=3, fontsize=9)
    eixos[0].set_xticks(posicoes)
    eixos[0].set_xticklabels(
        [
            f"{indice}\n(R$ {valor:,.0f})".replace(",", ".")
            for indice, valor in zip(faixas.index, faixas["aluguel_medio"], strict=True)
        ],
        fontsize=8,
    )
    eixos[0].set_title("MAE por faixa de aluguel real")
    eixos[0].set_ylabel("MAE (R$)")
    eixos[0].grid(axis="y", linestyle=":", alpha=0.6)

    indices = np.arange(len(cook))
    cores = [LARANJA if indice in removidos else AZUL for indice in indices]
    eixos[1].axhline(limiar, color=CINZA, linestyle="--", linewidth=1, label="limiar 4/n")
    eixos[1].scatter(aluguel, cook, s=26, c=cores, alpha=0.8, edgecolor="none")
    eixos[1].set_title("Distância de Cook × aluguel\n(laranja = removidos pela referência)")
    eixos[1].set_xlabel("Aluguel real (R$)")
    eixos[1].set_ylabel("Cook")
    eixos[1].legend(frameon=False, fontsize=8)
    eixos[1].grid(linestyle=":", alpha=0.6)

    return _salvar(fig, destino)


def gerar_todas(
    base: pd.DataFrame,
    real: np.ndarray,
    previsto: np.ndarray,
    residuos: np.ndarray,
    nomes: list[str],
    coeficientes: list[float],
    inferiores: list[float],
    superiores: list[float],
    r2_completo: float,
    r2_sem_localizacao: float,
    r2_filtrado: float,
    faixas: pd.DataFrame,
    cook: list[float],
    limiar: float,
    removidos: set[int],
    pasta: Path,
) -> dict[str, Path]:
    pasta = Path(pasta)
    return {
        "distribuicoes": distribuicoes(base, pasta / "distribuicoes.png"),
        "heatmap": heatmap_correlacao(base, pasta / "heatmap_correlacao.png"),
        "localizacao": aluguel_por_localizacao(base, pasta / "aluguel_por_localizacao.png"),
        "real_previsto": real_versus_previsto(real, previsto, pasta / "real_previsto.png"),
        "residuos": residuos_versus_previsto(previsto, residuos, pasta / "residuos.png"),
        "qq": qq_plot(residuos, pasta / "qq_residuos.png"),
        "coeficientes": coeficientes_com_intervalo(
            nomes, coeficientes, inferiores, superiores, pasta / "coeficientes.png"
        ),
        "diagnostico": diagnostico_por_faixa(
            faixas, base["aluguel"], cook, limiar, removidos, pasta / "diagnostico.png"
        ),
        "comparacao": comparacao_limpeza(
            r2_completo, r2_sem_localizacao, r2_filtrado, pasta / "comparacao_limpeza.png"
        ),
    }
