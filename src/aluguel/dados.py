"""Leitura e padronização do dataset de aluguel.

O CSV original usa nomes com acento (`localizacao_Subúrbio`) e duas colunas
booleanas que, juntas, codificam três categorias: Periferia, Subúrbio e Centro
(quando as duas são falsas). Aqui isso vira uma única coluna categórica, que é o
que o modelo precisa — e o que a resolução de referência deixou de fora.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pandas as pd

RENOMEAR = {
    "tamanho_m2": "tamanho",
    "n_quartos": "quartos",
    "idade_casa": "idade",
    "valor_aluguel": "aluguel",
}

CATEGORIAS = ("Centro", "Periferia", "Suburbio")


class ErroDeDados(ValueError):
    """O arquivo não tem o formato esperado."""


def _sem_acento(texto: str) -> str:
    decomposto = unicodedata.normalize("NFKD", texto)
    return "".join(caractere for caractere in decomposto if not unicodedata.combining(caractere))


def _normalizar_colunas(base: pd.DataFrame) -> pd.DataFrame:
    """Renomeia para nomes curtos e transforma as duas dummies em uma categoria."""
    colunas = {}
    periferia = None
    suburbio = None

    for coluna in base.columns:
        simples = _sem_acento(coluna).strip().lower()
        if simples in RENOMEAR:
            colunas[coluna] = RENOMEAR[simples]
        elif simples.startswith("localizacao_"):
            if "perif" in simples:
                periferia = coluna
            elif "sub" in simples:
                suburbio = coluna

    if periferia is None or suburbio is None:
        raise ErroDeDados("Colunas de localização não encontradas.")

    base = base.rename(columns=colunas)

    def classificar(linha: pd.Series) -> str:
        if bool(linha[periferia]):
            return "Periferia"
        if bool(linha[suburbio]):
            return "Suburbio"
        return "Centro"

    base["localizacao"] = base.apply(classificar, axis=1)
    return base.drop(columns=[periferia, suburbio, "id"], errors="ignore")


def carregar(caminho: str | Path) -> pd.DataFrame:
    """Lê o CSV, normaliza colunas e valida os dados."""
    origem = Path(caminho)
    if not origem.exists():
        raise ErroDeDados(f"Arquivo não encontrado: {origem}")

    base = pd.read_csv(origem)
    base = _normalizar_colunas(base)

    esperadas = ["tamanho", "quartos", "idade", "garagem", "localizacao", "aluguel"]
    faltando = [coluna for coluna in esperadas if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")

    base = base[esperadas]
    base[["tamanho", "quartos", "idade", "garagem", "aluguel"]] = base[
        ["tamanho", "quartos", "idade", "garagem", "aluguel"]
    ].apply(pd.to_numeric, errors="coerce")
    validar(base)
    return base.reset_index(drop=True)


def validar(base: pd.DataFrame) -> None:
    """Falha cedo se houver nulo, valor não positivo ou categoria desconhecida."""
    if base.isna().any().any():
        raise ErroDeDados("A base tem valores nulos ou não numéricos.")
    if (base[["tamanho", "quartos", "idade", "aluguel"]] <= 0).any().any():
        raise ErroDeDados("Tamanho, quartos, idade e aluguel precisam ser positivos.")
    if not base["garagem"].isin([0, 1]).all():
        raise ErroDeDados("'garagem' precisa ser 0 ou 1.")
    desconhecidas = set(base["localizacao"]) - set(CATEGORIAS)
    if desconhecidas:
        raise ErroDeDados(f"Localizações desconhecidas: {', '.join(sorted(desconhecidas))}")
    if len(base) < 30:
        raise ErroDeDados("Base pequena demais para treinar e avaliar.")


def com_preco_por_m2(base: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta preço por m² — usado apenas na análise, nunca como feature."""
    saida = base.copy()
    saida["preco_m2"] = saida["aluguel"] / saida["tamanho"]
    return saida
