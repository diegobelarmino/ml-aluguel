import numpy as np
import pytest

from aluguel.modelo import dividir, treinar
from aluguel.preparacao import construir_preprocessador, nomes_das_features

COLUNAS = ["tamanho", "quartos", "idade", "garagem", "localizacao"]


def test_pipeline_aceita_dados_incompletos(base):
    treino, _ = dividir(base)
    modelo = treinar(treino)

    amostra = base.head(3).copy()
    amostra.loc[amostra.index[0], "tamanho"] = np.nan
    amostra.loc[amostra.index[1], "localizacao"] = np.nan

    previsao = modelo.predict(amostra[COLUNAS])

    assert len(previsao) == 3
    assert all(valor > 0 for valor in previsao)


def test_localizacao_desconhecida_e_ignorada(base):
    treino, _ = dividir(base)
    modelo = treinar(treino)

    amostra = base.head(1).copy()
    amostra.loc[amostra.index[0], "localizacao"] = "Praia"

    with pytest.warns(UserWarning, match="unknown categories"):
        previsao = modelo.predict(amostra[COLUNAS])

    assert len(previsao) == 1


def test_nomes_das_features(base):
    preprocessador = construir_preprocessador()
    preprocessador.fit(base[COLUNAS])
    nomes = nomes_das_features(preprocessador)

    assert any("num__tamanho" in nome for nome in nomes)
    assert any("cat__localizacao" in nome for nome in nomes)
