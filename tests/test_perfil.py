import pytest

from aluguel.perfil import (
    correlacao_com_alvo,
    correlacoes,
    descritivas,
    faixa_do_alvo,
    outliers_iqr,
    resumo_por_localizacao,
)


class TestDescritivas:
    def test_colunas_e_linhas(self, base):
        tabela = descritivas(base)

        assert list(tabela.columns) == [
            "n",
            "média",
            "desvio",
            "mínimo",
            "q1",
            "mediana",
            "q3",
            "máximo",
            "amplitude",
        ]
        assert list(tabela.index) == ["tamanho", "quartos", "idade", "garagem", "aluguel"]

    def test_valores_conhecidos(self, base):
        tabela = descritivas(base)

        assert tabela.loc["aluguel", "média"] == pytest.approx(2112.82, abs=0.1)
        assert tabela.loc["quartos", "mínimo"] == 1
        assert tabela.loc["quartos", "máximo"] == 5


class TestCorrelacao:
    def test_ordem_por_correlacao(self, base):
        serie = correlacao_com_alvo(base)

        assert serie.index[0] == "tamanho"
        assert serie["tamanho"] == pytest.approx(0.896, abs=0.01)

    def test_matriz_completa(self, base):
        matriz = correlacoes(base)

        assert matriz.shape == (5, 5)
        assert matriz.loc["aluguel", "aluguel"] == pytest.approx(1.0)


class TestLocalizacao:
    def test_resumo_ordenado_por_media(self, base):
        tabela = resumo_por_localizacao(base)

        assert tabela["n"].to_dict() == {"Suburbio": 40, "Periferia": 28, "Centro": 32}
        assert list(tabela["média"]) == sorted(tabela["média"], reverse=True)


class TestOutliers:
    def test_limites_coerentes(self, base):
        info = outliers_iqr(base)["aluguel"]

        assert info["limite_inferior"] < info["q1"] < info["q3"] < info["limite_superior"]

    def test_conta_outliers(self, base):
        info = outliers_iqr(base)

        assert all(dados["n_outliers"] >= 0 for dados in info.values())
        assert sum(dados["n_outliers"] for dados in info.values()) < len(base)


class TestFaixaDoAlvo:
    def test_quantil_95(self, base):
        corte, quantidade = faixa_do_alvo(base)

        assert corte == pytest.approx(base["aluguel"].quantile(0.95))
        assert quantidade == 5

    def test_quantil_invalido(self, base):
        with pytest.raises(ValueError):
            faixa_do_alvo(base, quantil=1.5)
