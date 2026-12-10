import pandas as pd
import pytest

from aluguel.dados import ErroDeDados, carregar, com_preco_por_m2, validar


class TestCarregar:
    def test_normaliza_colunas(self, base):
        assert list(base.columns) == [
            "tamanho",
            "quartos",
            "idade",
            "garagem",
            "localizacao",
            "aluguel",
        ]
        assert len(base) == 100

    def test_localizacao_derivada_das_dummies(self, base):
        contagem = base["localizacao"].value_counts().to_dict()

        assert contagem == {"Suburbio": 40, "Centro": 32, "Periferia": 28}

    def test_sem_nulos(self, base):
        assert not base.isna().any().any()

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(ErroDeDados, match="não encontrado"):
            carregar(tmp_path / "nada.csv")

    def test_coluna_ausente(self, tmp_path):
        caminho = tmp_path / "incompleto.csv"
        pd.DataFrame({"tamanho_m2": [100], "n_quartos": [2]}).to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="localização"):
            carregar(caminho)

    def test_valor_negativo(self, base):
        copia = base.copy()
        copia.loc[0, "aluguel"] = -10

        with pytest.raises(ErroDeDados, match="positivos"):
            validar(copia)


class TestValidar:
    def test_garagem_fora_de_zero_um(self, base):
        copia = base.copy()
        copia.loc[0, "garagem"] = 2

        with pytest.raises(ErroDeDados, match="garagem"):
            validar(copia)

    def test_localizacao_desconhecida(self, base):
        copia = base.copy()
        copia.loc[0, "localizacao"] = "Praia"

        with pytest.raises(ErroDeDados, match="desconhecidas"):
            validar(copia)

    def test_base_pequena(self, base):
        with pytest.raises(ErroDeDados, match="pequena"):
            validar(base.head(10))


def test_preco_por_m2(base):
    com_preco = com_preco_por_m2(base)

    assert "preco_m2" in com_preco.columns
    assert com_preco["preco_m2"].min() > 0
    assert "preco_m2" not in base.columns
