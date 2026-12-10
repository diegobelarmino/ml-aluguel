import pytest

from aluguel.inferencia import (
    ajustar_ols,
    coeficientes_padronizados,
    influencia,
    matriz_design,
    prever_com_intervalo,
    resumo,
    vif,
)


class TestDesign:
    def test_dummies_com_centro_como_referencia(self, base):
        design = matriz_design(base)

        assert list(design.columns) == [
            "tamanho",
            "quartos",
            "idade",
            "garagem",
            "periferia",
            "suburbio",
        ]
        assert design["periferia"].sum() == 28
        assert design["suburbio"].sum() == 40
        # Centro = nenhuma das duas
        assert ((design["periferia"] == 0) & (design["suburbio"] == 0)).sum() == 32


class TestOLS:
    def test_coeficientes_proximos_do_gerador(self, base):
        inferencia = resumo(ajustar_ols(base))
        por_nome = inferencia.por_nome()

        assert por_nome["tamanho"].coeficiente == pytest.approx(10.0, abs=0.5)
        assert por_nome["quartos"].coeficiente == pytest.approx(100.0, abs=5)
        assert por_nome["idade"].coeficiente == pytest.approx(-4.5, abs=0.5)
        assert por_nome["garagem"].coeficiente == pytest.approx(145.0, abs=10)

    def test_todos_significantes(self, base):
        inferencia = resumo(ajustar_ols(base))

        assert all(item.significante for item in inferencia.coeficientes)
        assert inferencia.r2_ajustado > 0.99

    def test_intervalo_contem_o_coeficiente(self, base):
        for item in resumo(ajustar_ols(base)).coeficientes:
            assert item.ic_inferior <= item.coeficiente <= item.ic_superior


class TestVIF:
    def test_sem_colinearidade(self, base):
        valores = vif(base)

        assert set(valores) == {"tamanho", "quartos", "idade", "garagem", "periferia", "suburbio"}
        assert all(valor < 5 for valor in valores.values())


class TestPadronizados:
    def test_tamanho_e_o_mais_importante(self, base):
        betas = coeficientes_padronizados(base)
        mais_importante = max(betas, key=lambda nome: abs(betas[nome]))

        assert mais_importante == "tamanho"


class TestPrevisao:
    def test_imovel_de_exemplo(self, base):
        previsao = prever_com_intervalo(
            base, tamanho=100, quartos=3, idade=10, garagem=1, localizacao="Suburbio"
        )

        assert previsao["previsao"] == pytest.approx(2082, abs=100)
        assert previsao["media_inferior"] < previsao["previsao"] < previsao["media_superior"]
        assert (
            previsao["observacao_inferior"] < previsao["previsao"] < previsao["observacao_superior"]
        )

    def test_intervalo_de_previsao_mais_largo(self, base):
        previsao = prever_com_intervalo(
            base, tamanho=100, quartos=3, idade=10, garagem=1, localizacao="Centro"
        )
        largura_media = previsao["media_superior"] - previsao["media_inferior"]
        largura_obs = previsao["observacao_superior"] - previsao["observacao_inferior"]

        assert largura_obs > largura_media

    def test_localizacao_invalida(self, base):
        with pytest.raises(ValueError, match="Localização inválida"):
            prever_com_intervalo(
                base, tamanho=100, quartos=3, idade=10, garagem=1, localizacao="Praia"
            )

    def test_nivel_invalido(self, base):
        with pytest.raises(ValueError):
            prever_com_intervalo(
                base, tamanho=100, quartos=3, idade=10, garagem=1, localizacao="Centro", nivel=2
            )


class TestInfluencia:
    def test_detecta_pontos_acima_do_limiar(self, base):
        resultado = influencia(base)

        assert resultado.quantidade > 0
        assert resultado.limiar == pytest.approx(4 / len(base))
        assert all(0 <= indice < len(base) for indice in resultado.indices)

    def test_pontos_influentes_nao_sao_os_caros(self, base):
        resultado = influencia(base)
        caros = {
            indice
            for indice, aluguel in enumerate(base["aluguel"])
            if aluguel >= base["aluguel"].quantile(0.95)
        }

        assert not (set(resultado.indices) & caros)
