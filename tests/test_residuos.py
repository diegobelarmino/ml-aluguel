import numpy as np
import pytest

from aluguel.inferencia import matriz_design
from aluguel.residuos import (
    calcular,
    heterocedasticidade,
    normalidade,
    resumo,
)


class TestCalculo:
    def test_residuo_e_diferenca(self):
        assert list(calcular(np.array([10.0, 20.0]), np.array([9.0, 21.0]))) == [1.0, -1.0]

    def test_tamanhos_diferentes(self):
        with pytest.raises(ValueError, match="mesmo tamanho"):
            calcular(np.array([1.0]), np.array([1.0, 2.0]))


class TestResumo:
    def test_estatisticas(self):
        resultado = resumo(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))

        assert resultado["n"] == 5
        assert resultado["media"] == pytest.approx(0.0)
        assert resultado["minimo"] == -2.0

    def test_vazio(self):
        with pytest.raises(ValueError):
            resumo(np.array([]))


class TestNormalidade:
    def test_residuos_zero(self):
        resultado = normalidade(np.zeros(50))

        assert resultado.aplicavel is False
        assert resultado.normal_5 is None

    def test_normal_passa(self):
        gerador = np.random.default_rng(42)
        resultado = normalidade(gerador.normal(0, 1, 300))

        assert resultado.aplicavel is True
        assert resultado.normal_5 is True

    def test_assimetrico_rejeita(self):
        resultado = normalidade(np.concatenate([np.zeros(100), np.full(50, 50.0)]))

        assert resultado.aplicavel is True
        assert resultado.normal_5 is False

    def test_poucos_pontos(self):
        with pytest.raises(ValueError):
            normalidade(np.array([1.0, 2.0]))


class TestHeterocedasticidade:
    def test_residuos_homocedasticos(self, base):
        gerador = np.random.default_rng(0)
        X = matriz_design(base)
        residuos = gerador.normal(0, 50, len(X))

        resultado = heterocedasticidade(residuos, X)

        assert resultado.homocedastico is True
        assert "não se rejeita" in resultado.conclusao

    def test_variancia_crescente_rejeita(self, base):
        X = matriz_design(base)
        escala = 1 + X["tamanho"].to_numpy() / 5
        gerador = np.random.default_rng(1)
        residuos = gerador.normal(0, 1, len(X)) * escala

        resultado = heterocedasticidade(residuos, X)

        assert resultado.homocedastico is False

    def test_tamanhos_incompativeis(self, base):
        with pytest.raises(ValueError):
            heterocedasticidade(np.zeros(3), matriz_design(base))
