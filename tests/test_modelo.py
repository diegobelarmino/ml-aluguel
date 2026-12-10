import pytest

from aluguel.modelo import (
    Resultado,
    avaliar,
    avaliar_com_filtro_do_alvo,
    avaliar_sem_localizacao,
    baseline_media,
    dividir,
    erro_por_faixa,
    treinar,
    treinar_e_avaliar,
    validacao_cruzada,
)


class TestDivisao:
    def test_tamanhos(self, base):
        treino, teste = dividir(base, fracao_teste=0.3)

        assert len(treino) == 70
        assert len(teste) == 30

    def test_reprodutivel(self, base):
        a, _ = dividir(base, semente=7)
        b, _ = dividir(base, semente=7)

        assert a.index.tolist() == b.index.tolist()

    def test_fracao_invalida(self, base):
        with pytest.raises(ValueError):
            dividir(base, fracao_teste=2)


class TestModelo:
    def test_metricas_boas(self, base):
        _, resultado = treinar_e_avaliar(base)

        assert isinstance(resultado, Resultado)
        assert resultado.r2 > 0.95
        assert resultado.mae < 150
        assert resultado.mape < 10

    def test_inclui_localizacao(self, base):
        treino, _ = dividir(base)
        modelo = treinar(treino)

        assert "localizacao" in modelo.named_steps["preprocessamento"].feature_names_in_

    def test_avaliar_devolve_metricas(self, base):
        treino, teste = dividir(base)
        metricas = avaliar(treinar(treino), teste)

        assert set(metricas) == {"r2", "mse", "rmse", "mae", "mape"}
        assert metricas["rmse"] >= metricas["mae"]

    def test_sem_localizacao_perde_r2(self, base):
        _, resultado = treinar_e_avaliar(base)
        r2_sem = avaliar_sem_localizacao(base)

        assert r2_sem < resultado.r2
        assert r2_sem == pytest.approx(0.9276, abs=0.01)


class TestValidacaoCruzada:
    def test_resultado_estavel(self, base):
        cv = validacao_cruzada(base, n_splits=5)

        assert cv["r2_media"] > 0.95
        assert cv["r2_desvio"] < 0.05
        assert cv["mae_media"] > 0

    def test_folds_invalidos(self, base):
        with pytest.raises(ValueError):
            validacao_cruzada(base, n_splits=1)


class TestBaseline:
    def test_baseline_e_pior(self, base):
        _, resultado = treinar_e_avaliar(base)
        baseline = baseline_media(base)

        assert baseline["r2"] < resultado.r2
        assert baseline["mae"] > resultado.mae
        assert baseline["media"] == pytest.approx(base["aluguel"].mean(), abs=200)


class TestFiltroDaReferencia:
    def test_remove_cinco_imoveis(self, base):
        filtro = avaliar_com_filtro_do_alvo(base)

        assert filtro["n_removidos"] == 5
        assert filtro["corte"] > 2800

    def test_r2_continua_alto_mas_avaliacao_e_enviesada(self, base):
        filtro = avaliar_com_filtro_do_alvo(base)

        assert 0.9 < filtro["r2"] < 1.0


class TestErroPorFaixa:
    def test_quatro_faixas(self, base):
        treino, teste = dividir(base)
        tabela = erro_por_faixa(treinar(treino), teste)

        assert list(tabela.index) == ["q1", "q2", "q3", "q4"]
        assert tabela["mae"].min() > 0
        assert tabela["n"].sum() == len(teste)

    def test_vies_proximo_de_zero(self, base):
        treino, teste = dividir(base)
        tabela = erro_por_faixa(treinar(treino), teste)

        assert tabela["vies"].abs().max() < 200
