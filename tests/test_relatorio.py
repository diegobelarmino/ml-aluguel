from aluguel.cli import main
from aluguel.relatorio import gerar_relatorio


def test_relatorio_tem_as_secoes(tmp_path):
    texto = gerar_relatorio(tmp_path / "relatorio.md").read_text(encoding="utf-8")

    for secao in (
        "Resumo",
        "1. Dados",
        "2. Análise exploratória",
        "3. Preparação",
        "4. Modelo",
        "5. Coeficientes e interpretação",
        "6. Resíduos",
        "7. Influência e faixas de preço",
        "8. Comparação com a resolução oficial",
        "9. Predição de exemplo",
        "10. Limitações",
    ):
        assert secao.lower() in texto.lower()


def test_relatorio_mostra_metricas_e_interpretacao(tmp_path):
    texto = gerar_relatorio(tmp_path / "relatorio.md").read_text(encoding="utf-8")

    assert "R² no teste" in texto
    assert "Validação cruzada" in texto
    assert "Cada **m²** adicional" in texto
    assert "VIF" in texto


def test_relatorio_compara_com_a_referencia(tmp_path):
    texto = gerar_relatorio(tmp_path / "relatorio.md").read_text(encoding="utf-8")

    assert "Descarta imóveis acima do percentil 95" in texto
    assert "a localização nunca entra no modelo" in texto


def test_relatorio_gera_nove_figuras(tmp_path):
    gerar_relatorio(tmp_path / "relatorio.md", tmp_path / "figuras")

    pngs = sorted(p.name for p in (tmp_path / "figuras").glob("*.png"))
    assert pngs == [
        "aluguel_por_localizacao.png",
        "coeficientes.png",
        "comparacao_limpeza.png",
        "diagnostico.png",
        "distribuicoes.png",
        "heatmap_correlacao.png",
        "qq_residuos.png",
        "real_previsto.png",
        "residuos.png",
    ]


def test_sem_figuras_nao_cria_pasta(tmp_path):
    gerar_relatorio(tmp_path / "relatorio.md")

    assert not (tmp_path / "figuras").exists()


def test_cli_resumo(capsys):
    codigo = main(["resumo"])
    saida = capsys.readouterr().out

    assert codigo == 0
    assert "imóveis:        100" in saida
    assert "sem localização" in saida
    assert "normalidade" in saida


def test_cli_prever(capsys):
    codigo = main(
        [
            "prever",
            "--tamanho",
            "100",
            "--quartos",
            "3",
            "--idade",
            "10",
            "--garagem",
            "1",
            "--localizacao",
            "Suburbio",
        ]
    )
    saida = capsys.readouterr().out

    assert codigo == 0
    assert "aluguel previsto" in saida
    assert "intervalo de previsão" in saida


def test_cli_treinar_salva_modelo(tmp_path, capsys):
    destino = tmp_path / "modelo.joblib"
    codigo = main(["treinar", "--saida", str(destino)])

    assert codigo == 0
    assert destino.exists()
    assert "modelo salvo em" in capsys.readouterr().out
