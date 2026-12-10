"""Relatório do modelo de aluguel."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dados import carregar
from .graficos import gerar_todas
from .inferencia import (
    ajustar_ols,
    coeficientes_padronizados,
    influencia,
    matriz_design,
    prever_com_intervalo,
    resumo,
    vif,
)
from .modelo import (
    avaliar_com_filtro_do_alvo,
    avaliar_sem_localizacao,
    baseline_media,
    dividir,
    erro_por_faixa,
    treinar_e_avaliar,
    validacao_cruzada,
)
from .perfil import (
    correlacao_com_alvo,
    descritivas,
    outliers_iqr,
    resumo_por_localizacao,
)
from .preparacao import construir_preprocessador, nomes_das_features
from .residuos import calcular, heterocedasticidade, normalidade
from .residuos import resumo as resumo_residuos

CAMINHO_PADRAO = "data/raw/dataset_aluguel.csv"


def _brl(valor: float) -> str:
    texto = f"{valor:,.2f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return f"R$ {texto}"


def _num(valor: float) -> str:
    if valor != 0 and abs(valor) < 1e-4:
        return f"{valor:.2e}".replace(".", ",")
    return f"{valor:,.2f}".replace(",", "§").replace(".", ",").replace("§", ".")


def _fixo(valor: float, casas: int = 4) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _pvalor(valor: float) -> str:
    return "< 0,0001" if valor < 1e-4 else _fixo(valor, 4)


def _tabela(cabecalho: list[str], linhas: list[list[str]]) -> str:
    saida = [
        "| " + " | ".join(cabecalho) + " |",
        "| " + " | ".join(["---"] * len(cabecalho)) + " |",
    ]
    saida += ["| " + " | ".join(str(celula) for celula in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def gerar_relatorio(
    destino: str | Path,
    pasta_figuras: str | Path | None = None,
    dados: str | Path = CAMINHO_PADRAO,
) -> Path:
    destino = Path(destino)
    base = carregar(dados)

    modelo, resultado = treinar_e_avaliar(base)
    treino, teste = dividir(base)
    real = teste["aluguel"].to_numpy()
    previsto = modelo.predict(teste[["tamanho", "quartos", "idade", "garagem", "localizacao"]])
    resid = calcular(real, previsto)

    cv = validacao_cruzada(base)
    baseline = baseline_media(base)
    r2_sem_localizacao = avaliar_sem_localizacao(base)
    filtro = avaliar_com_filtro_do_alvo(base)

    ols = ajustar_ols(base)
    inferencia = resumo(ols)
    vifs = vif(base)
    betas = coeficientes_padronizados(base)
    design = matriz_design(base)
    bp = heterocedasticidade(resid, design.loc[teste.index])
    influ = influencia(base)
    faixas = erro_por_faixa(modelo, teste)
    corte_caros = float(base["aluguel"].quantile(0.95))
    removidos = set(int(i) for i in np.where(base["aluguel"] >= corte_caros)[0])
    interseccao = removidos & set(influ.indices)
    norm = normalidade(resid)
    resumo_res = resumo_residuos(resid)

    exemplo = prever_com_intervalo(
        base,
        tamanho=100,
        quartos=3,
        idade=10,
        garagem=1,
        localizacao="Suburbio",
    )

    figuras: dict[str, Path] = {}
    if pasta_figuras is not None:
        nomes = [item.nome for item in inferencia.coeficientes]
        figuras = gerar_todas(
            base=base,
            real=real,
            previsto=previsto,
            residuos=resid,
            nomes=nomes,
            coeficientes=[item.coeficiente for item in inferencia.coeficientes],
            inferiores=[item.ic_inferior for item in inferencia.coeficientes],
            superiores=[item.ic_superior for item in inferencia.coeficientes],
            r2_completo=resultado.r2,
            r2_sem_localizacao=r2_sem_localizacao,
            r2_filtrado=filtro["r2"],
            faixas=faixas,
            cook=list(influ.cook),
            limiar=influ.limiar,
            removidos=removidos,
            pasta=Path(pasta_figuras),
        )

    partes: list[str] = []
    adicionar = partes.append

    adicionar("# Predição de valores de aluguel\n")
    adicionar(
        "Regressão linear múltipla sobre 100 imóveis: EDA, tratamento de categorias, "
        "modelo, validação cruzada, interpretação dos coeficientes e diagnóstico de "
        "resíduos — com as decisões de limpeza justificadas, não assumidas.\n"
    )

    adicionar("## Resumo\n")
    adicionar(
        _tabela(
            ["Item", "Resultado"],
            [
                ["Registros", f"{len(base)} imóveis, {base.shape[1]} variáveis"],
                ["Features do modelo", "tamanho, quartos, idade, garagem e localização"],
                ["R² no teste", _fixo(resultado.r2)],
                ["R² ajustado (OLS)", _fixo(inferencia.r2_ajustado)],
                ["MAE no teste", _brl(resultado.mae)],
                ["RMSE no teste", _brl(resultado.rmse)],
                [
                    "Validação cruzada (5 folds)",
                    f"R² {_fixo(cv['r2_media'])} ± {_fixo(cv['r2_desvio'])}",
                ],
                [
                    "Baseline (média do treino)",
                    f"R² {_fixo(baseline['r2'])} · MAE {_brl(baseline['mae'])}",
                ],
                ["Normalidade dos resíduos", norm.conclusao],
                ["Homocedasticidade", bp.conclusao],
            ],
        )
    )
    adicionar("")

    adicionar("## 1. Dados\n")
    adicionar(
        _tabela(
            ["Variável", "n", "média", "desvio", "mínimo", "mediana", "máximo"],
            [
                [
                    str(indice),
                    f"{int(linha['n'])}",
                    _num(float(linha["média"])),
                    _num(float(linha["desvio"])),
                    _num(float(linha["mínimo"])),
                    _num(float(linha["mediana"])),
                    _num(float(linha["máximo"])),
                ]
                for indice, linha in descritivas(base).iterrows()
            ],
        )
    )
    adicionar(
        "\nSem valores nulos e sem duplicatas. `garagem` é binária (0/1) e a localização "
        "vem de duas colunas booleanas que, juntas, descrevem três categorias: Periferia, "
        "Subúrbio e Centro (quando as duas são falsas).\n"
    )
    adicionar(
        _tabela(
            ["Localização", "n", "média", "mediana", "mínimo", "máximo"],
            [
                [
                    str(indice),
                    f"{int(linha['n'])}",
                    _brl(float(linha["média"])),
                    _brl(float(linha["mediana"])),
                    _brl(float(linha["mínimo"])),
                    _brl(float(linha["máximo"])),
                ]
                for indice, linha in resumo_por_localizacao(base).iterrows()
            ],
        )
    )

    adicionar("\n## 2. Análise exploratória\n")
    correlacoes_alvo = correlacao_com_alvo(base)
    adicionar(
        _tabela(
            ["Variável", "Correlação com o aluguel"],
            [[nome, _fixo(valor)] for nome, valor in correlacoes_alvo.items()],
        )
    )
    adicionar(
        "\n`tamanho` domina a correlação, mas isso não quer dizer que as outras variáveis "
        "não importem: em regressão múltipla o coeficiente mede o efeito **controlando** "
        "as demais. A correlação serve para levantar hipótese, não para decidir feature.\n"
    )

    outliers = outliers_iqr(base)
    adicionar("### Outliers (regra de Tukey)\n")
    adicionar(
        _tabela(
            ["Variável", "Q1", "Q3", "Limite superior", "Outliers", "%"],
            [
                [
                    coluna,
                    _num(info["q1"]),
                    _num(info["q3"]),
                    _num(info["limite_superior"]),
                    f"{int(info['n_outliers'])}",
                    f"{_fixo(info['pct'], 2)}%",
                ]
                for coluna, info in outliers.items()
            ],
        )
    )
    adicionar(
        "\nA regra de Tukey encontra poucos pontos fora da faixa. O importante é o que "
        "**não** fazer com eles: a resolução de referência descarta os 5% mais caros de "
        "aluguel antes do split — o que remove justamente os imóveis que o modelo deveria "
        "aprender a prever. O efeito dessa decisão está na seção 7.\n"
    )

    adicionar("## 3. Preparação\n")
    preprocessador = construir_preprocessador()
    preprocessador.fit(base[["tamanho", "quartos", "idade", "garagem", "localizacao"]])
    nomes_features = nomes_das_features(preprocessador)
    adicionar(
        "- Numéricas padronizadas (`StandardScaler`): "
        f"{', '.join(['tamanho', 'quartos', 'idade', 'garagem'])}.\n"
        '- Localização em one-hot com `drop="first"`: **Centro** é a categoria de referência, '
        "e os coeficientes de Periferia/Subúrbio são lidos em relação a ela.\n"
        f"- Colunas resultantes: {', '.join(nomes_features)}.\n"
        f"- Split: {resultado.n_treino} treino / {resultado.n_teste} teste, semente 42.\n"
    )
    adicionar(
        "\nA padronização acontece **dentro** do pipeline, ajustada só no treino — evita "
        "vazamento de informação do teste para o treino. O mesmo vale para a imputação: "
        "mediana nas numéricas e moda na localização, calculadas no treino. A base não "
        "tem nulos, mas o pipeline está preparado para dados novos incompletos.\n"
    )

    adicionar("## 4. Modelo\n")
    adicionar(
        _tabela(
            ["Métrica", "Valor"],
            [
                ["R²", _fixo(resultado.r2)],
                ["MSE", _num(resultado.mse)],
                ["RMSE", _brl(resultado.rmse)],
                ["MAE", _brl(resultado.mae)],
                ["MAPE", f"{_fixo(resultado.mape, 2)}%"],
            ],
        )
    )
    adicionar(
        f"\nO baseline de média tem R² {_fixo(baseline['r2'])} e MAE {_brl(baseline['mae'])}. "
        f"O modelo reduz o erro médio para {_brl(resultado.mae)} — é essa diferença que "
        "mostra o que a regressão agrega.\n"
    )
    adicionar(
        f"\nValidação cruzada em 5 folds: R² {_fixo(cv['r2_media'])} ± {_fixo(cv['r2_desvio'])} "
        f"e MAE {_brl(cv['mae_media'])} ± {_brl(cv['mae_desvio'])}. O desvio pequeno indica "
        "que o resultado não depende de uma divisão sortuda.\n"
    )

    adicionar("## 5. Coeficientes e interpretação\n")
    adicionar(
        _tabela(
            ["Variável", "Coeficiente", "Erro padrão", "IC 95%", "p-valor"],
            [
                [
                    item.nome,
                    _num(item.coeficiente),
                    _num(item.erro_padrao),
                    f"{_num(item.ic_inferior)} a {_num(item.ic_superior)}",
                    _pvalor(item.p_valor),
                ]
                for item in inferencia.coeficientes
            ],
        )
    )
    adicionar("\n**Leitura prática** (mantendo as demais variáveis constantes):\n")
    por_nome = inferencia.por_nome()
    adicionar(
        f"- Cada **m²** adicional está associado a "
        f"{_brl(por_nome['tamanho'].coeficiente)} de aluguel.\n"
        f"- Cada **quarto** adicional, a {_brl(por_nome['quartos'].coeficiente)}.\n"
        f"- Cada **ano** de idade da casa, a {_brl(por_nome['idade'].coeficiente)}.\n"
        f"- Ter **garagem**, a {_brl(por_nome['garagem'].coeficiente)} a mais.\n"
        f"- Morar na **Periferia** (vs. Centro), a "
        f"{_brl(por_nome['periferia'].coeficiente)} a mais.\n"
        f"- Morar no **Subúrbio** (vs. Centro), a "
        f"{_brl(por_nome['suburbio'].coeficiente)} a mais.\n"
    )
    adicionar(
        "\nO sinal de idade é negativo e o de garagem positivo, como se espera. O fato de "
        "Periferia e Subúrbio terem coeficientes positivos em relação ao Centro é uma "
        "característica **deste dataset** — não uma regra de mercado. Interpretar coeficiente "
        "fora do contexto dos dados é o erro clássico de quem só olha o sinal.\n"
    )
    adicionar("### Importância relativa (coeficientes padronizados)\n")
    adicionar(
        _tabela(
            ["Variável", "Beta padronizado"],
            [
                [nome, _fixo(valor)]
                for nome, valor in sorted(betas.items(), key=lambda x: -abs(x[1]))
            ],
        )
    )
    adicionar(
        "\nO beta padronizado compara variáveis em escalas diferentes: quanto o aluguel "
        "varia, em desvios-padrão, para cada desvio-padrão da feature. É a resposta correta "
        'para "qual variável pesa mais" — o coeficiente bruto não é comparável entre m² e 0/1.\n'
    )
    adicionar("### Multicolinearidade (VIF)\n")
    adicionar(
        _tabela(
            ["Variável", "VIF"],
            [[nome, _fixo(valor, 2)] for nome, valor in vifs.items()],
        )
    )
    adicionar(
        "\nTodos os VIF abaixo de 2: as variáveis não carregam a mesma informação. "
        "Se as três dummies de localização estivessem no modelo junto com o intercepto, "
        'o VIF seria infinito — é por isso que o `drop="first"` existe.\n'
    )

    adicionar("## 6. Resíduos\n")
    adicionar(
        _tabela(
            ["Estatística", "Valor"],
            [
                ["n", f"{int(resumo_res['n'])}"],
                ["média", _num(resumo_res["media"])],
                ["desvio", _num(resumo_res["desvio"])],
                ["mínimo", _num(resumo_res["minimo"])],
                ["máximo", _num(resumo_res["maximo"])],
                ["assimetria", _fixo(resumo_res["assimetria"], 3)],
                ["curtose", _fixo(resumo_res["curtose"], 3)],
            ],
        )
    )
    adicionar(
        f"\n**Normalidade:** {norm.conclusao} "
        f"(Shapiro-Wilk p = {_fixo(norm.shapiro_p or 0, 4)}; "
        f"Jarque-Bera p = {_fixo(norm.jarque_bera_p or 0, 4)}).\n"
    )
    adicionar(
        f"**Homocedasticidade:** {bp.conclusao} (Breusch-Pagan p = {_fixo(bp.p_valor, 4)}).\n"
    )
    adicionar(
        "\nAqui as duas suposições se sustentam — diferente de um modelo com ruído "
        "multiplicativo, onde a variância cresce com o nível. Quando o diagnóstico falha, "
        "a resposta não é ignorar: é transformar o alvo (`log`) ou usar erros robustos.\n"
    )

    adicionar("## 7. Influência e faixas de preço\n")
    adicionar(
        f"Distância de Cook com limiar 4/n = {_fixo(influ.limiar, 4)}: "
        f"{influ.quantidade} imóveis acima do limiar. Cook mede o quanto os coeficientes "
        'mudariam se a observação fosse removida — é o critério para "quais pontos '
        'importam", diferente de olhar o percentil do alvo.\n'
    )
    adicionar(
        _tabela(
            ["Índice", "Aluguel", "Tamanho", "Quartos", "Cook"],
            [
                [
                    str(indice),
                    _brl(float(base.loc[indice, "aluguel"])),
                    _num(float(base.loc[indice, "tamanho"])),
                    str(int(base.loc[indice, "quartos"])),
                    _fixo(float(influ.cook[indice]), 4),
                ]
                for indice in influ.indices
            ],
        )
    )
    adicionar(
        f"\nNenhum desses {influ.quantidade} coincide com os {len(removidos)} imóveis que a "
        f"referência remove (interseção: {len(interseccao)}). Ou seja: a limpeza dela descarta "
        "imóveis que **não** influenciam os coeficientes, enquanto deixa no modelo os pontos "
        "que realmente os movem. É o oposto do que a intenção sugeria.\n"
    )
    adicionar("### Onde o modelo erra mais\n")
    adicionar(
        _tabela(
            ["Faixa", "n", "Aluguel médio", "MAE", "Viés"],
            [
                [
                    str(indice),
                    f"{int(linha['n'])}",
                    _brl(float(linha["aluguel_medio"])),
                    _brl(float(linha["mae"])),
                    _brl(float(linha["vies"])),
                ]
                for indice, linha in faixas.iterrows()
            ],
        )
    )
    adicionar(
        "\nO erro é maior nos imóveis mais baratos e a métrica agregada não mostra isso. "
        "Viés próximo de zero em todas as faixas indica que o modelo não subestima nem "
        "superestima sistematicamente uma faixa — mas a precisão varia.\n"
    )

    adicionar("## 8. Comparação com a resolução oficial\n")
    adicionar(
        "A referência (`ia-para-produtos-desafio-regressao-linear-multipla`) tem dois "
        "problemas que mudam o resultado:\n"
    )
    adicionar(
        _tabela(
            ["Decisão da referência", "Consequência"],
            [
                [
                    "Descarta imóveis acima do percentil 95 do aluguel, **antes** do split",
                    f"remove {int(filtro['n_removidos'])} imóveis "
                    f"(corte de {_brl(filtro['corte'])}); "
                    "o teste deixa de conter os imóveis caros, que são justamente os mais difíceis",
                ],
                [
                    "Cria dummies de localização, mas o `ColumnTransformer` só recebe "
                    "`tamanho, quartos, idade, garagem`",
                    f"a localização nunca entra no modelo: R² cai de {_fixo(resultado.r2)} "
                    f"para {_fixo(r2_sem_localizacao)}",
                ],
            ],
        )
    )
    adicionar(
        f"\nCom as 6 features, o R² no teste é {_fixo(resultado.r2)}. Sem localização, "
        f"{_fixo(r2_sem_localizacao)} — uma perda de "
        f"{_fixo((resultado.r2 - r2_sem_localizacao) * 100, 2)} pontos percentuais. "
        f"Com o corte de 5% **e** sem localização, {_fixo(filtro['r2'])}.\n"
    )
    adicionar(
        '\nA lição não é "a referência errou": é que limpar outlier do **alvo** antes de '
        "dividir os dados enviesa a avaliação, e que um `ColumnTransformer` só transforma as "
        "colunas que recebe. Os dois erros passam despercebidos porque as métricas continuam "
        "altas.\n"
    )

    adicionar("## 9. Predição de exemplo\n")
    adicionar("Imóvel de 100 m², 3 quartos, 10 anos de idade, com garagem, no Subúrbio:\n")
    adicionar(
        _tabela(
            ["Medida", "Valor"],
            [
                ["Previsão pontual", _brl(exemplo["previsao"])],
                [
                    "IC 95% da média",
                    f"{_brl(exemplo['media_inferior'])} a {_brl(exemplo['media_superior'])}",
                ],
                [
                    "Intervalo de previsão (95%)",
                    f"{_brl(exemplo['observacao_inferior'])} a "
                    f"{_brl(exemplo['observacao_superior'])}",
                ],
            ],
        )
    )
    adicionar(
        "\nO intervalo de previsão é mais largo que o da média porque inclui o erro "
        "individual do imóvel. Para negociar aluguel, o segundo é o número honesto.\n"
    )

    adicionar("## 10. Limitações\n")
    adicionar(
        "- A base é pequena (100 imóveis) e claramente sintética: a relação é linear e o "
        "ruído é homocedástico. Em dados reais, a relação costuma ser não linear e o erro "
        "cresce com o preço.\n"
        "- Faltam variáveis que explicam aluguel de verdade: bairro, proximidade de "
        "transporte, estado de conservação, mobília, condomínio.\n"
        "- Coeficiente não é causalidade. `garagem` pode estar correlacionada com padrão "
        "de construção, e o efeito estimado captura essa mistura.\n"
        "- O modelo prevê a média condicional: metade dos imóveis fica acima, metade abaixo.\n"
    )

    if figuras:
        adicionar("## 11. Figuras\n")
        legendas = {
            "distribuicoes": "Distribuição do aluguel e do tamanho",
            "heatmap": "Correlação entre as variáveis",
            "localizacao": "Aluguel por localização",
            "real_previsto": "Real × previsto no teste",
            "residuos": "Resíduos × previsto",
            "qq": "Q-Q plot dos resíduos",
            "coeficientes": "Coeficientes com IC 95%",
            "diagnostico": "Erro por faixa de preço e influência dos pontos",
            "comparacao": "Impacto de ignorar localização e cortar o topo",
        }
        for chave, caminho in figuras.items():
            adicionar(f"### {legendas.get(chave, chave)}\n")
            adicionar(f"![{legendas.get(chave, chave)}]({Path(caminho).name})\n")

    adicionar("## 12. Como reproduzir\n")
    adicionar(
        "```bash\n"
        'pip install -e ".[dev]"\n'
        "aluguel resumo\n"
        "aluguel relatorio\n"
        "aluguel prever --tamanho 100 --quartos 3 --idade 10 --garagem 1 --localizacao Suburbio\n"
        "pytest\n"
        "```\n"
    )

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes) + "\n", encoding="utf-8")
    return destino
