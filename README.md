# Predição de valores de aluguel

[![CI](https://github.com/diegobelarmino/ml-aluguel/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/ml-aluguel/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Regressão linear múltipla sobre 100 imóveis: EDA, preparação, modelo, validação
cruzada, interpretação dos coeficientes e diagnóstico de resíduos — com as decisões
de limpeza justificadas, não assumidas.

Desafio da jornada de IA da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-regressao-linear-multipla).

## Resultado

| Métrica | Valor |
| --- | --- |
| R² no teste | **0,9898** |
| R² ajustado (OLS) | 0,9927 |
| MAE no teste | R$ 41,82 |
| RMSE no teste | R$ 51,44 |
| Validação cruzada (5 folds) | R² **0,9909 ± 0,0023** |
| Baseline (média do treino) | R² −0,0174 · MAE R$ 451,66 |

O baseline é o piso: prever a média erra R$ 451 por imóvel. O modelo erra R$ 42 —
é essa diferença que mostra o que a regressão agrega.

## Coeficientes

| Variável | Coeficiente | IC 95% | p-valor |
| --- | --- | --- | --- |
| tamanho (m²) | R$ 9,90 | 9,70 a 10,10 | < 0,0001 |
| quartos | R$ 101,32 | 94,83 a 107,81 | < 0,0001 |
| idade (anos) | −R$ 4,44 | −5,06 a −3,82 | < 0,0001 |
| garagem | R$ 144,34 | 126,16 a 162,53 | < 0,0001 |
| Periferia (vs. Centro) | R$ 292,12 | 268,98 a 315,27 | < 0,0001 |
| Subúrbio (vs. Centro) | R$ 176,74 | 155,42 a 198,06 | < 0,0001 |

Leitura: cada m² adicional vale ~R$ 10/mês, cada quarto ~R$ 100, cada ano de idade
custa ~R$ 4,44 e ter garagem vale ~R$ 144. Periferia e Subúrbio estão **acima** do
Centro neste dataset — o que é uma característica dos dados, não uma regra de mercado.

O beta padronizado responde "qual variável pesa mais": **tamanho** domina, seguido
de localização e quartos. O coeficiente bruto não serve para essa comparação, porque
m² e 0/1 não estão na mesma escala.

## Influência: quem realmente muda os coeficientes

A distância de Cook com limiar `4/n` aponta **6 imóveis influentes** — todos baratos
(R$ 1.435 a R$ 1.826). Os **5 imóveis caros que a referência descarta não estão entre eles**:
a interseção é **zero**.

Ou seja, a limpeza da referência remove pontos que não alteram os coeficientes e deixa
no modelo os que alteram. O critério certo para "quais pontos importam" é influência,
não percentil do alvo — e a base é pequena o bastante para que isso apareça.

## Diagnóstico

| Suposição | Teste | Resultado |
| --- | --- | --- |
| Normalidade dos resíduos | Shapiro-Wilk / Jarque-Bera | não se rejeita (p > 0,05) |
| Homocedasticidade | Breusch-Pagan | não se rejeita (p > 0,05) |
| Multicolinearidade | VIF | todos < 2 |
| Imputação | mediana (numéricas) e moda (localização) | dentro do pipeline, ajustada no treino |

As suposições do modelo se sustentam nesta base — diferente de um cenário com ruído
multiplicativo, onde a variância cresce com o nível e o teste de normalidade rejeita.

## As duas decisões que mudam o resultado

A resolução de referência faz duas escolhas que passam despercebidas porque as
métricas continuam altas:

**1. Descarta os imóveis mais caros antes do split.**
`df[df['valor_aluguel'] < df['valor_aluguel'].quantile(0.95)]` remove 5 imóveis —
justamente os que o modelo deveria aprender a prever. O teste deixa de conter os
casos difíceis, e a avaliação fica otimista.

**2. Cria as dummies de localização e não as usa.**
O `ColumnTransformer` recebe apenas `tamanho, quartos, idade, garagem`. A localização
nunca entra no modelo:

| Modelo | R² no teste |
| --- | --- |
| Com as 6 features | **0,9898** |
| Sem localização (como a referência) | 0,9276 |
| Sem localização + corte de 5% | 0,9857 |

A perda é de **6,2 pontos percentuais** de R² — e o coeficiente de localização, que
o desafio pede para interpretar, simplesmente não existe no modelo da referência.

Além disso, os imóveis removidos no passo 1 **não** são os influentes: a interseção com
a distância de Cook é vazia. O corte descarta os caros, que o modelo prevê bem, e mantém
os baratos que mais movem os coeficientes.

## Como rodar

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"
aluguel resumo
aluguel relatorio
aluguel prever --tamanho 100 --quartos 3 --idade 10 --garagem 1 --localizacao Suburbio
aluguel treinar
```

## Notebook

`notebooks/desafio.ipynb` — 28 células, execução passo a passo, com as saídas salvas.
A CI executa o notebook inteiro a cada push.

## Estrutura

```text
src/aluguel/
  dados.py        leitura, dummies → categoria, validação
  perfil.py       descritivas, correlação, outliers
  preparacao.py   pipeline: scaler + one-hot (Centro como referência)
  modelo.py       split, treino, métricas, CV, baseline, comparação
  inferencia.py   OLS: coeficientes, IC, p-valor, VIF, betas, previsão
  residuos.py     normalidade e homocedasticidade
  persistencia.py salvar e carregar pipeline (joblib)
  graficos.py     8 figuras
  relatorio.py    reports/relatorio.md
  cli.py          aluguel resumo | relatorio | prever | treinar
tests/            71 testes
reports/          relatorio.md + figuras
notebooks/        desafio.ipynb executado
```

## Decisões de método

- **Não descartar outlier do alvo.** Outlier é medido e reportado; cortar o topo do
  alvo antes do split enviesa a avaliação.
- **Localização como categoria**, com `drop="first"` e Centro como referência —
  evita a armadilha das dummies e deixa os coeficientes interpretáveis.
- **Padronização dentro do pipeline**, ajustada só no treino: sem vazamento.
- **Métrica com baseline**: R² sozinho não diz se o modelo é útil.
- **Coeficiente com intervalo**: sem IC, não dá para separar efeito de ruído.
- **Influência via Cook, não via percentil**: o ponto que importa é o que muda o
  coeficiente ao sair — não o que tem valor alto.
- **Imputação dentro do pipeline**: mediana/moda calculadas no treino, mesmo sem nulos
  na base — dados novos podem chegar incompletos.

## Limitações

- A base é pequena (100 imóveis) e sintética: relação linear, ruído homocedástico.
  Em dados reais, a relação costuma ser não linear e o erro cresce com o preço.
- Faltam variáveis que explicam aluguel de verdade: bairro, transporte, conservação,
  mobília, condomínio.
- Coeficiente não é causalidade: `garagem` pode capturar padrão de construção.
- O modelo prevê a média condicional — metade dos imóveis fica acima, metade abaixo.

## Licença

MIT
