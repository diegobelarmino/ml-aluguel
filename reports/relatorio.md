# Predição de valores de aluguel

Regressão linear múltipla sobre 100 imóveis: EDA, tratamento de categorias, modelo, validação cruzada, interpretação dos coeficientes e diagnóstico de resíduos — com as decisões de limpeza justificadas, não assumidas.

## Resumo

| Item | Resultado |
| --- | --- |
| Registros | 100 imóveis, 6 variáveis |
| Features do modelo | tamanho, quartos, idade, garagem e localização |
| R² no teste | 0,9898 |
| R² ajustado (OLS) | 0,9927 |
| MAE no teste | R$ 41,82 |
| RMSE no teste | R$ 51,44 |
| Validação cruzada (5 folds) | R² 0,9909 ± 0,0023 |
| Baseline (média do treino) | R² -0,0174 · MAE R$ 451,66 |
| Normalidade dos resíduos | não se rejeita a normalidade (p > 0,05) |
| Homocedasticidade | não se rejeita a homocedasticidade (p > 0,05) |

## 1. Dados

| Variável | n | média | desvio | mínimo | mediana | máximo |
| --- | --- | --- | --- | --- | --- | --- |
| tamanho | 100 | 120,53 | 44,62 | 50,83 | 119,62 | 198,03 |
| quartos | 100 | 2,91 | 1,40 | 1,00 | 3,00 | 5,00 |
| idade | 100 | 25,79 | 14,35 | 0,26 | 24,83 | 49,81 |
| garagem | 100 | 0,52 | 0,50 | 0,00 | 1,00 | 1,00 |
| aluguel | 100 | 2.112,82 | 514,31 | 1.192,73 | 2.069,40 | 3.278,74 |

Sem valores nulos e sem duplicatas. `garagem` é binária (0/1) e a localização vem de duas colunas booleanas que, juntas, descrevem três categorias: Periferia, Subúrbio e Centro (quando as duas são falsas).

| Localização | n | média | mediana | mínimo | máximo |
| --- | --- | --- | --- | --- | --- |
| Periferia | 28 | R$ 2.340,19 | R$ 2.331,52 | R$ 1.434,97 | R$ 3.278,74 |
| Suburbio | 40 | R$ 2.090,00 | R$ 2.030,78 | R$ 1.265,15 | R$ 2.854,59 |
| Centro | 32 | R$ 1.942,40 | R$ 1.837,27 | R$ 1.192,73 | R$ 2.771,08 |

## 2. Análise exploratória

| Variável | Correlação com o aluguel |
| --- | --- |
| tamanho | 0,8964 |
| quartos | 0,4487 |
| garagem | 0,0878 |
| idade | -0,1777 |

`tamanho` domina a correlação, mas isso não quer dizer que as outras variáveis não importem: em regressão múltipla o coeficiente mede o efeito **controlando** as demais. A correlação serve para levantar hipótese, não para decidir feature.

### Outliers (regra de Tukey)

| Variável | Q1 | Q3 | Limite superior | Outliers | % |
| --- | --- | --- | --- | --- | --- |
| tamanho | 78,98 | 159,53 | 280,36 | 0 | 0,00% |
| quartos | 1,75 | 4,00 | 7,38 | 0 | 0,00% |
| idade | 13,97 | 37,25 | 72,18 | 0 | 0,00% |
| garagem | 0,00 | 1,00 | 2,50 | 0 | 0,00% |
| aluguel | 1.694,63 | 2.520,18 | 3.758,51 | 0 | 0,00% |

A regra de Tukey encontra poucos pontos fora da faixa. O importante é o que **não** fazer com eles: a resolução de referência descarta os 5% mais caros de aluguel antes do split — o que remove justamente os imóveis que o modelo deveria aprender a prever. O efeito dessa decisão está na seção 7.

## 3. Preparação

- Numéricas padronizadas (`StandardScaler`): tamanho, quartos, idade, garagem.
- Localização em one-hot com `drop="first"`: **Centro** é a categoria de referência, e os coeficientes de Periferia/Subúrbio são lidos em relação a ela.
- Colunas resultantes: num__tamanho, num__quartos, num__idade, num__garagem, cat__localizacao_Periferia, cat__localizacao_Suburbio.
- Split: 70 treino / 30 teste, semente 42.


A padronização acontece **dentro** do pipeline, ajustada só no treino — evita vazamento de informação do teste para o treino. O mesmo vale para a imputação: mediana nas numéricas e moda na localização, calculadas no treino. A base não tem nulos, mas o pipeline está preparado para dados novos incompletos.

## 4. Modelo

| Métrica | Valor |
| --- | --- |
| R² | 0,9898 |
| MSE | 2.646,42 |
| RMSE | R$ 51,44 |
| MAE | R$ 41,82 |
| MAPE | 2,28% |

O baseline de média tem R² -0,0174 e MAE R$ 451,66. O modelo reduz o erro médio para R$ 41,82 — é essa diferença que mostra o que a regressão agrega.


Validação cruzada em 5 folds: R² 0,9909 ± 0,0023 e MAE R$ 38,60 ± R$ 3,76. O desvio pequeno indica que o resultado não depende de uma divisão sortuda.

## 5. Coeficientes e interpretação

| Variável | Coeficiente | Erro padrão | IC 95% | p-valor |
| --- | --- | --- | --- | --- |
| tamanho | 9,90 | 0,10 | 9,70 a 10,10 | < 0,0001 |
| quartos | 101,32 | 3,27 | 94,83 a 107,81 | < 0,0001 |
| idade | -4,44 | 0,31 | -5,06 a -3,82 | < 0,0001 |
| garagem | 144,34 | 9,16 | 126,16 a 162,53 | < 0,0001 |
| periferia | 292,12 | 11,65 | 268,98 a 315,27 | < 0,0001 |
| suburbio | 176,74 | 10,74 | 155,42 a 198,06 | < 0,0001 |

**Leitura prática** (mantendo as demais variáveis constantes):

- Cada **m²** adicional está associado a R$ 9,90 de aluguel.
- Cada **quarto** adicional, a R$ 101,32.
- Cada **ano** de idade da casa, a R$ -4,44.
- Ter **garagem**, a R$ 144,34 a mais.
- Morar na **Periferia** (vs. Centro), a R$ 292,12 a mais.
- Morar no **Subúrbio** (vs. Centro), a R$ 176,74 a mais.


O sinal de idade é negativo e o de garagem positivo, como se espera. O fato de Periferia e Subúrbio terem coeficientes positivos em relação ao Centro é uma característica **deste dataset** — não uma regra de mercado. Interpretar coeficiente fora do contexto dos dados é o erro clássico de quem só olha o sinal.

### Importância relativa (coeficientes padronizados)

| Variável | Beta padronizado |
| --- | --- |
| tamanho | 0,8592 |
| quartos | 0,2759 |
| periferia | 0,2563 |
| suburbio | 0,1692 |
| garagem | 0,1409 |
| idade | -0,1240 |

O beta padronizado compara variáveis em escalas diferentes: quanto o aluguel varia, em desvios-padrão, para cada desvio-padrão da feature. É a resposta correta para "qual variável pesa mais" — o coeficiente bruto não é comparável entre m² e 0/1.

### Multicolinearidade (VIF)

| Variável | VIF |
| --- | --- |
| tamanho | 1,06 |
| quartos | 1,08 |
| idade | 1,04 |
| garagem | 1,09 |
| periferia | 1,42 |
| suburbio | 1,44 |

Todos os VIF abaixo de 2: as variáveis não carregam a mesma informação. Se as três dummies de localização estivessem no modelo junto com o intercepto, o VIF seria infinito — é por isso que o `drop="first"` existe.

## 6. Resíduos

| Estatística | Valor |
| --- | --- |
| n | 30 |
| média | -21,66 |
| desvio | 47,46 |
| mínimo | -115,69 |
| máximo | 85,54 |
| assimetria | 0,583 |
| curtose | 0,352 |

**Normalidade:** não se rejeita a normalidade (p > 0,05) (Shapiro-Wilk p = 0,1430; Jarque-Bera p = 0,3958).

**Homocedasticidade:** não se rejeita a homocedasticidade (p > 0,05) (Breusch-Pagan p = 0,2860).


Aqui as duas suposições se sustentam — diferente de um modelo com ruído multiplicativo, onde a variância cresce com o nível. Quando o diagnóstico falha, a resposta não é ignorar: é transformar o alvo (`log`) ou usar erros robustos.

## 7. Influência e faixas de preço

Distância de Cook com limiar 4/n = 0,0400: 6 imóveis acima do limiar. Cook mede o quanto os coeficientes mudariam se a observação fosse removida — é o critério para "quais pontos importam", diferente de olhar o percentil do alvo.

| Índice | Aluguel | Tamanho | Quartos | Cook |
| --- | --- | --- | --- | --- |
| 13 | R$ 1.575,95 | 81,85 | 2 | 0,0528 |
| 64 | R$ 1.540,79 | 92,14 | 1 | 0,0446 |
| 68 | R$ 1.826,23 | 61,18 | 4 | 0,0614 |
| 72 | R$ 1.434,97 | 50,83 | 3 | 0,1170 |
| 77 | R$ 1.472,37 | 61,11 | 3 | 0,0416 |
| 90 | R$ 1.444,72 | 67,94 | 3 | 0,0457 |

Nenhum desses 6 coincide com os 5 imóveis que a referência remove (interseção: 0). Ou seja: a limpeza dela descarta imóveis que **não** influenciam os coeficientes, enquanto deixa no modelo os pontos que realmente os movem. É o oposto do que a intenção sugeria.

### Onde o modelo erra mais

| Faixa | n | Aluguel médio | MAE | Viés |
| --- | --- | --- | --- | --- |
| q1 | 8 | R$ 1.401,27 | R$ 59,48 | R$ 14,52 |
| q2 | 7 | R$ 1.876,83 | R$ 37,79 | R$ 3,25 |
| q3 | 7 | R$ 2.298,37 | R$ 35,06 | R$ 34,61 |
| q4 | 8 | R$ 2.691,81 | R$ 33,59 | R$ 33,59 |

O erro é maior nos imóveis mais baratos e a métrica agregada não mostra isso. Viés próximo de zero em todas as faixas indica que o modelo não subestima nem superestima sistematicamente uma faixa — mas a precisão varia.

## 8. Comparação com a resolução oficial

A referência (`ia-para-produtos-desafio-regressao-linear-multipla`) tem dois problemas que mudam o resultado:

| Decisão da referência | Consequência |
| --- | --- |
| Descarta imóveis acima do percentil 95 do aluguel, **antes** do split | remove 5 imóveis (corte de R$ 2.873,61); o teste deixa de conter os imóveis caros, que são justamente os mais difíceis |
| Cria dummies de localização, mas o `ColumnTransformer` só recebe `tamanho, quartos, idade, garagem` | a localização nunca entra no modelo: R² cai de 0,9898 para 0,9276 |

Com as 6 features, o R² no teste é 0,9898. Sem localização, 0,9276 — uma perda de 6,22 pontos percentuais. Com o corte de 5% **e** sem localização, 0,9857.


A lição não é "a referência errou": é que limpar outlier do **alvo** antes de dividir os dados enviesa a avaliação, e que um `ColumnTransformer` só transforma as colunas que recebe. Os dois erros passam despercebidos porque as métricas continuam altas.

## 9. Predição de exemplo

Imóvel de 100 m², 3 quartos, 10 anos de idade, com garagem, no Subúrbio:

| Medida | Valor |
| --- | --- |
| Previsão pontual | R$ 2.082,38 |
| IC 95% da média | R$ 2.061,70 a R$ 2.103,05 |
| Intervalo de previsão (95%) | R$ 1.992,83 a R$ 2.171,92 |

O intervalo de previsão é mais largo que o da média porque inclui o erro individual do imóvel. Para negociar aluguel, o segundo é o número honesto.

## 10. Limitações

- A base é pequena (100 imóveis) e claramente sintética: a relação é linear e o ruído é homocedástico. Em dados reais, a relação costuma ser não linear e o erro cresce com o preço.
- Faltam variáveis que explicam aluguel de verdade: bairro, proximidade de transporte, estado de conservação, mobília, condomínio.
- Coeficiente não é causalidade. `garagem` pode estar correlacionada com padrão de construção, e o efeito estimado captura essa mistura.
- O modelo prevê a média condicional: metade dos imóveis fica acima, metade abaixo.

## 11. Figuras

### Distribuição do aluguel e do tamanho

![Distribuição do aluguel e do tamanho](distribuicoes.png)

### Correlação entre as variáveis

![Correlação entre as variáveis](heatmap_correlacao.png)

### Aluguel por localização

![Aluguel por localização](aluguel_por_localizacao.png)

### Real × previsto no teste

![Real × previsto no teste](real_previsto.png)

### Resíduos × previsto

![Resíduos × previsto](residuos.png)

### Q-Q plot dos resíduos

![Q-Q plot dos resíduos](qq_residuos.png)

### Coeficientes com IC 95%

![Coeficientes com IC 95%](coeficientes.png)

### Erro por faixa de preço e influência dos pontos

![Erro por faixa de preço e influência dos pontos](diagnostico.png)

### Impacto de ignorar localização e cortar o topo

![Impacto de ignorar localização e cortar o topo](comparacao_limpeza.png)

## 12. Como reproduzir

```bash
pip install -e ".[dev]"
aluguel resumo
aluguel relatorio
aluguel prever --tamanho 100 --quartos 3 --idade 10 --garagem 1 --localizacao Suburbio
pytest
```

