# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

### Adicionado

- Imputação de valores ausentes dentro do pipeline (mediana e moda), com teste de
  previsão em dados incompletos e tratamento de categoria desconhecida.
- Distância de Cook para identificar pontos influentes, com comparação contra o corte
  de percentil usado pela referência.
- Erro e viés por faixa de aluguel (quartis) e figura de diagnóstico correspondente.

## [0.1.0] - 2026-12-10

### Adicionado

- Leitura e validação do CSV de aluguel (100 imóveis), com as duas dummies de
  localização convertidas em uma categoria única.
- EDA com descritivas, correlação, outliers por IQR e resumo por localização.
- Pipeline de preparação com padronização e one-hot (`drop="first"`, Centro como
  referência), ajustado apenas no treino.
- Regressão linear múltipla com MSE, RMSE, MAE, MAPE e R², além de validação
  cruzada em 5 folds e baseline de média.
- Inferência OLS: coeficientes, erro padrão, IC 95%, p-valor, R² ajustado, VIF e
  coeficientes padronizados.
- Diagnóstico de resíduos com Shapiro-Wilk, Jarque-Bera, D'Agostino e Breusch-Pagan.
- Predição com intervalo de confiança da média e intervalo de previsão individual.
- CLI `aluguel resumo | relatorio | prever | treinar`.
- Relatório em Markdown e oito figuras geradas por código.
- Notebook executável validado pela CI.
- 64 testes e CI em Python 3.10–3.13.

[Não lançado]: https://github.com/diegobelarmino/ml-aluguel/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/diegobelarmino/ml-aluguel/releases/tag/v0.1.0
