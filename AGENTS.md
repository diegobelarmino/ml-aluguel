# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev]"
aluguel resumo
aluguel relatorio
aluguel prever --tamanho 100 --quartos 3 --idade 10 --garagem 1 --localizacao Suburbio
pytest
ruff check .
ruff format .
```

## Regras

- **Nunca descartar outlier do alvo antes do split.** A resolução de referência faz
  isso e enviesa a avaliação; aqui outlier é medido e mantido.
- **Localização sempre no modelo**, com `OneHotEncoder(drop="first")` e Centro como
  referência. Sem ela, o R² cai ~6 pontos.
- **Nenhum número à mão** no relatório: tudo vem de `src/aluguel/`.
- Coeficiente só entra no relatório com intervalo de confiança.
- Pontos influentes são identificados por distância de Cook, nunca por percentil do alvo.
- A imputação acontece dentro do pipeline, ajustada no treino.
- Métrica só é conclusiva ao lado do baseline.
- Mudança de comportamento exige teste.

## Estrutura

```text
src/aluguel/dados.py        leitura, categoria de localização, validação
src/aluguel/perfil.py       descritivas, correlação, outliers
src/aluguel/preparacao.py   pipeline de pré-processamento
src/aluguel/modelo.py       split, treino, métricas, CV, baseline
src/aluguel/inferencia.py   OLS, VIF, betas, previsão com intervalo
src/aluguel/residuos.py     normalidade e homocedasticidade
src/aluguel/graficos.py     figuras (Agg)
src/aluguel/relatorio.py    Markdown
src/aluguel/cli.py          argparse
```

## Armadilhas conhecidas

- As duas colunas de localização são mutuamente exclusivas; juntas viram três
  categorias (Centro quando ambas são falsas).
- Manter as três dummies + intercepto gera colinearidade perfeita (VIF infinito).
- `garagem` é 0/1; não padronizar não muda a previsão, mas muda a leitura do coeficiente.
- O notebook é executado pela CI; mantenha-o executável e com saídas atualizadas.
