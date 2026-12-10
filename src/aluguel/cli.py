"""Linha de comando do modelo de aluguel."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .dados import carregar
from .inferencia import matriz_design, prever_com_intervalo
from .modelo import (
    avaliar_sem_localizacao,
    baseline_media,
    dividir,
    treinar_e_avaliar,
    validacao_cruzada,
)
from .persistencia import salvar_modelo
from .relatorio import CAMINHO_PADRAO, gerar_relatorio
from .residuos import calcular, heterocedasticidade, normalidade


def _comando_resumo(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    modelo, resultado = treinar_e_avaliar(base)
    cv = validacao_cruzada(base)
    baseline = baseline_media(base)
    sem_local = avaliar_sem_localizacao(base)

    _, teste = dividir(base)
    previsto = modelo.predict(teste[["tamanho", "quartos", "idade", "garagem", "localizacao"]])
    resid = calcular(teste["aluguel"].to_numpy(), previsto)
    norm = normalidade(resid)
    bp = heterocedasticidade(resid, matriz_design(base).loc[teste.index])

    print(f"imóveis:        {len(base)}")
    print(f"R²:             {resultado.r2:.4f}")
    print(f"MAE:            R$ {resultado.mae:.2f}")
    print(f"RMSE:           R$ {resultado.rmse:.2f}")
    print(f"CV 5 folds:     R² {cv['r2_media']:.4f} ± {cv['r2_desvio']:.4f}")
    print(f"baseline:       R² {baseline['r2']:.4f} | MAE R$ {baseline['mae']:.2f}")
    print(f"sem localização: R² {sem_local:.4f}")
    print(f"normalidade:    {norm.conclusao}")
    print(f"homocedasticidade: {bp.conclusao}")
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    destino = gerar_relatorio(
        args.saida,
        None if args.sem_figuras else args.figuras,
        dados=args.dados,
    )
    print(f"relatório: {destino}")
    if not args.sem_figuras:
        print(f"figuras:   {args.figuras}")
    return 0


def _comando_prever(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    previsao = prever_com_intervalo(
        base,
        tamanho=args.tamanho,
        quartos=args.quartos,
        idade=args.idade,
        garagem=args.garagem,
        localizacao=args.localizacao,
        nivel=args.nivel,
    )

    print(
        f"imóvel: {args.tamanho} m², {args.quartos} quartos, {args.idade} anos, "
        f"garagem={args.garagem}, {args.localizacao}"
    )
    print(f"aluguel previsto: {previsao['previsao']:.2f}")
    print(
        f"IC {args.nivel:.0%} da média: {previsao['media_inferior']:.2f} a "
        f"{previsao['media_superior']:.2f}"
    )
    print(
        f"intervalo de previsão: {previsao['observacao_inferior']:.2f} a "
        f"{previsao['observacao_superior']:.2f}"
    )
    return 0


def _comando_treinar(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    modelo, resultado = treinar_e_avaliar(base)
    destino = salvar_modelo(modelo, args.saida)

    print(f"modelo salvo em: {destino}")
    print(f"R²:              {resultado.r2:.4f}")
    print(f"MAE:             R$ {resultado.mae:.2f}")
    return 0


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aluguel",
        description="Regressão linear múltipla para prever aluguel de imóveis.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    resumo = sub.add_parser("resumo", help="Números principais no terminal.")
    resumo.add_argument("--dados", default=CAMINHO_PADRAO)
    resumo.set_defaults(func=_comando_resumo)

    relatorio = sub.add_parser("relatorio", help="Gera reports/relatorio.md e as figuras.")
    relatorio.add_argument("--dados", default=CAMINHO_PADRAO)
    relatorio.add_argument("--saida", default="reports/relatorio.md")
    relatorio.add_argument("--figuras", default="reports/figuras")
    relatorio.add_argument("--sem-figuras", action="store_true")
    relatorio.set_defaults(func=_comando_relatorio)

    prever = sub.add_parser("prever", help="Prevê o aluguel de um imóvel.")
    prever.add_argument("--tamanho", type=float, required=True)
    prever.add_argument("--quartos", type=int, required=True)
    prever.add_argument("--idade", type=float, required=True)
    prever.add_argument("--garagem", type=int, choices=[0, 1], required=True)
    prever.add_argument("--localizacao", choices=["Centro", "Periferia", "Suburbio"], required=True)
    prever.add_argument("--nivel", type=float, default=0.95)
    prever.add_argument("--dados", default=CAMINHO_PADRAO)
    prever.set_defaults(func=_comando_prever)

    treinar = sub.add_parser("treinar", help="Treina e salva o pipeline em disco.")
    treinar.add_argument("--dados", default=CAMINHO_PADRAO)
    treinar.add_argument("--saida", default="models/modelo_aluguel.joblib")
    treinar.set_defaults(func=_comando_treinar)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)

    try:
        return int(args.func(args))
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
