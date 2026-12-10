"""Regressão linear múltipla para predição de aluguel."""

from .dados import carregar, com_preco_por_m2, validar
from .inferencia import (
    ajustar_ols,
    coeficientes_padronizados,
    matriz_design,
    prever_com_intervalo,
    vif,
)
from .inferencia import (
    resumo as resumo_inferencia,
)
from .modelo import (
    Resultado,
    avaliar,
    avaliar_com_filtro_do_alvo,
    avaliar_sem_localizacao,
    baseline_media,
    dividir,
    treinar,
    treinar_e_avaliar,
    validacao_cruzada,
)
from .perfil import (
    correlacao_com_alvo,
    correlacoes,
    descritivas,
    outliers_iqr,
    resumo_por_localizacao,
)
from .persistencia import carregar_modelo, salvar_modelo
from .preparacao import construir_pipeline, construir_preprocessador
from .relatorio import gerar_relatorio
from .residuos import (
    calcular,
    heterocedasticidade,
    normalidade,
)
from .residuos import (
    resumo as resumo_residuos,
)

__version__ = "0.1.0"

__all__ = [
    "Resultado",
    "ajustar_ols",
    "avaliar",
    "avaliar_com_filtro_do_alvo",
    "avaliar_sem_localizacao",
    "baseline_media",
    "calcular",
    "carregar",
    "carregar_modelo",
    "coeficientes_padronizados",
    "com_preco_por_m2",
    "construir_pipeline",
    "construir_preprocessador",
    "correlacao_com_alvo",
    "correlacoes",
    "descritivas",
    "dividir",
    "gerar_relatorio",
    "heterocedasticidade",
    "matriz_design",
    "normalidade",
    "outliers_iqr",
    "prever_com_intervalo",
    "resumo_inferencia",
    "resumo_por_localizacao",
    "resumo_residuos",
    "salvar_modelo",
    "treinar",
    "treinar_e_avaliar",
    "validacao_cruzada",
    "validar",
    "vif",
]
