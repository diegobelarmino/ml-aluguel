from pathlib import Path

import pandas as pd
import pytest

from aluguel.dados import carregar

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "raw" / "dataset_aluguel.csv"


@pytest.fixture(scope="session")
def base() -> pd.DataFrame:
    return carregar(CSV)
