import joblib
import pytest

from aluguel.modelo import dividir, treinar
from aluguel.persistencia import carregar_modelo, salvar_modelo


def test_roundtrip(base, tmp_path):
    treino, _ = dividir(base)
    modelo = treinar(treino)
    caminho = salvar_modelo(modelo, tmp_path / "modelo.joblib")
    recarregado = carregar_modelo(caminho)

    amostra = base.head(3)
    assert list(recarregado.predict(amostra)) == pytest.approx(list(modelo.predict(amostra)))


def test_cria_diretorio(base, tmp_path):
    treino, _ = dividir(base)
    caminho = salvar_modelo(treinar(treino), tmp_path / "a" / "b" / "modelo.joblib")

    assert caminho.exists()


def test_arquivo_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        carregar_modelo(tmp_path / "nada.joblib")


def test_tipo_errado(tmp_path):
    caminho = tmp_path / "objeto.joblib"
    joblib.dump({"nao": "e um pipeline"}, caminho)

    with pytest.raises(TypeError, match="Pipeline"):
        carregar_modelo(caminho)
