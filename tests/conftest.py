import pytest

from tests.eager_reference import use_oracle_on_cpu


@pytest.fixture(autouse=True)
def _oracle_stands_in_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    use_oracle_on_cpu(monkeypatch)
