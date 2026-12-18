import tomllib
from pathlib import Path


def test_wheel_force_includes_models() -> None:
    config = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    wheel = config["tool"]["hatch"]["build"]["targets"]["wheel"]

    assert wheel["force-include"]["models"] == "models"


def test_dockerfile_copies_and_verifies_models() -> None:
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")

    assert "COPY models ./models" in dockerfile
    assert "python scripts/verify_models.py" in dockerfile
    assert '".[api,paddle]"' in dockerfile
