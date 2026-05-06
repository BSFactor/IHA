from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def repo_python_root() -> Path:
    return project_root()


def configs_dir() -> Path:
    return project_root() / "configs"


def outputs_dir() -> Path:
    return project_root() / "outputs"


def resolve_model_path(model_name: str) -> str:
    model_path = Path(model_name)
    if model_path.exists():
        return str(model_path)
    return model_name


def load_simple_yaml(path: str | Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError:
        return _load_flat_yaml(path)

    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        return {}
    return data


def _load_flat_yaml(path: str | Path) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    current: Dict[str, Any] | None = None

    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            key = line.split(":", 1)[0].strip()
            current = {}
            output[key] = current
            continue
        if current is None:
            continue
        key_part, _, value_part = line.strip().partition(":")
        key = key_part.strip()
        value = value_part.strip().strip('"').strip("'")
        if value.lower() in {"true", "false"}:
            current[key] = value.lower() == "true"
            continue
        try:
            current[key] = int(value)
            continue
        except ValueError:
            pass
        try:
            current[key] = float(value)
            continue
        except ValueError:
            pass
        current[key] = value

    return output
