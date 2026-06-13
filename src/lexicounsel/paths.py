from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_root() -> Path:
    return PROJECT_ROOT


def experiment_name() -> str:
    return os.getenv("LEXICOUNSEL_EXPERIMENT", os.getenv("LLM_EXPERIMENT", "exp1"))


def data_root() -> Path:
    return Path(os.getenv("LEXICOUNSEL_DATA_DIR", PROJECT_ROOT / "data"))


def prompts_root() -> Path:
    return Path(os.getenv("LEXICOUNSEL_PROMPTS_DIR", PROJECT_ROOT / "prompts"))


def results_root() -> Path:
    return Path(os.getenv("LEXICOUNSEL_RESULTS_DIR", PROJECT_ROOT / "results"))


def data_path(*parts: str) -> Path:
    return Path(
        os.getenv(
            "LEXICOUNSEL_EXPERIMENT_DATA_DIR",
            data_root() / "experiments" / experiment_name(),
        )
    ).joinpath(*parts)


def prompt_path(*parts: str) -> Path:
    return prompts_root().joinpath(experiment_name(), *parts)


def results_path(*parts: str) -> Path:
    return results_root().joinpath(experiment_name(), *parts)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def experiment_root() -> Path:
    return data_root() / "experiments" / experiment_name()
