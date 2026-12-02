from __future__ import annotations

import copy
import hashlib
import os
import platform
import subprocess
from abc import ABC, abstractmethod
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from creativity_eval.config import ModelConfig


class VLMBackend(ABC):
    def __init__(self, config: ModelConfig, seed: int):
        self.config = config
        self.seed = seed

    @abstractmethod
    def generate(
        self, image_path: Path, system_prompt: str, user_prompt: str, generation_seed: int
    ) -> str:
        """Return the model's unmodified text response."""

    @abstractmethod
    def runtime_provenance(self) -> dict[str, Any]:
        """Return JSON-serializable model, software, host, and hardware provenance."""


def build_runtime_provenance(
    config: ModelConfig,
    *,
    model_class: str,
    resolved_model_commit: str | None,
    software: dict[str, str | None],
    hardware: dict[str, Any],
) -> dict[str, Any]:
    """Build the shared, versioned provenance envelope used by every backend."""
    requested_revision = config.backend_options.get("revision")
    if requested_revision is not None:
        requested_revision = str(requested_revision)
    return {
        "schema_version": 2,
        "backend": config.backend,
        "host": {
            "hostname": platform.node() or "unknown",
            "platform": platform.platform(),
            "python_version": platform.python_version(),
        },
        "scheduler": {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "slurm_cluster_name": os.environ.get("SLURM_CLUSTER_NAME"),
            "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        },
        "model": {
            "requested_name": config.model,
            "requested_revision": requested_revision,
            "resolved_commit": resolved_model_commit,
            "class": model_class,
        },
        "evaluator": evaluator_provenance(),
        "software": software,
        "hardware": hardware,
    }


def copy_runtime_provenance(provenance: dict[str, Any]) -> dict[str, Any]:
    """Prevent callers from mutating the backend's captured runtime snapshot."""
    return copy.deepcopy(provenance)


def evaluator_provenance() -> dict[str, Any]:
    package_root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    source_files = sorted(package_root.rglob("*.py"), key=lambda path: path.as_posix())
    for source_path in source_files:
        relative = source_path.relative_to(package_root).as_posix().encode("utf-8")
        content = source_path.read_bytes()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    try:
        package_version = version("vlm-creativity-eval")
    except PackageNotFoundError:
        package_version = "uninstalled"
    git_commit, git_dirty = _git_source_state(package_root)
    return {
        "package": "vlm-creativity-eval",
        "version": package_version,
        "source_sha256": digest.hexdigest(),
        "source_file_count": len(source_files),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def _git_source_state(package_root: Path) -> tuple[str | None, bool | None]:
    try:
        repository = subprocess.check_output(
            ["git", "-C", str(package_root), "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        commit = subprocess.check_output(
            ["git", "-C", repository, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            [
                "git",
                "-C",
                repository,
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                str(package_root),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return commit, bool(status.strip())
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None, None
