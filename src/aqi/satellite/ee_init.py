"""Earth Engine initialization."""

from __future__ import annotations

import os
from typing import Any

import ee


def init_earth_engine(cfg: dict[str, Any]) -> None:
    env_name = cfg.get("earth_engine", {}).get("project_env_var", "GEE_PROJECT")
    project = os.environ.get(env_name)
    if not project:
        raise RuntimeError(
            f"Earth Engine project not set. Export {env_name}=<your-gcp-project> "
            "(Colab: Secrets) and run ee.Authenticate() once per runtime."
        )
    try:
        ee.Initialize(project=project)
    except ee.EEException as exc:
        raise RuntimeError(
            "Earth Engine failed to initialize. In Colab run:\n"
            "  import ee\n"
            "  ee.Authenticate()\n"
            f"  ee.Initialize(project=os.environ['{env_name}'])"
        ) from exc