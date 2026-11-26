"""Configuration loading.

The YAML files stay the single source of truth; this module only loads them,
resolves relative paths against the project root, and offers dotted access.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass
class AppConfig:
    """Loaded configuration: the main YAML plus the rules YAML."""

    raw: dict[str, Any]
    rules: dict[str, dict[str, Any]]
    root: Path = field(default=PROJECT_ROOT)

    def get(self, dotted: str, default: Any = None) -> Any:
        """Read a nested value, e.g. ``cfg.get("models.pose.imgsz")``."""
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str) -> Path | None:
        """Read a path value and resolve it relative to the project root."""
        value = self.get(dotted)
        if value in (None, ""):
            return None
        p = Path(str(value))
        return p if p.is_absolute() else self.root / p

    def class_map(self, name: str) -> dict[str, str]:
        """Return a class map with normalized keys (see :func:`normalize_class_name`)."""
        raw_map = self.get(f"class_maps.{name}", {}) or {}
        return {normalize_class_name(k): v for k, v in raw_map.items()}


def normalize_class_name(name: str) -> str:
    """Make class names comparable: 'NO-Goggles' == 'no_goggles' == 'no goggles'."""
    cleaned = str(name).lower().replace("_", " ").replace("-", " ")
    return " ".join(cleaned.split())


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load the main config and the rules file it points to."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = AppConfig(raw=raw, rules={})
    rules_path = cfg.path("rules_file")
    if rules_path and rules_path.exists():
        with open(rules_path, encoding="utf-8") as f:
            cfg.rules = yaml.safe_load(f) or {}
    return cfg
