"""
tardis/registry.py — StrategyRegistry: load and access all strategies.

Reads signals/registry.json and each signal's config.json to instantiate
Python strategy classes. Strategies without a Python implementation are
silently skipped (they remain in the JSON registry for documentation).

Usage
-----
from tardis.registry import StrategyRegistry
from config import SIGNALS_DIR

registry = StrategyRegistry(SIGNALS_DIR / "registry.json")
strategy = registry.get("div_cascade")
all_prod  = registry.all_production()
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .strategy import OscillatorStrategy, CascadeSubStrategy


# ── Strategy class map ─────────────────────────────────────────────────────────
# Maps signal_id → concrete strategy class.
# Add new strategies here when they are implemented.

def _build_class_map() -> dict:
    """Lazily import to avoid circular dependencies."""
    from .strategies.div_cascade   import DivCascadeStrategy
    from .strategies.os_cross_120m import OsCross120mStrategy
    from .strategies.sxh_360m      import SxH360mStrategy
    from .strategies.cascade_sub   import (
        BullF15Strategy, BullF30Strategy,
        FlatF15Strategy, FlatF30Strategy,
        BearF15Strategy,
    )
    return {
        "div_cascade":       DivCascadeStrategy,
        "os_cross_120m":     OsCross120mStrategy,
        "sxh_360m":          SxH360mStrategy,
        "cascade_bull_f15":  BullF15Strategy,
        "cascade_bull_f30":  BullF30Strategy,
        "cascade_flat_f15":  FlatF15Strategy,
        "cascade_flat_f30":  FlatF30Strategy,
        "cascade_bear_f15":  BearF15Strategy,
    }


# ── Registry ───────────────────────────────────────────────────────────────────

class StrategyRegistry:
    """
    Load all strategies declared in signals/registry.json.

    For each signal_id that has a Python implementation in _build_class_map(),
    the corresponding config.json is read and the strategy is instantiated
    via cls.from_config(cfg).

    Signals without an implementation are tracked in _unimplemented for
    diagnostic purposes but do not raise errors.
    """

    def __init__(self, registry_path: Path):
        self._registry_path = Path(registry_path)
        self._root = self._registry_path.parent.parent   # TardisData/
        self._strategies: dict[str, object] = {}
        self._unimplemented: list[str] = []
        self._load_all()

    def _load_all(self) -> None:
        if not self._registry_path.exists():
            raise FileNotFoundError(f"Registry not found: {self._registry_path}")

        with open(self._registry_path) as f:
            reg = json.load(f)

        class_map = _build_class_map()

        # Flatten all signal lists from the registry
        all_entries: list[dict] = (
            reg.get("production_signals", []) +
            reg.get("cascade_sub_signals", []) +
            reg.get("research_signals", [])
        )

        for entry in all_entries:
            sid = entry.get("signal_id", "")
            if not sid:
                continue

            if sid not in class_map:
                self._unimplemented.append(sid)
                continue

            # Resolve config.json path (relative to registry, or absolute)
            cfg_rel = entry.get("config_path", f"signals/{sid}/config.json")
            cfg_path = self._root / cfg_rel

            cfg: dict = {}
            if cfg_path.exists():
                try:
                    with open(cfg_path) as f:
                        cfg = json.load(f)
                except Exception as e:
                    # Malformed config: use defaults from class
                    print(f"[registry] Warning: could not load {cfg_path}: {e}")

            try:
                strategy = class_map[sid].from_config(cfg)
                self._strategies[sid] = strategy
            except Exception as e:
                print(f"[registry] Warning: failed to instantiate {sid}: {e}")

    # ── Accessors ──────────────────────────────────────────────────────────────

    def get(self, signal_id: str) -> object:
        if signal_id not in self._strategies:
            raise KeyError(
                f"No strategy registered for '{signal_id}'. "
                f"Available: {self.list_ids()}"
            )
        return self._strategies[signal_id]

    def all_production(self) -> list:
        return [
            s for s in self._strategies.values()
            if s.meta.status == "production"
        ]

    def all_oscillator(self) -> list:
        return [
            s for s in self._strategies.values()
            if isinstance(s, OscillatorStrategy)
        ]

    def all_cascade(self) -> list:
        return [
            s for s in self._strategies.values()
            if isinstance(s, CascadeSubStrategy)
        ]

    def list_ids(self) -> list[str]:
        return sorted(self._strategies.keys())

    def list_unimplemented(self) -> list[str]:
        """Signal IDs in the JSON registry without a Python implementation."""
        return list(self._unimplemented)

    def __len__(self) -> int:
        return len(self._strategies)

    def __repr__(self) -> str:
        return (
            f"StrategyRegistry("
            f"{len(self._strategies)} strategies, "
            f"{len(self._unimplemented)} unimplemented"
            f")"
        )
