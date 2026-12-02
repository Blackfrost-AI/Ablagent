"""Optional S1 stock-model capability baselines. Off by default, never a gate."""

from .run import resolve_baseline_config, run_stock_baselines, skipped_receipt

__all__ = ["resolve_baseline_config", "run_stock_baselines", "skipped_receipt"]
