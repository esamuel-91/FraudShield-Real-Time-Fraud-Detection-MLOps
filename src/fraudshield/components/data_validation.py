"""Stage 2: schema / quality validation with a status report."""

import pandas as pd

from fraudshield.entity.config_entity import DataValidationConfig
from fraudshield.logger import get_logger
from fraudshield.utils.common import save_json

logger = get_logger(__name__)


class DataValidation:
    """Validate splits against the declared schema."""

    def __init__(self, config: DataValidationConfig) -> None:
        self.config = config

    def validate(self, frames: dict[str, pd.DataFrame]) -> dict:
        checks: dict[str, dict] = {}
        all_ok = True
        for name, df in frames.items():
            missing_cols = [c for c in self.config.raw_columns if c not in df]
            null_rate = float(df.isna().mean().max()) if len(df) else 1.0
            target_values = sorted(df[self.config.target].unique().tolist())
            fraud_rate = float(df[self.config.target].mean()) if len(df) else 0.0
            ok = (not missing_cols and null_rate == 0.0
                  and set(target_values) <= {0, 1} and 0 < fraud_rate < 0.05)
            all_ok &= ok
            checks[name] = {
                "rows": int(len(df)),
                "missing_columns": missing_cols,
                "max_null_rate": null_rate,
                "target_values": target_values,
                "fraud_rate": fraud_rate,
                "passed": bool(ok),
            }
        report = {"passed": bool(all_ok), "splits": checks}
        self.config.root_dir.mkdir(parents=True, exist_ok=True)
        save_json(self.config.status_path, report)
        logger.info("validation passed=%s", all_ok)
        if not all_ok:
            raise ValueError(f"Data validation failed: {checks}")
        return report
