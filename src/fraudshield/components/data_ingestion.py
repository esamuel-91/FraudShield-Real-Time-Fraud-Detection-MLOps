"""Stage 1: generate synthetic data and split it.

Split is time-aware (train = earliest, test = latest) because fraud
models are deployed on future transactions; a random split would leak
future behaviour into training and flatter the metrics.
"""

from pathlib import Path

from fraudshield.data.generator import generate_transactions
from fraudshield.entity.config_entity import DataIngestionConfig
from fraudshield.logger import get_logger

logger = get_logger(__name__)


class DataIngestion:
    """Generate data and write raw/train/val/test CSVs."""

    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config

    def run(self) -> tuple[Path, Path, Path]:
        cfg = self.config
        cfg.root_dir.mkdir(parents=True, exist_ok=True)
        df = generate_transactions(cfg.n_transactions, cfg.fraud_rate, cfg.seed)
        df.to_csv(cfg.raw_path, index=False)

        n = len(df)
        n_test = int(n * cfg.test_size)
        n_val = int(n * cfg.val_size)
        train = df.iloc[: n - n_val - n_test]
        val = df.iloc[n - n_val - n_test : n - n_test]
        test = df.iloc[n - n_test :]
        for frame, path in ((train, cfg.train_path), (val, cfg.val_path),
                            (test, cfg.test_path)):
            frame.to_csv(path, index=False)
            logger.info("%s: %d rows, fraud rate %.4f",
                        path.name, len(frame), frame["is_fraud"].mean())
        return cfg.train_path, cfg.val_path, cfg.test_path
