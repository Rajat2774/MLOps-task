"""
MLOps Batch Job: Rolling Mean Signal Pipeline
Computes a binary trading signal from OHLCV data using a configurable rolling mean.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLOps signal pipeline")
    parser.add_argument("--input",   required=True, help="Path to input CSV file")
    parser.add_argument("--config",  required=True, help="Path to YAML config file")
    parser.add_argument("--output",  required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path for log file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler — DEBUG and above
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler — INFO and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file is not a valid YAML mapping.")

    missing = REQUIRED_CONFIG_KEYS - set(cfg.keys())
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    # Type checks
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be an integer, got: {type(cfg['seed'])}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str):
        raise ValueError(f"'version' must be a string, got: {type(cfg['version'])}")

    return cfg


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV: {e}")

    if df.empty:
        raise ValueError("Input CSV is empty.")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )

    # Ensure 'close' is numeric
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    nan_count = df["close"].isna().sum()
    if nan_count == len(df):
        raise ValueError("Column 'close' contains no valid numeric values.")
    if nan_count > 0:
        # Drop NaN rows and warn; pipeline continues on valid rows
        df = df.dropna(subset=["close"]).reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Signal computation
# ---------------------------------------------------------------------------

def compute_signals(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    Computes rolling mean on 'close' and a binary signal.

    NaN handling strategy:
        The first (window - 1) rows will have NaN rolling_mean because
        there are not yet enough data points to fill the window.
        These rows are EXCLUDED from signal computation (signal = NaN)
        and from metrics calculations, ensuring correctness and consistency.
    """
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()

    # signal is defined only where rolling_mean is available
    df["signal"] = np.where(
        df["rolling_mean"].notna(),
        (df["close"] > df["rolling_mean"]).astype(int),
        np.nan
    )
    return df


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(df: pd.DataFrame, version: str, seed: int,
                    latency_ms: float) -> dict:
    valid = df.dropna(subset=["signal"])
    rows_processed = len(valid)
    signal_rate = round(float(valid["signal"].mean()), 4)

    return {
        "version": version,
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": signal_rate,
        "latency_ms": round(latency_ms, 2),
        "seed": seed,
        "status": "success"
    }


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, payload: dict) -> None:
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def error_payload(version: str, message: str) -> dict:
    return {
        "version": version,
        "status": "error",
        "error_message": message
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    logger = setup_logging(args.log_file)

    start_time = time.time()
    version = "v1"  # fallback before config is loaded

    logger.info("=" * 60)
    logger.info("MLOps Pipeline — Job Start")
    logger.info(f"  input   : {args.input}")
    logger.info(f"  config  : {args.config}")
    logger.info(f"  output  : {args.output}")
    logger.info(f"  log-file: {args.log_file}")
    logger.info("=" * 60)

    # ── Step 1: Load & validate config ──────────────────────────────────────
    try:
        cfg = load_config(args.config)
        version = cfg["version"]
        seed    = cfg["seed"]
        window  = cfg["window"]
    except Exception as exc:
        logger.error(f"Config error: {exc}")
        write_metrics(args.output, error_payload(version, str(exc)))
        return 1

    logger.info(f"Config loaded — version={version}, seed={seed}, window={window}")

    # ── Step 2: Set random seed ──────────────────────────────────────────────
    np.random.seed(seed)
    logger.debug(f"NumPy random seed set to {seed}")

    # ── Step 3: Load & validate dataset ─────────────────────────────────────
    try:
        df = load_dataset(args.input)
    except Exception as exc:
        logger.error(f"Dataset error: {exc}")
        write_metrics(args.output, error_payload(version, str(exc)))
        return 1

    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    logger.debug(f"close stats — min={df['close'].min():.4f}, "
                 f"max={df['close'].max():.4f}, mean={df['close'].mean():.4f}")

    # ── Step 4: Rolling mean ─────────────────────────────────────────────────
    logger.info(f"Computing rolling mean (window={window}) on 'close' ...")
    try:
        df = compute_signals(df, window)
    except Exception as exc:
        logger.error(f"Signal computation error: {exc}")
        write_metrics(args.output, error_payload(version, str(exc)))
        return 1

    nan_rows = df["rolling_mean"].isna().sum()
    logger.info(f"Rolling mean computed — first {nan_rows} rows excluded (warm-up)")

    # ── Step 5: Signal generation ────────────────────────────────────────────
    valid_signals = df["signal"].dropna()
    signal_count  = int(valid_signals.sum())
    logger.info(
        f"Signal generated — rows with signal: {len(valid_signals)}, "
        f"signal=1: {signal_count}, signal=0: {len(valid_signals) - signal_count}"
    )

    # ── Step 6: Metrics & timing ─────────────────────────────────────────────
    latency_ms = (time.time() - start_time) * 1000
    metrics    = compute_metrics(df, version, seed, latency_ms)

    logger.info("─" * 40)
    logger.info("Metrics summary:")
    logger.info(f"  rows_processed : {metrics['rows_processed']}")
    logger.info(f"  signal_rate    : {metrics['value']}")
    logger.info(f"  latency_ms     : {metrics['latency_ms']}")
    logger.info(f"  status         : {metrics['status']}")
    logger.info("─" * 40)

    # ── Step 7: Write output ─────────────────────────────────────────────────
    try:
        write_metrics(args.output, metrics)
    except Exception as exc:
        logger.error(f"Failed to write metrics: {exc}")
        return 1

    logger.info(f"Metrics written to: {args.output}")
    logger.info("Job complete — status: SUCCESS")
    logger.info("=" * 60)

    # Print final metrics JSON to stdout (required by Docker spec)
    print(json.dumps(metrics, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
