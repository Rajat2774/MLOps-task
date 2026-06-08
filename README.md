# MLOps Signal Pipeline

A minimal MLOps-style batch job that computes a rolling-mean binary trading signal from OHLCV data. Designed for reproducibility, observability, and Docker-first deployment.

---

## Project Structure

```
mlops-task/
├── run.py           # Main pipeline script
├── config.yaml      # Job configuration
├── data.csv         # OHLCV input data (10 000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful run
├── run.log          # Sample log from a successful run
└── README.md        # This file
```

---

## How It Works

1. **Load config** (`config.yaml`) — validates `seed`, `window`, `version`
2. **Set seed** — `numpy.random.seed(seed)` for reproducibility
3. **Load dataset** — validates CSV is readable, non-empty, and has a `close` column
4. **Rolling mean** — computed over `close` with the configured `window`
   - First `window - 1` rows are excluded from signal computation (NaN warm-up)
5. **Signal** — `1` if `close > rolling_mean`, else `0`
6. **Metrics** — `rows_processed`, `signal_rate`, `latency_ms` written to JSON
7. **Logs** — structured logs written to file and stdout

---

## Local Run

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

All four flags are required — no hardcoded paths.

---

## Docker Build & Run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container:
- Includes `data.csv` and `config.yaml` at build time
- Writes `metrics.json` and `run.log` inside the container
- Prints final metrics JSON to stdout
- Exits with code `0` on success, non-zero on failure

### Retrieve output files from container (optional)

```bash
# Run with a named container instead of --rm
docker run --name mlops_run mlops-task

# Copy outputs to host
docker cp mlops_run:/app/metrics.json .
docker cp mlops_run:/app/run.log .

# Clean up
docker rm mlops_run
```

---

## Config (`config.yaml`)

| Key       | Type    | Description                          |
|-----------|---------|--------------------------------------|
| `seed`    | int     | NumPy random seed for reproducibility |
| `window`  | int     | Rolling mean window size             |
| `version` | string  | Pipeline version tag in output JSON  |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 45.6,
  "seed": 42,
  "status": "success"
}
```

> Note: `rows_processed` is 9996 (not 10 000) because the first `window - 1 = 4` rows
> are excluded during rolling mean warm-up. This is intentional and documented.

### Error output shape

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

---

## Reproducibility

Given the same `data.csv` and `config.yaml`, every run produces identical output:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
cat metrics.json   # always the same values
```

---

## Error Handling

The pipeline handles and logs all failure cases, writing an error `metrics.json` in every case:

| Scenario                        | Behaviour                        |
|---------------------------------|----------------------------------|
| Config file missing             | Error JSON + exit 1              |
| Missing required config keys    | Error JSON + exit 1              |
| Input CSV missing               | Error JSON + exit 1              |
| Invalid / unreadable CSV        | Error JSON + exit 1              |
| Empty CSV                       | Error JSON + exit 1              |
| `close` column absent           | Error JSON + exit 1              |
| Partial NaN in `close`          | Drops bad rows, continues        |
