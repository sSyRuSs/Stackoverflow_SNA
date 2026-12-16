#!/bin/sh
set -eu

if [ ! -f data/github.db ] || [ ! -r data/github.db ]; then
    echo "Missing GitHub snapshot. Run scripts/docker_snapshot.py on the host and mount data/docker-input at /input." >&2
    exit 1
fi

python -m src.prepare --db data/github.db --out data/processed
python -m src.analyze --processed data/processed --out data/analysis
exec streamlit run app.py
