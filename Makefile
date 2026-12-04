# Convenience targets (Linux/Mac). Windows users: run the commands in README.md.
.PHONY: setup data train evaluate test serve batch benchmark drift all
setup:      ; pip install -r requirements.txt
data:       ; python -m src.data_pipeline
train:      ; python -m src.train
evaluate:   ; python -m src.evaluate
test:       ; pytest -q
serve:      ; uvicorn serving.app:app --host 0.0.0.0 --port 8000
batch:      ; python -m serving.predict_batch --input data/unseen_transactions.csv --output outputs/scored_unseen.csv
benchmark:  ; python -m serving.benchmark --n 2000
drift:      ; python -m monitoring.drift
all: data train evaluate test batch benchmark drift
