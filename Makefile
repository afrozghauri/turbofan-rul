DATASET ?= FD001

.PHONY: install data train explain app test all

install:
	pip install -e ".[dev]"

data:
	python scripts/download_data.py

train:
	python -m rul.train --dataset $(DATASET) --tune

explain:
	python -m rul.explain --dataset $(DATASET)

app:
	streamlit run app/streamlit_app.py

test:
	pytest

all: data train explain
