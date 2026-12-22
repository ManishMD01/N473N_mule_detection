PYTHON ?= python3

.PHONY: install dev generate train demo run-api run-ui test lint format

install:
	$(PIP) install -e .

dev:
	$(PIP) install -e ".[dev]"

generate:
	$(PYTHON) scripts/generate_data.py --force

train:
	$(PYTHON) scripts/train_model.py --regenerate

demo:
	$(PYTHON) scripts/run_demo.py

run-api:
	uvicorn n473n.api.app:app --reload --port 8000

run-ui:
	streamlit run src/n473n/ui/app.py

test:
	pytest

lint:
	ruff check .

format:
	ruff format .
