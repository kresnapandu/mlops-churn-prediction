.PHONY: train test serve lint docker-build

train:
	dvc repro

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

serve:
	uvicorn src.serve.api:app --reload --port 8000

lint:
	black src/ tests/ && flake8 src/ tests/

docker-build:
	docker build -t mlops-api:latest .
