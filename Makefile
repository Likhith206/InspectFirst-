.PHONY: setup lint format test mlflow ingest-full ingest validate eda features train evaluate promote export pipeline score monitor replay serve docker-build up down clean

UV ?= uv
DATE ?= $(shell date +%Y-%m-%d)
K ?= 100
EXPLORE ?= 0.1

setup:
	$(UV) sync --all-groups

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

test:
	$(UV) run pytest --cov=inspectfirst --cov-report=term-missing

mlflow:
	docker compose up -d mlflow

ingest-full:
	$(UV) run inspectfirst ingest --full

ingest:
	$(UV) run inspectfirst ingest

validate:
	$(UV) run inspectfirst validate

eda:
	$(UV) run inspectfirst eda

features:
	$(UV) run inspectfirst features

train:
	$(UV) run inspectfirst train

evaluate:
	$(UV) run inspectfirst evaluate

promote:
	$(UV) run inspectfirst promote

export:
	$(UV) run inspectfirst export

pipeline: ingest validate features train evaluate promote export

score:
	$(UV) run inspectfirst score --date $(DATE) --k $(K) --explore $(EXPLORE)

monitor:
	$(UV) run inspectfirst monitor --date $(DATE)

replay:
	$(UV) run inspectfirst replay

serve:
	$(UV) run uvicorn inspectfirst.serve.app:app --reload --host 0.0.0.0 --port 8000

docker-build:
	docker build -f docker/Dockerfile -t inspectfirst:local .

up:
	docker compose up -d

down:
	docker compose down

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov dist build
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
