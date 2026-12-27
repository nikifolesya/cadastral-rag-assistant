PYTHON ?= python3
API_HOST ?= 127.0.0.1
API_PORT ?= 8000
UI_PORT ?= 8501

.PHONY: install index api ui run test eval docker-up clean

install:
	$(PYTHON) -m pip install -r requirements.txt

index:
	$(PYTHON) scripts/build_index.py --force

api:
	$(PYTHON) -m uvicorn app.api:app --host $(API_HOST) --port $(API_PORT)

ui:
	API_URL=http://localhost:$(API_PORT) $(PYTHON) -m streamlit run app/ui.py --server.port $(UI_PORT)

run:
	API_PORT=$(API_PORT) UI_PORT=$(UI_PORT) ./scripts/run_local.sh

test:
	$(PYTHON) -m pytest -q

eval:
	$(PYTHON) scripts/run_eval.py --api-url http://localhost:$(API_PORT)

docker-up:
	docker compose up --build

clean:
	rm -rf data mlruns .pytest_cache
