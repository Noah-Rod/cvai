.PHONY: help start stop restart status logs open-frontend train train-scenes

COMPOSE ?= docker compose
FRONTEND_URL ?= http://localhost:8501

ifeq ($(OS),Windows_NT)
BROWSER_OPEN = powershell -NoProfile -Command "Start-Process '$(FRONTEND_URL)'"
else
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
BROWSER_OPEN = open "$(FRONTEND_URL)"
else
BROWSER_OPEN = xdg-open "$(FRONTEND_URL)"
endif
endif

help:
	@echo "Available commands:"
	@echo "  make start    Build and start the app in the background"
	@echo "  make stop     Stop and remove the app containers"
	@echo "  make restart  Restart the app containers"
	@echo "  make status   Show container status"
	@echo "  make logs     Follow app logs"
	@echo "  make train    Train up to X rounds (default X=1), then stop"
	@echo "  make train-scenes  Train the scene detector on mixed synthetic scenes"

start:
	$(COMPOSE) up -d --build
	$(MAKE) open-frontend

stop:
	$(COMPOSE) down

restart:
	$(COMPOSE) restart
	$(MAKE) open-frontend

open-frontend:
	$(BROWSER_OPEN)

status:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs -f

train:
	$(COMPOSE) --profile train run --rm trainer python tools/iterative_train.py \
		--rounds $(if $(X),$(X),1) \
		--batch $(if $(BATCH),$(BATCH),-1) \
		--workers $(if $(WORKERS),$(WORKERS),auto)

train-scenes:
	$(COMPOSE) --profile train run --rm trainer python tools/run_experiments.py mixed-scenes-full_obb \
		--epochs $(if $(EPOCHS),$(EPOCHS),50) \
		--batch $(if $(BATCH),$(BATCH),16) \
		--workers $(if $(WORKERS),$(WORKERS),4)
