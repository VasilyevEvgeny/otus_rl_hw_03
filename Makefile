.PHONY: build up down attach shell

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down

attach:
	docker compose exec rl /bin/bash

shell: build up attach
