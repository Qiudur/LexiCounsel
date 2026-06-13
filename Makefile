.PHONY: install test lint doctor demo es-up es-down

install:
	python -m pip install -e '.[dev]'

test:
	PYTHONPATH=src python -m unittest discover -s tests -v

lint:
	ruff check src/lexicounsel tests

doctor:
	python -m lexicounsel doctor

demo:
	python -m lexicounsel demo "公司拖欠工资怎么办？"

es-up:
	docker compose up -d

es-down:
	docker compose down
