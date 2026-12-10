.PHONY: install format lint test test-all test-sentinel clean redis-start redis-stop check-types check docs docs-clean docs-serve

install:
	poetry install --all-extras

redis-start:
	docker run -d --name langgraph-redis -p 6379:6379 redis:8

redis-stop:
	docker stop langgraph-redis

format:
	poetry run python scripts.py format
	poetry run python scripts.py sort-imports

check-types:
	poetry run python scripts.py check-mypy

lint: format check-types

test:
	poetry run python scripts.py test-verbose

test-all:
	poetry run python scripts.py test-verbose --run-api-tests

test-sentinel:
	poetry run python -m pytest tests/test_sentinel_integration.py -vv -s --run-sentinel-tests

test-coverage:
	poetry run python scripts.py test-coverage

coverage-report:
	poetry run python scripts.py coverage-report

coverage-html:
	poetry run python scripts.py coverage-html

find-dead-code:
	poetry run python scripts.py find-dead-code

check: lint test

docs:
	python docs/copy_notebooks.py
	sphinx-build -b html docs docs/_build/html

docs-clean:
	rm -rf docs/_build
	rm -rf docs/examples/checkpoints docs/examples/human_in_the_loop docs/examples/memory docs/examples/middleware docs/examples/react_agent

docs-serve: docs
	python -m http.server 8085 --directory docs/_build/html

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name ".coverage" -delete
	find . -type d -name "htmlcov" -exec rm -rf {} +
	find . -type d -name "dist" -exec rm -rf {} +
	find . -type d -name "build" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name "_build" -exec rm -rf {} +
