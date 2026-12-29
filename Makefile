.PHONY: install format lint check-lock test test-all test-sentinel clean redis-start redis-stop check-types check docs docs-clean docs-serve

# Every target below runs with `uv run --no-sync`, so none of them installs
# anything. Run `make install` first, and again after any narrower `uv sync`:
# `uv sync` uninstalls every dependency group it was not asked for.
install:
	uv sync --locked --all-groups

redis-start:
	docker run -d --name langgraph-redis -p 6379:6379 redis:8

redis-stop:
	docker stop langgraph-redis

format:
	uv run --no-sync isort ./langgraph ./tests/ --profile black
	uv run --no-sync black ./langgraph ./tests/

check-types:
	uv run --no-sync mypy ./langgraph tests/test_subclass_types.py

check-lock:
	uv lock --check

lint: format check-types check-lock

test:
	uv run --no-sync pytest -vv -s --log-level=CRITICAL

test-all:
	uv run --no-sync pytest -vv -s --log-level=CRITICAL --run-api-tests

test-sentinel:
	uv run --no-sync pytest tests/test_sentinel_integration.py -vv -s --run-sentinel-tests

test-coverage:
	uv run --no-sync pytest --cov=langgraph --cov-report=html --cov-report=term-missing --cov-report=xml --log-level=CRITICAL

coverage-report:
	uv run --no-sync coverage report

coverage-html:
	uv run --no-sync coverage html

find-dead-code:
	uv run --no-sync vulture langgraph --sort-by-size

check: lint test

docs:
	uv run --no-sync python docs/copy_notebooks.py
	uv run --no-sync sphinx-build -b html docs docs/_build/html

docs-clean:
	rm -rf docs/_build
	rm -rf docs/examples/checkpoints docs/examples/human_in_the_loop docs/examples/memory docs/examples/middleware docs/examples/react_agent

docs-serve: docs
	uv run --no-sync python -m http.server 8085 --directory docs/_build/html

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
