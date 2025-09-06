.PHONY: help venv dev test lint fmt build clean install

help:  ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

venv:  ## Create virtual environment
	python -m venv venv
	@echo "Virtual environment created. Activate with:"
	@echo "  source venv/bin/activate  # Linux/Mac"
	@echo "  venv\\Scripts\\activate     # Windows"

dev:  ## Install development dependencies
	pip install -e ".[dev,ui,ml,watch]"

install:  ## Install package in development mode
	pip install -e .

test:  ## Run tests
	pytest

test-cov:  ## Run tests with coverage
	pytest --cov=tlpx --cov-report=html

lint:  ## Run linting checks
	ruff check .
	black --check .

fmt:  ## Format code
	ruff check --fix .
	black .

mypy:  ## Run type checking
	mypy tlpx/

build:  ## Build package
	python -m build

clean:  ## Clean build artifacts
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	find . -type d -name __pycache__ -delete
	find . -type f -name "*.pyc" -delete

distclean: clean  ## Deep clean including virtual environment
	rm -rf venv/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf htmlcov/

check: lint mypy test  ## Run all checks

pre-commit:  ## Install pre-commit hooks
	pre-commit install

pre-commit-run:  ## Run pre-commit on all files
	pre-commit run --all-files

docs:  ## Build documentation
	# Add documentation building commands here
	@echo "Documentation building not yet implemented"

release:  ## Create a release (requires bump2version)
	@echo "Creating release..."
	@echo "1. Update version in pyproject.toml"
	@echo "2. Commit changes"
	@echo "3. Create git tag"
	@echo "4. Push to remote"

install-dev: venv  ## Create venv and install dev dependencies
	@echo "Activating virtual environment..."
	@. venv/bin/activate && pip install -e ".[dev,ui,ml,watch]"
	@echo "Development environment ready!"
	@echo "Activate with: source venv/bin/activate"

quick-test:  ## Quick test run
	pytest tests/test_pipeline_smoke.py -v

demo:  ## Run demo processing
	@echo "Running demo processing..."
	@echo "This would process example frames with the smart preset"
	# Add demo commands here
