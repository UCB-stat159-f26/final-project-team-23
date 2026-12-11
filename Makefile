ENV_NAME = bpd-final
NOTEBOOKS = $(sort $(wildcard notebooks/*.ipynb)) main.ipynb contributions.ipynb

.PHONY: env data test all clean

## env : create the conda environment, or update it if it already exists
env:
	@if conda env list | grep -q "^$(ENV_NAME) "; then \
		conda env update -n $(ENV_NAME) -f environment.yml --prune; \
	else \
		conda env create -f environment.yml; \
	fi
	conda run -n $(ENV_NAME) python -m ipykernel install --user --name $(ENV_NAME)

## data : download raw datasets into data/raw (skips files already present)
data:
	python src/download_data.py

## test : run the unit tests
test:
	pytest tests

## all : execute every notebook in place
all: data
	jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 $(NOTEBOOKS)

## clean : remove executed-notebook side effects and caches
clean:
	rm -rf .pytest_cache src/__pycache__ tests/__pycache__ _build
