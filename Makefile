# Makefile for wsp-spacy-extra project

UV=uv
FIND=find
SRC=spacyExtra

help:    ## Show this help
	@grep -h "##" $(MAKEFILE_LIST) | grep -v grep | sed -e "s/\$$//" -e "s/##//"

install: ## Install dependencies and set up environment
	@echo "Installing dependencies"
	@$(UV) sync

	@echo "Upgrading pip"
	@$(UV) run python -m ensurepip --upgrade

	@echo "Downloading spaCy language model"
	@$(UV) run python -m spacy download en_core_web_lg

show:   ## Show installed packages
	$(UV) pip list

clean:  ## Clean temporary and cache files
	rm -rf .pytest_cache
	rm -rf .coverage
	rm -rf htmlcov
	$(FIND) . -type f -name '*~' -delete
	$(FIND) . -type f -name '*.pyc' -delete
	$(FIND) . -type d -name '__pycache__' -delete

wipe:   ## Delete all uv-related files for a fresh start
wipe: clean
	@echo "Removing uv.lock"
	rm -f uv.lock

run:    ## Run the analysis application (default)
	$(UV) run echo "tbd: is not yet implemented"

smoke:  ## Run a quick smoke on each src file
	$(UV) run python -m $(SRC).frame

test:   ## Run all tests
	@echo "tbd: is not yet implemented"

