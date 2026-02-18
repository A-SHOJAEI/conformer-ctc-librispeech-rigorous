PIP ?= .venv/bin/pip
SHELL := /bin/bash
.ONESHELL:

PYTHON ?= .venv/bin/python
CONFIG ?= configs/full.yaml
VENV := .venv
VENV_PY := $(VENV)/bin/python
VENV_PIP := $(VENV)/bin/pip
GET_PIP := .cache/get-pip.py

export PYTHONPATH := src

.PHONY: setup data train eval report all clean

setup: $(VENV_PIP)
	set -euo pipefail
	$(VENV_PIP) install --upgrade pip==24.3.1 setuptools==75.8.0 wheel==0.45.1
	$(VENV_PIP) install -r requirements.txt

$(VENV)/bin/python:
	set -euo pipefail
	$(PYTHON) -m venv --without-pip $(VENV)

$(GET_PIP):
	set -euo pipefail
	mkdir -p .cache
	if command -v curl >/dev/null 2>&1; then
		curl -fsSL https://bootstrap.pypa.io/get-pip.py -o $(GET_PIP)
	elif command -v wget >/dev/null 2>&1; then
		wget -qO $(GET_PIP) https://bootstrap.pypa.io/get-pip.py
	else
		echo "Neither curl nor wget is available; cannot fetch get-pip.py" >&2
		exit 1
	fi

$(VENV_PIP): $(VENV)/bin/python $(GET_PIP)
	set -euo pipefail
	$(VENV_PY) $(GET_PIP)
	$(VENV_PIP) --version

data: setup
	set -euo pipefail
	$(VENV_PY) scripts/prepare_data.py --config $(CONFIG)

train: setup
	set -euo pipefail
	$(VENV_PY) scripts/train.py --config $(CONFIG)

eval: setup
	set -euo pipefail
	$(VENV_PY) scripts/evaluate.py --config $(CONFIG)

report: setup
	set -euo pipefail
	$(VENV_PY) scripts/report.py --config $(CONFIG)

all: setup data train eval report

clean:
	rm -rf .venv .cache __pycache__ .pytest_cache
