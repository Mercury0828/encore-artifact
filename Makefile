# ENCORE reproducibility targets (guide Section 11, Phase 6).
# Windows: run via git-bash/WSL, or call the python entry points directly.
PY ?= python

.PHONY: reported figures figures-fast test

reported:           ## regenerate every number the manuscript reports (hours)
	bash experiments/run_reported.sh

figures:            ## Phase-6 figures/tables only, under the CURRENT environment
	$(PY) experiments/make_figures.py

figures-fast:       ## same, skipping the ~35-min 20-seed main-table run
	$(PY) experiments/make_figures.py --skip-table

test:
	$(PY) -m pytest tests -q
