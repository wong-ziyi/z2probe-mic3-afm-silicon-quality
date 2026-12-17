# Offline WaveMode silicon AFM evaluation, statistical verification, and replay dashboard.
PYTHON ?= python
override export OPENBLAS_NUM_THREADS := 1
override export OMP_NUM_THREADS := 1
override export MKL_NUM_THREADS := 1

.PHONY: install test replay verify-stats dashboard fetch-ablation clean

install:
	$(PYTHON) -m pip install -e ".[test]"

test:
	$(PYTHON) -m pytest -q

replay:
	$(PYTHON) scripts/evaluate_afm_quality.py --mode replay --out runs/replay

verify-stats: results/benchmark_summary.json results/per_case_metrics.json results/development_metrics.json
	$(PYTHON) scripts/recompute_benchmark_stats_1_12.py

dashboard:
	mkdir -p runs/replay
	$(PYTHON) -c "import shutil; shutil.copyfile('docs/dashboard/index.html', 'runs/replay/dashboard.html')"

fetch-ablation:
	$(PYTHON) scripts/fetch_artifacts.py --tier train

clean:
	rm -rf build dist .pytest_cache src/*.egg-info
	find src scripts tests -type d -name __pycache__ -prune -exec rm -rf {} +
