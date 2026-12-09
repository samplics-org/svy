# ====== config ======
DIST_DIR := dist
PYTHON   := uv run python

# ====== helpers ======
.PHONY: help
help:
	@echo "svy-sae Management Targets:"
	@echo "  clean             - remove build artifacts"
	@echo "  deps              - install build/upload tools via uv"
	@echo "  examples          - run all example scripts in /examples"
	@echo "  test              - run pytest suite"
	@echo "  test-slow         - run the slow reference tests"
	@echo "  bench             - run the timing benchmarks (prints BENCH lines)"
	@echo "  bench-check       - check cold-start/run times against the baseline"
	@echo "  bench-record      - re-record the timing baseline (commit the result)"
	@echo "  wheel             - build the wheel and sdist"
	@echo "  release           - wheel + twine check"

.PHONY: clean
clean:
	rm -rf "$(DIST_DIR)" build *.egg-info src/*.egg-info
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +

.PHONY: deps
deps:
	uv add --dev mypy pytest
	uv tool install twine
	@echo "Dependencies installed."

# ====== validation ======
.PHONY: test
test:
	uv run pytest tests/

.PHONY: test-slow
test-slow:
	uv run pytest tests/ -m slow

.PHONY: examples
examples:
	@echo "▶ Running EBP Poverty Example..."
	uv run examples/unit/ebp_poverty.py
	@echo "▶ Running FH Milk Example..."
	uv run examples/area/fh_milk.py

# ====== benchmarks ======
# Local only, never CI. The baseline stores absolute milliseconds, which mean
# something only on the machine that recorded them; a hosted runner's spread would
# swamp any regression worth catching. Run before a release, or after touching the
# import path, the kernels, or anything that changes what gets compiled.
#
# Needs the synthetic census under data/WB. Without it the fit cases
# skip and only the import timings run.
.PHONY: bench bench-check bench-record
bench:
	@echo "▶ Timing benchmarks..."
	$(PYTHON) benchmarks/bench_timing.py

bench-check:
	@echo "▶ Checking cold-start and run times against the recorded baseline..."
	$(PYTHON) benchmarks/check_regression.py

bench-record:
	@echo "▶ Recording a new timing baseline (deliberate: commit the result)..."
	$(PYTHON) benchmarks/check_regression.py --record

# ====== wheels/sdist ======
.PHONY: wheel
wheel: clean
	uv build
	@ls -lh "$(DIST_DIR)" || true

# ====== publish ======
.PHONY: check
check:
	@files=$$(ls "$(DIST_DIR)"/*.whl "$(DIST_DIR)"/*.tar.gz 2>/dev/null); \
	if [ -z "$$files" ]; then echo "No wheels or sdists in $(DIST_DIR) to check"; exit 1; fi; \
	uv run twine check $$files

.PHONY: release
release: wheel check
	@echo "Release artifacts ready in $(DIST_DIR)"
