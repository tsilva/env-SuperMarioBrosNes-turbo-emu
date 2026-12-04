.PHONY: develop develop-release parity parity-release parity-replay play release test test-python test-rust verify-parity

PYTHON ?= .venv/bin/python
UV_CACHE_DIR ?= .uv-cache
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
RUSTFLAGS_EXT ?= -C link-arg=-undefined -C link-arg=dynamic_lookup
else
RUSTFLAGS_EXT ?=
endif
PLAY_ARGS ?= Level1-1
PYTEST_ARGS ?=
TURBOBENCH_VERSION := 2.0.12
# Allow this exact TurboBench release while keeping the dependency cooldown.
TURBOBENCH_RELEASE_CUTOFF := 2026-12-04T11:37:05Z
TURBOBENCH ?= uvx --config-file "$(CURDIR)/uv-tool.toml" --python 3.11 \
	--from "turbobench-cli==$(TURBOBENCH_VERSION)" \
	--exclude-newer-package "turbobench-cli=$(TURBOBENCH_RELEASE_CUTOFF)" turbobench
TURBOBENCH_ASSET_ROOT ?= $(CURDIR)/python/env_supermariobrosnes_turbo_emu/data
export TURBOBENCH_ASSET_ROOT

PARITY_PYTHON ?= 3.14
PARITY_PROFILE ?= minimal
PARITY_VERSION ?=
PARITY_PROVIDER := env-supermariobrosnes-turbo-emu
PARITY_SOURCE = $(if $(PARITY_VERSION),$(PARITY_VERSION),checkout:$(CURDIR))
PARITY_DIRTY_FLAG = $(if $(PARITY_VERSION),,--allow-dirty)
PARITY_OUTPUT ?=
PARITY_RECEIPT ?=
PARITY_WHEEL ?=

develop:
	UV_CACHE_DIR=$(UV_CACHE_DIR) $(PYTHON) -m maturin develop

develop-release:
	UV_CACHE_DIR=$(UV_CACHE_DIR) $(PYTHON) -m maturin develop --release

play: develop-release
	$(PYTHON) play.py $(PLAY_ARGS)

release:
	python3 scripts/release.py

test-rust:
	RUSTFLAGS="$(RUSTFLAGS_EXT)" cargo test --workspace

test-python:
	$(PYTHON) -m pytest $(PYTEST_ARGS)

parity: PARITY_WORKLOAD = supermario/world1-v1 --quick
parity-replay: PARITY_WORKLOAD = "$(PARITY_PROFILE)" --profiles "$(CURDIR)/tests/fixtures/level-clear-replays/parity-profiles.json"
parity parity-replay:
	@set -e; \
	output="$(PARITY_OUTPUT)"; \
	if [ -z "$$output" ]; then output="$$(mktemp -d)/supermario-parity"; fi; \
	$(TURBOBENCH) parity $(PARITY_WORKLOAD) \
		--candidate "$(PARITY_PROVIDER)@$(PARITY_SOURCE)" \
		--python "$(PARITY_PYTHON)" --output "$$output" $(PARITY_DIRTY_FLAG); \
	echo "Diagnostic parity receipt: $$output"

parity-release:
	@test -f "$(PARITY_WHEEL)" || (echo "Set PARITY_WHEEL to the exact final wheel" >&2; exit 2)
	@test -n "$(PARITY_OUTPUT)" || (echo "Set PARITY_OUTPUT to an external receipt path" >&2; exit 2)
	@set -e; \
	wheel="$$(cd "$$(dirname "$(PARITY_WHEEL)")" && pwd)/$$(basename "$(PARITY_WHEEL)")"; \
	$(TURBOBENCH) parity supermario/world1-v1 \
		--candidate "$(PARITY_PROVIDER)@artifact:$$wheel" \
		--python "$(PARITY_PYTHON)" --output "$(PARITY_OUTPUT)"
	$(TURBOBENCH) verify-parity "$(PARITY_OUTPUT)" --require-canonical \
		--require-provider "$(PARITY_PROVIDER)"

verify-parity:
	@test -n "$(PARITY_RECEIPT)" || \
		(echo "Set PARITY_RECEIPT to an external TurboBench receipt" >&2; exit 2)
	$(TURBOBENCH) verify-parity "$(PARITY_RECEIPT)" \
		--require-canonical \
		--require-provider "$(PARITY_PROVIDER)"

test: test-rust test-python
