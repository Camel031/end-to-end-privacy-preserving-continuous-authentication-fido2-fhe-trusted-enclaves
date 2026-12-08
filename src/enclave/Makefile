# Gramine SGX build for FHE-FIDO-Bio enclave worker.
#
# Usage:
#   make SGX=1                    # build SGX-signed manifest (worker entrypoint)
#   make SGX=1 worker             # run worker inside SGX enclave (real hardware)
#   make SGX=1 worker-direct      # run worker via gramine-direct (LibOS only)
#   make SGX=1 smoke              # run sgx_smoke one-shot QA in enclave
#   make SGX=1 smoke-direct       # run sgx_smoke via gramine-direct
#   make clean
#
# Required environment / defaults:
#   VENV_DIR    -> absolute path to the project venv (must contain
#                  bin/python and lib/python3.X/site-packages)
#   REPO_DIR    -> absolute path to the repo checkout root
#   ENTRYPOINT  -> absolute path to the venv python interpreter
#   WORKER_SCRIPT -> absolute path inside the enclave to the Python
#                  script Gramine should exec. Default
#                  /app/src/enclave/worker.py; the smoke target
#                  overrides to /app/src/enclave/sgx_smoke.py.

REPO_DIR    ?= $(realpath $(CURDIR)/../..)
VENV_DIR    ?= $(REPO_DIR)/.venv
ENTRYPOINT  ?= $(VENV_DIR)/bin/python3
LOG_LEVEL   ?= error
WORKER_SCRIPT ?= /app/src/enclave/worker.py

GRAMINE_TEMPLATE := gramine.manifest.template
MANIFEST         := gramine.manifest
MANIFEST_SGX     := gramine.manifest.sgx
SIG              := gramine.sig

.PHONY: all clean worker worker-direct smoke smoke-direct print-vars

all: $(MANIFEST_SGX) $(SIG)

print-vars:
	@echo "REPO_DIR    = $(REPO_DIR)"
	@echo "VENV_DIR    = $(VENV_DIR)"
	@echo "ENTRYPOINT  = $(ENTRYPOINT)"
	@echo "WORKER_SCRIPT = $(WORKER_SCRIPT)"
	@test -x "$(ENTRYPOINT)" || (echo "FATAL: ENTRYPOINT not executable: $(ENTRYPOINT)"; exit 1)
	@test -d "$(VENV_DIR)/lib"  || (echo "FATAL: VENV_DIR missing lib/: $(VENV_DIR)"; exit 1)
	@test -d "$(REPO_DIR)/src"  || (echo "FATAL: REPO_DIR missing src/: $(REPO_DIR)"; exit 1)

$(MANIFEST): $(GRAMINE_TEMPLATE) print-vars
	gramine-manifest \
		-Dentrypoint=$(ENTRYPOINT) \
		-Dvenv_dir=$(VENV_DIR) \
		-Drepo_dir=$(REPO_DIR) \
		-Dlog_level=$(LOG_LEVEL) \
		-Dworker_script=$(WORKER_SCRIPT) \
		$(GRAMINE_TEMPLATE) $@

$(MANIFEST_SGX) $(SIG): $(MANIFEST)
	gramine-sgx-sign \
		--manifest $< \
		--output $(MANIFEST_SGX)

# Long-running worker entrypoint. The worker binds a Unix-domain
# socket and answers RPC from the host-OS uvicorn server.
worker: $(MANIFEST_SGX) $(SIG)
	@mkdir -p /run/fhe-fido-bio 2>/dev/null || sudo mkdir -p /run/fhe-fido-bio
	@sudo chown $$USER /run/fhe-fido-bio 2>/dev/null || true
	cd $(REPO_DIR) && gramine-sgx $(CURDIR)/gramine

worker-direct: $(MANIFEST)
	@mkdir -p /run/fhe-fido-bio 2>/dev/null || sudo mkdir -p /run/fhe-fido-bio
	@sudo chown $$USER /run/fhe-fido-bio 2>/dev/null || true
	cd $(REPO_DIR) && gramine-direct $(CURDIR)/gramine

# One-shot smoke target. Rebuilds the manifest with a different argv
# so MRENCLAVE differs from the worker; this is intentional -- smoke
# is for QA, not for production.
smoke:
	$(MAKE) WORKER_SCRIPT=/app/src/enclave/sgx_smoke.py SGX=1 all
	cd $(REPO_DIR) && gramine-sgx $(CURDIR)/gramine

smoke-direct:
	$(MAKE) WORKER_SCRIPT=/app/src/enclave/sgx_smoke.py all
	cd $(REPO_DIR) && gramine-direct $(CURDIR)/gramine

clean:
	rm -f $(MANIFEST) $(MANIFEST_SGX) $(SIG) gramine.token
