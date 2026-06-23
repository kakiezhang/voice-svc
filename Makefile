PYTHON ?= python3
VENV ?= .venv
PY := $(VENV)/bin/python
HF := $(VENV)/bin/hf

.PHONY: help venv install install-models check-installed check-model-deps check-hf test dev run ready models-check models-dry-run models-download

help:
	@printf "Targets:\n"
	@printf "  make install          Install API and test dependencies\n"
	@printf "  make install-models   Install API, test, and model dependencies\n"
	@printf "  make test             Run tests without downloading models\n"
	@printf "  make dev              Start with the fake analyzer\n"
	@printf "  make run              Start with local real models\n"
	@printf "  make ready            Check service readiness\n"
	@printf "  make models-check     Check required local model files\n"
	@printf "  make models-dry-run   Show model download sizes without downloading\n"
	@printf "  make models-download  Manually download both candidate models\n"

venv:
	@test -x $(PY) || $(PYTHON) -m venv $(VENV)

install: venv
	$(PY) -m pip install -e '.[test]'

install-models: venv
	$(PY) -m pip install -e '.[models,test]'

check-installed:
	@$(PY) -c "import xboard_voice, pytest" 2>/dev/null || (printf "Dependencies are missing. Run: make install\n"; exit 1)

check-model-deps:
	@$(PY) -c "import speechbrain, faster_whisper" 2>/dev/null || (printf "Model dependencies are missing. Run: make install-models\n"; exit 1)

check-hf:
	@test -x $(HF) || (printf "Hugging Face CLI is missing. Run: make install-models\n"; exit 1)

test: check-installed
	$(PY) -m pytest

dev: check-installed
	XBOARD_VOICE_FAKE_MODE=1 $(PY) -m xboard_voice

run: check-installed check-model-deps models-check
	$(PY) -m xboard_voice

ready:
	curl --fail --silent http://127.0.0.1:8000/health/ready
	@printf "\n"

models-check:
	@test -f models/speaker/hyperparams.yaml || (printf "Missing models/speaker/hyperparams.yaml\n"; exit 1)
	@test -f models/asr/config.json || (printf "Missing models/asr/config.json\n"; exit 1)
	@test -f models/asr/model.bin || (printf "Missing models/asr/model.bin\n"; exit 1)
	@printf "Local model files are present.\n"

models-dry-run: check-hf
	$(HF) download speechbrain/spkrec-ecapa-voxceleb --dry-run
	$(HF) download Systran/faster-whisper-small --dry-run

models-download: check-hf
	$(HF) download speechbrain/spkrec-ecapa-voxceleb --local-dir models/speaker
	$(HF) download Systran/faster-whisper-small --local-dir models/asr
