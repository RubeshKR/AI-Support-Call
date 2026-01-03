.PHONY: setup run clean

venv:
	python3 -m venv venv

setup: venv
	./venv/bin/pip install -r requirements.txt

run:
	./venv/bin/uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

clean:
	rm -rf venv
	rm -rf __pycache__
