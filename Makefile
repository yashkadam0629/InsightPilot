.PHONY: install test bench report serve
install: ; pip install -r requirements.txt
test: ; pytest -q
bench: ; python scripts/run_benchmark.py --seeds 10
report: ; python scripts/generate_report.py
serve: ; uvicorn insightpilot.api.app:app --reload
