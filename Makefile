PY ?= python

.PHONY: install install-js test lint eval demo-support demo-scraper demo-agent pdf

install:            ## install the package + dev tools
	$(PY) -m pip install -e ".[dev]"

install-js:         ## optional: headless browser for JavaScript-rendered pages
	$(PY) -m pip install -e ".[js]" && $(PY) -m playwright install chromium

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts

eval:               ## Part 1 evaluation on the labelled sample emails
	$(PY) -m agentic.support_agent.evaluate

demo-support:       ## Part 1: process all sample emails
	$(PY) -m agentic.support_agent --all

demo-scraper:       ## Part 2: summarise a long local page (no network needed)
	$(PY) -m agentic.scraper tests/fixtures/long_article.html --max-words 120

demo-agent:         ## Part 3: interactive chat over the sample document
	$(PY) -m agentic.doc_agent

pdf:                ## rebuild docs/ARCHITECTURE.pdf
	$(PY) scripts/build_architecture_pdf.py
