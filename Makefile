.PHONY: install sync check test smoke train

install:
	python -m pip install -e ".[all]"
sync:
	python scripts/sync.py
check:
	python scripts/sync.py --check
test:
	python -m unittest discover -s tests -v
smoke:
	python scripts/make_smoke_data.py
	hyperarc train --config configs/smoke_test.env
train:
	hyperarc train --config configs/default.env
