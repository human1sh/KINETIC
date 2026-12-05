.PHONY: test inspect preprocess verify train eval export visualize all docs demo clean

demo:
	@echo "Running KINETIC zero-download end-to-end verification (physics, D4 UQ, splits)..."
	python -m pytest -v tests/test_psf_physics.py

test:
	pytest -q

inspect:
	python main.py inspect

preprocess:
	python main.py preprocess

verify:
	python main.py verify-dataset

train:
	python main.py train

eval:
	python main.py eval --ckpt outputs/checkpoints/kinetic_best.pt

export:
	python main.py export --ckpt outputs/checkpoints/kinetic_best.pt

visualize:
	python main.py visualize --ckpt outputs/checkpoints/kinetic_best.pt

all:
	python main.py all

docs:
	cd docs/feynman_guide && pdflatex -interaction=nonstopmode KINETIC_Feynman_Guide.tex && pdflatex -interaction=nonstopmode KINETIC_Feynman_Guide.tex
	cd docs/first_principles_guide && pdflatex -interaction=nonstopmode KINETIC_First_Principles_Guide.tex && pdflatex -interaction=nonstopmode KINETIC_First_Principles_Guide.tex

clean:
	find . -type d \( -name "__pycache__" -o -name ".pytest_cache" -o -name ".ruff_cache" \) -exec rm -rf {} +
	find docs -type f \( -name "*.aux" -o -name "*.log" -o -name "*.out" -o -name "*.toc" -o -name "*.fls" -o -name "*.fdb_latexmk" \) -delete
