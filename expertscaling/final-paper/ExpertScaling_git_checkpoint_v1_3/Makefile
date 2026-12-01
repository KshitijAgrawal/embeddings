.PHONY: all clean
all: paper.pdf
paper.pdf: paper.tex figures/exp010_calibrated_randomized_frontier.pdf
	latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex
clean:
	latexmk -c paper.tex
