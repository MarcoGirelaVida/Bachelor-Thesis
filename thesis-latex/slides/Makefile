# Defense slides.  metropolis needs xelatex.
LATEXMK = latexmk -xelatex -interaction=nonstopmode

.PHONY: all notes handout deck clean watch

all:                     ## main.pdf -- the deck you project
	$(LATEXMK) main.tex

notes:                   ## notes.pdf -- slide left, speaker notes right
	$(LATEXMK) notes.tex

handout:                 ## handout.pdf -- notes only, printable script
	$(LATEXMK) handout.tex

deck:                    ## deck.pdf -- slides with the notes compiled away
	$(LATEXMK) deck.tex

watch:                   ## rebuild main.pdf on every save
	$(LATEXMK) -pvc main.tex

clean:
	$(LATEXMK) -C main.tex notes.tex handout.tex deck.tex
	rm -f *.nav *.snm *.vrb
