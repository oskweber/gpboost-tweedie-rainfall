# Semester paper: Tweedie GPBoost for daily rainfall

Draft of the semester paper in the ETH thesis template (memoir), built from
the results committed in this repository at commit f0ad1ae (Arizona and
southern Germany radar panels, PR 5 and PR 7). The fixed-power comparison
reads commit d5b9b78 with git, so run the figure script on a git checkout.

- `thesis.pdf`: compiled draft (46 pages).
- `make`: rebuilds the PDF (pdflatex + bibtex, three passes, output in build/pdf).
- `python make_figures.py .. .` (from this folder): regenerates `figures/` and
  `tables/` from the repository's CSV results (needs pandas and matplotlib).
- Chapters: student_intro, student_notation, student_methods, student_experiments,
  student_results, student_discussion, student_conclusion; appendix.tex (simulation
  cells, supplementary results, reproducibility, use of generative AI); abstract in
  student_abstract.tex.

Before submission: fill the placeholders in thesis.tex (author, supervisors,
department, date) and acknowledgments.tex, complete the generative-AI appendix,
sign the declaration of originality, and delete the reminder page
(declaration_note.tex).
