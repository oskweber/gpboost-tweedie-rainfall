# Semester paper: When does Tweedie GPBoost help?

Draft of the semester paper in the ETH thesis template (memoir), built from
oskweber/gpboost-tweedie-rainfall at commit 688845c (estimated Tweedie power, PR 4). The fixed-power comparison reads commit d5b9b78 from the repo with git, so pass a git checkout of the repo.

- `thesis.pdf`: compiled draft (45 pages).
- `make`: rebuilds the PDF (pdflatex + bibtex, three passes, output in build/pdf).
- `python make_figures.py <repo_dir> .`: regenerates `figures/` and `tables/` from the repo's CSV results (needs pandas and matplotlib).
- Chapters: student_intro, student_notation, student_methods, student_experiments, student_results, student_discussion, student_conclusion; appendix.tex; abstract in student_abstract.tex.

Before submission: fill the placeholders in thesis.tex (author, supervisors, department, date) and acknowledgments.tex, complete the generative-AI appendix, sign the declaration of originality, and delete the reminder page (declaration_note.tex).
