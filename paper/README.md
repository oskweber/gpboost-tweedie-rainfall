# Semester paper: Tweedie compound Poisson-Gamma models for combined tree-boosting and random effects

Draft of the semester paper in the ETH thesis template (memoir), built from
the results committed in this repository. The benchmark and simulation
results were produced at commit f0ad1ae (Arizona and southern Germany radar
panels, PR 5 and PR 7); the southern Germany run with radar was repeated at
commit 62b1e5d, after the fix to the pooled Tweedie GP fit. The sensitivity
checks are in `checks/` and `results/checks/`. The fixed-power comparison
reads commit d5b9b78 with git, so run the figure script on a git checkout.

- `thesis.pdf`: compiled paper.
- `make`: rebuilds the PDF (pdflatex + bibtex, three passes, output in build/pdf).
- `python make_figures.py .. .` (from this folder): regenerates `figures/` and
  `tables/` from the repository's CSV results (needs pandas and matplotlib).
- Chapters: student_intro, student_notation, student_methods, student_experiments,
  student_results, student_discussion, student_conclusion; appendix.tex (simulation
  cells, supplementary results, Tweedie density methods, reproducibility,
  use of generative AI); abstract in
  student_abstract.tex.

The signed declaration of originality (`declaration-originality.pdf`, blank
form) is handed in separately and is not part of the compiled PDF.
