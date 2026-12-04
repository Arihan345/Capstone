# Report build (end-semester report)
- `figs.py` makes the figures in `fig/` from the result files.
- `b/build.py` edits the previous report (`r.docx`, the mid-semester .docx; keep your own copy) and writes `out.docx`; run `python3 b/pages.py` then `python3 b/build.py final` twice (after converting to PDF with LibreOffice) to fill page numbers.
- Paths inside the scripts point at /tmp/rep and /home/claude/cap; change them to run here.
- Figures 4.15 (a8.png) and 4.16 (live2d.png) were made in the 1 Dec session.
