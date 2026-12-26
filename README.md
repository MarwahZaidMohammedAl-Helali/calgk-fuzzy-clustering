# CalGK

Code, analysis plan and results for the paper "Fuzzifier selection and label-free membership calibration for Gustafson-Kessel fuzzy clustering with elliptical groups".

- `datasets.csv`: the 63 datasets with their sources, sizes and the check that selects the 52 primary ones.
- `plan/`: the analysis plan written before the datasets were clustered, with checksums of the code and data at that time. In the files here only the folder names for the data were changed.
- `code/`: Python and R code.
  - `ck.py` holds the clustering stage of CalGK (`best`, `fit`), `cal.py` the calibration stage.
  - `prep17.py` prepares the datasets from their public sources, which are downloaded separately into `results/data/v17src/`.
  - `lock17a.py`, `lock17b.py`, `lock17c.py` run the comparisons with K given, with K unknown and for the memberships. `rf2.R` and `rfm.R` run the R packages.
  - `simc.py` and `simfix.py` run the simulation, `fmerge.py` the check of the merging limit, `frel.py` the reliability data, `gk15.py` the data-dependent bound, `why*.py` the exploratory analyses of the fuzzifier and of the almost hard version, `e15.py` the comparison with averaging, `dropc.py` the count of removed groups.
  - `summ17.py`, `summ17b.py`, `summ17c.py` print the tests (`summ17c.py` takes `lock17c.jsonl` as its argument), `figures.py` draws the figures from `results/`.
- `results/`: the result of every run and the printed summaries. In these files `NEW` stands for CalGK, `GK_window` and `FCM_window` for the fuzzifier 1 + 2/d, `raw` and `cal` for memberships as fitted and after calibration.

Scripts are run from `results/` with `PYTHONPATH=../code`.

Requirements: Python 3 with numpy, scipy, scikit-learn, matplotlib; h5py, pyarrow and rdatasets for the preparation; R with fclust, ppclust, mclust and jsonlite.
