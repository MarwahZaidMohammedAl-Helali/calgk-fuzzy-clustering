# Fixed test plan, version 17 (written before any clustering of these datasets)

**Method (NEW).** One objective, E[(sum_k p_k D_k^-a)^(-1/(2a))], D_k = squared Mahalanobis distance scaled to unit determinant, a = d/2, which is fuzzifier m = 1 + 2/d and the plain (square-root) distance; group sizes p_k; shapes shrunk towards the shared one with weight n0 = 50 per variable. Starts: k-means, Ward, whitened k-means, lowest objective kept. Settings chosen on 92 already seen datasets, now fixed.
Number of groups: the largest K up to 30 whose partitions from two random halves agree (mean ARI over 3 splits at least 0.8), or the most repeatable K when none does.

**Data.** 63 datasets never clustered here, listed in prep17.jsonl with the rules in prep17.py (chosen by name and label type; labels only used to check how well supervised rules recover them). Primary: the 52 where LDA or 5-NN reaches ARI 0.5 in cross-validation. Secondary: all 63. Three repeats, each a random subset of at most 2,000 rows and its own seeds; scores averaged over repeats.

**Part 1, K given, main hypothesis H1.** NEW has higher ARI than each rival. Fuzzy rivals: FCM (m=2), FCM (m=1+2/d), GK (m=2), GK with pooled shapes (m=2), Gath-Geva, GK with entropy, rooted GK (2023), PFCM, and from the R package fclust: entropy FCM, polynomial FCM, FCM with noise. Other rivals: k-means, Ward, spectral, GMM tied, full, diagonal, the mclust R package, and with the same starts as NEW: Gaussian tied, full, t tied, t full. Two-sided Wilcoxon signed-rank tests over the primary datasets, Holm over all 22 rivals, level 0.05. NMI is reported too.
**H2, theory.** Plain GK at m = 1+2/d beats plain GK at m = 2 (one test).
**Parts of the method** (reported, Holm among themselves): m=2; squared distance; no pooling; one shared shape; no group sizes; Gaussian mixture with the same pooling.

**Part 2, K not given.** NEW with its rule against mclust-style BIC, GMM tied BIC, GMM full BIC, k-means silhouette, FCM with Xie-Beni, ISO-SPLIT, SigClust, dip-test tree, HDBSCAN, UniForCE, and the same repeatability rule on tied GMM and k-means. Same test, Holm over 12. The one-group test value z is stored for every dataset.

**Sensitivity, fixed now.** (a) all 63; (b) one averaged score per family of related datasets: cancer_cell (3), marine_pathogens (2), Tabula Sapiens ts_ (4), Tabula Muris tms_ (7), organ MNIST (2), raman_mpi and raman_spi, saliva alzheimer, parkinson and covid19_salvia, serum_ (2); (c) by data type. A method that fails scores 0 and is counted. Every result is reported, also if NEW loses.
