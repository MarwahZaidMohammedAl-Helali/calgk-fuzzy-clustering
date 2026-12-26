# Fixed test plan, version 17, part 3: are the memberships trustworthy? (written before any membership quality was computed on the 63 fresh datasets)

What was already known when this was written: the ARI and NMI of parts 1 on these datasets (lock17a.jsonl). Membership quality on them had not been computed. The calibration step was developed on the 92 seen datasets only (dev17c.jsonl).

**Step tested.** Memberships u_k are replaced by u_k^b, renormalised. b is chosen from a fixed grid (0.03 to 30) without labels: the data are split in two random halves (3 splits), the method is run on each, groups are matched, and b is the value for which the memberships from one half best predict (Brier score) the assignment made by the other half. The partition does not change. Code: cal.py.

**Data, runs.** The same 52 primary datasets (63 secondary), subsets of at most 2,000 rows, 3 repeats, K given, scores averaged over repeats.
**Measures.** Groups are matched one to one to classes. Brier score of the memberships against the classes (main), AUC of the top membership for telling right from wrong assignments (second), expected calibration error and accuracy on the most certain half (reported).
**H3a (main).** NEW with calibration has a lower Brier score than each of 11 others: the 10 rivals as published, without our step (FCM m=2 and 1+2/d, GK m=2 and 1+2/d, Gath-Geva, GK-entropy, Gaussian and t mixtures, tied and full), and NEW without the step. Two-sided Wilcoxon signed-rank, Holm over 11, level 0.05. The same test on AUC is the second result.
**H3b.** The same against the 10 rivals when they are given our calibration step as well (Holm over 10). On the seen data NEW led here too, but not significantly over all of them (42 primary sets: 0.408 against 0.436 to 0.577).
**H4.** The calibration step lowers the Brier score of each of the 11 methods (Holm over 11). On the seen data it helped all but FCM with m=2.
All results are reported, also if they go against us.
