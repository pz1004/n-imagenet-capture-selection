# Matched reference replay with decisions from two event blocks

Frozen 1 December 2026, before computing reference score-combination outcomes. This retrospective comparison reuses photographs already examined under other policies. The v1.8.0 split, logits and recording masks are fixed.

## Population and actions

Use the released ResNet-34 event-histogram, five condition-adapted fits, and released ConvNeXt-Base DiST classifier. Each state uses its original 10,800 lowest first-vertical maximum-softmax-probability requests among 36,000 test photographs in 900 classes. Continue collects the next 30,000 vertical events. Horizontal and 6-mm square use the first 30,000 events from the respective separate recording. An incomplete or unrequested observation keeps the first label. All actions use the same request list within a state. Expected uniform allocation weights each potential request by 0.3.

## Terminal decision

Replacement directly accepts a completed follow-up. Averaging assigns the class with the highest arithmetic mean of the two full softmax probability vectors, computed in double precision from the released logits. Keep-first selection reuses the confidence-difference rule from the transfer study. Fit separate logistic slopes and intercepts for each action and state using all complete, exactly-one-correct pairs among the 4,500 labeled policy photographs (five per class). Standardize the difference in initial minus follow-up maximum softmax probability on those pairs. Minimize summed binary log loss plus half the squared slope. Predict first when its probability of correctness is at least 0.5. Unlabeled adaptation photographs are excluded.

## Estimates and uncertainty

Under each rule report cohort accuracy for first only and for each follow-up, complete requests, errors rescued, correct decisions lost, and correct third-class recoveries. The primary paired comparisons are 6-mm square minus continuation with probability averaging and its change from replacement. For all three terminal rules report that contrast, horizontal minus continuation, the uniformly allocated expectation, and directed minus uniform. For each full-data request list report the fraction each of the three actions can classify correctly if an oracle can select between its two top predictions. A separate action oracle chooses any of the three final outputs under probability averaging when a request is made. It cannot access any additional label in the actual replay.

Use two sets of 2,000 paired percentile bootstrap draws. Use the v1.8.0 RNGs and class-sorted source-hash order. In the within-class design resample calibration and test photos separately, preserving their per-class counts. In the whole-class design draw 900 classes with replacement, retaining members and using the same draw for calibration and test. Refit all selectors on weighted calibration pairs and rerank requests under resampled test weights. Retain paired actions, rules and states for every source. Report the mean over five fixed adapted fits in each draw and the range and SD of individual point estimates. All changes of rule are paired within draw. No assertion of equivalence or selection of favorable rules or model states is planned.

## Verification and release

Verify v1.8.0 archive SHA-256 digests, row IDs, labels, full class map, finite/invalid rows and class indices, first-confidence ordering and original request masks. Reproduce archived replacement decisions and counts per state before scoring new policies. Compare replacement bootstrap draws against the original extension. Save decision-level predictions for all hypothetical actions and full bootstrap draws with explicit axes.
