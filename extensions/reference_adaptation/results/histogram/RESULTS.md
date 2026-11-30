# Reference recording conditions, fixed-quota replay

Calibration estimates were sealed at 2026-11-30T15:35:15.141457+00:00. The calibration and test lists contain 1,350 of 4,500 and 10,800 of 36,000 photographs, respectively. All contrasts and forecasts below use percentage points across the entire test or calibration cohort. The Ev-TTA updates used separate unlabeled calibration photographs.

| State | Alternative vs continuation | Allocation or endpoint | Estimate | Within-class 95% interval | Whole-class 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| released | square | directed | -0.061 | [-0.306, +0.183] | [-0.431, +0.353] |
| released | square | released_list | -0.061 | [-0.306, +0.183] | [-0.431, +0.353] |
| released | square | common_complete | -0.090 | [-0.333, +0.155] | [-0.461, +0.327] |
| released | square | uniform | -0.730 | [-0.873, -0.584] | [-1.068, -0.356] |
| released | square | directed_minus_uniform | +0.669 | [+0.443, +0.894] | [+0.406, +0.941] |
| released | horizontal | directed | -1.653 | [-1.911, -1.422] | [-2.125, -1.172] |
| released | horizontal | released_list | -1.653 | [-1.911, -1.422] | [-2.125, -1.172] |
| released | horizontal | common_complete | -1.693 | [-1.953, -1.455] | [-2.172, -1.205] |
| released | horizontal | uniform | -4.099 | [-4.236, -3.961] | [-4.602, -3.583] |
| released | horizontal | directed_minus_uniform | +2.446 | [+2.208, +2.657] | [+2.110, +2.804] |
| adapted_mean | square | directed | -0.083 | [-0.314, +0.153] | [-0.381, +0.237] |
| adapted_mean | square | released_list | -0.205 | [-0.443, +0.043] | [-0.516, +0.127] |
| adapted_mean | square | common_complete | -0.098 | [-0.331, +0.140] | [-0.399, +0.226] |
| adapted_mean | square | uniform | -0.518 | [-0.653, -0.386] | [-0.761, -0.280] |
| adapted_mean | square | directed_minus_uniform | +0.435 | [+0.248, +0.632] | [+0.226, +0.665] |
| adapted_mean | horizontal | directed | -0.541 | [-0.770, -0.299] | [-0.853, -0.212] |
| adapted_mean | horizontal | released_list | -0.718 | [-0.971, -0.473] | [-1.048, -0.384] |
| adapted_mean | horizontal | common_complete | -0.563 | [-0.800, -0.323] | [-0.880, -0.239] |
| adapted_mean | horizontal | uniform | -1.179 | [-1.318, -1.049] | [-1.436, -0.925] |
| adapted_mean | horizontal | directed_minus_uniform | +0.637 | [+0.441, +0.838] | [+0.426, +0.878] |
| adapted_minus_released | square | directed | -0.022 | [-0.327, +0.304] | [-0.462, +0.368] |
| adapted_minus_released | square | released_list | -0.144 | [-0.427, +0.140] | [-0.551, +0.249] |
| adapted_minus_released | square | common_complete | -0.008 | [-0.317, +0.323] | [-0.457, +0.384] |
| adapted_minus_released | square | uniform | +0.212 | [+0.051, +0.379] | [-0.122, +0.526] |
| adapted_minus_released | square | directed_minus_uniform | -0.234 | [-0.500, +0.047] | [-0.558, +0.069] |
| adapted_minus_released | horizontal | directed | +1.112 | [+0.812, +1.438] | [+0.642, +1.627] |
| adapted_minus_released | horizontal | released_list | +0.934 | [+0.643, +1.241] | [+0.445, +1.422] |
| adapted_minus_released | horizontal | common_complete | +1.130 | [+0.832, +1.465] | [+0.654, +1.643] |
| adapted_minus_released | horizontal | uniform | +2.921 | [+2.755, +3.092] | [+2.416, +3.410] |
| adapted_minus_released | horizontal | directed_minus_uniform | -1.809 | [-2.093, -1.518] | [-2.213, -1.413] |

| State | Alternative vs continuation | Calibration forecast | Predicted | Observed | Error | Within-class 95% interval on error | Whole-class 95% interval on error |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| released | square | uniform | -0.693 | -0.061 | -0.632 | [-1.085, -0.191] | [-1.135, -0.104] |
| released | square | directed | -0.378 | -0.061 | -0.317 | [-1.020, +0.367] | [-1.100, +0.447] |
| released | horizontal | uniform | -4.247 | -1.653 | -2.594 | [-3.033, -2.140] | [-3.142, -2.048] |
| released | horizontal | directed | -1.889 | -1.653 | -0.236 | [-0.834, +0.478] | [-0.895, +0.508] |
| adapted_mean | square | uniform | -0.329 | -0.083 | -0.246 | [-0.638, +0.168] | [-0.707, +0.220] |
| adapted_mean | square | directed | -0.142 | -0.083 | -0.059 | [-0.685, +0.582] | [-0.721, +0.625] |
| adapted_mean | horizontal | uniform | -0.963 | -0.541 | -0.422 | [-0.840, -0.010] | [-0.894, +0.071] |
| adapted_mean | horizontal | directed | -0.516 | -0.541 | +0.026 | [-0.643, +0.652] | [-0.736, +0.746] |

| State | First | Continue | Horizontal | 6-mm square | Square vs continuation | H vs continuation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| released | 38.242 | 39.794 | 38.142 | 39.733 | -0.061 | -1.653 |
| seed1 | 44.272 | 46.083 | 45.406 | 45.942 | -0.142 | -0.678 |
| seed2 | 43.861 | 45.828 | 45.269 | 45.683 | -0.144 | -0.558 |
| seed3 | 44.086 | 45.964 | 45.489 | 45.931 | -0.033 | -0.475 |
| seed4 | 43.828 | 45.556 | 45.114 | 45.625 | +0.069 | -0.442 |
| seed5 | 43.967 | 45.811 | 45.258 | 45.644 | -0.167 | -0.553 |

The denominators for rescues and losses in the following table are all requested first-block errors and all requested first-block successes, respectively. An incomplete follow-up keeps the first prediction.

| State | Alternative | Completed | Both correct | Rescued | Lost | Neither correct | Rescue given error (%) | Loss given success (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| released | continue | 10679 | 581 | 1304 | 745 | 8170 | 13.76 | 56.18 |
| released | horizontal | 10737 | 266 | 1024 | 1060 | 8450 | 10.81 | 79.94 |
| released | square | 10786 | 472 | 1391 | 854 | 8083 | 14.68 | 64.40 |
| seed1 | continue | 10712 | 797 | 1475 | 823 | 7705 | 16.07 | 50.80 |
| seed1 | horizontal | 10758 | 591 | 1437 | 1029 | 7743 | 15.65 | 63.52 |
| seed1 | square | 10788 | 694 | 1527 | 926 | 7653 | 16.63 | 57.16 |
| seed2 | continue | 10709 | 774 | 1509 | 801 | 7716 | 16.36 | 50.86 |
| seed2 | horizontal | 10755 | 630 | 1452 | 945 | 7773 | 15.74 | 60.00 |
| seed2 | square | 10789 | 682 | 1549 | 893 | 7676 | 16.79 | 56.70 |
| seed3 | continue | 10712 | 748 | 1492 | 816 | 7744 | 16.15 | 52.17 |
| seed3 | horizontal | 10760 | 579 | 1490 | 985 | 7746 | 16.13 | 62.98 |
| seed3 | square | 10789 | 644 | 1584 | 920 | 7652 | 17.15 | 58.82 |
| seed4 | continue | 10706 | 754 | 1456 | 834 | 7756 | 15.81 | 52.52 |
| seed4 | horizontal | 10760 | 632 | 1419 | 956 | 7793 | 15.40 | 60.20 |
| seed4 | square | 10788 | 692 | 1543 | 896 | 7669 | 16.75 | 56.42 |
| seed5 | continue | 10708 | 761 | 1489 | 825 | 7725 | 16.16 | 52.02 |
| seed5 | horizontal | 10759 | 616 | 1435 | 970 | 7779 | 15.57 | 61.16 |
| seed5 | square | 10789 | 670 | 1520 | 916 | 7694 | 16.50 | 57.76 |
