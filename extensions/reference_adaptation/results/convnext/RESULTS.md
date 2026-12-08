# Reference recording conditions, fixed-quota replay

Calibration estimates were sealed at 2026-11-30T15:45:02.910701+00:00. The calibration and test lists contain 1,350 of 4,500 and 10,800 of 36,000 photographs, respectively. All contrasts and forecasts below use percentage points across the entire test or calibration cohort. The Ev-TTA updates used separate unlabeled calibration photographs.

| State | Alternative vs continuation | Allocation or endpoint | Estimate | Within-class 95% interval | Whole-class 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| convnext | square | directed | +0.189 | [-0.050, +0.456] | [-0.156, +0.539] |
| convnext | square | released_list | +0.189 | [-0.050, +0.456] | [-0.156, +0.539] |
| convnext | square | common_complete | +0.152 | [-0.087, +0.422] | [-0.200, +0.507] |
| convnext | square | uniform | -0.479 | [-0.612, -0.343] | [-0.734, -0.210] |
| convnext | square | directed_minus_uniform | +0.668 | [+0.466, +0.887] | [+0.441, +0.908] |
| convnext | horizontal | directed | -1.986 | [-2.233, -1.706] | [-2.414, -1.525] |
| convnext | horizontal | released_list | -1.986 | [-2.233, -1.706] | [-2.414, -1.525] |
| convnext | horizontal | common_complete | -2.028 | [-2.273, -1.749] | [-2.460, -1.562] |
| convnext | horizontal | uniform | -4.319 | [-4.456, -4.177] | [-4.767, -3.868] |
| convnext | horizontal | directed_minus_uniform | +2.333 | [+2.122, +2.575] | [+2.020, +2.683] |

| State | Alternative vs continuation | Calibration forecast | Predicted | Observed | Error | Within-class 95% interval on error | Whole-class 95% interval on error |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| convnext | square | uniform | -0.187 | +0.189 | -0.376 | [-0.802, +0.039] | [-0.857, +0.086] |
| convnext | square | directed | +0.444 | +0.189 | +0.256 | [-0.464, +0.920] | [-0.522, +0.933] |
| convnext | horizontal | uniform | -4.040 | -1.986 | -2.054 | [-2.528, -1.641] | [-2.628, -1.525] |
| convnext | horizontal | directed | -1.911 | -1.986 | +0.075 | [-0.661, +0.742] | [-0.720, +0.781] |

| State | First | Continue | Horizontal | 6-mm square | Square vs continuation | H vs continuation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| convnext | 47.061 | 48.283 | 46.297 | 48.472 | +0.189 | -1.986 |

The denominators for rescues and losses in the following table are all requested first-block errors and all requested first-block successes, respectively. An incomplete follow-up keeps the first prediction.

| State | Alternative | Completed | Both correct | Rescued | Lost | Neither correct | Rescue given error (%) | Loss given success (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| convnext | continue | 10696 | 820 | 1365 | 925 | 7690 | 15.07 | 53.01 |
| convnext | horizontal | 10751 | 419 | 1051 | 1326 | 8004 | 11.61 | 75.99 |
| convnext | square | 10790 | 769 | 1484 | 976 | 7571 | 16.39 | 55.93 |
