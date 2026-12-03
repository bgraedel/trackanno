# Accuracy of every clip feature

10574 clips of 50 frames from 490 cells, real noise, 100 fps, 0.325 um/px. Measured with jitter and dropouts unless marked; clean = noise-free keypoints; line = a centerline track. Bias: median error (rel = measured / true - 1). p90: 90th percentile of the absolute error, with its 5-95% interval over resampled cells. CCC: Lin's concordance with the truth over the clips of that beat type. R: share of the real within-behaviour spread not taken up by the error (1 - (error sd / real sd)^2, both robust, so rare gross errors do not show). Off: share of clips whose error exceeds the real within-behaviour sd. Resolvable: at least 2.5 beat cycles in the spectral window and a wavelength of at least 2.5 keypoint spacings.

## beat

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | CCC [5-95%] | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|
| inst_amp_asym | exact angle | fast | 290 | 0.13 | -0.0282 (-0.0126) | 0.159 [0.136-0.185] | 0.60 [0.50-0.67] | 0.95 | 9.6% | 0.0% |
| inst_amp_asym | exact angle | fast, resolvable | 249 | 0.122 | -0.0226 (-0.00824) | 0.0942 [0.0799-0.112] | 0.80 [0.73-0.85] | 0.97 | 2.6% | 0.0% |
| inst_amp_asym | exact angle | slow | 207 | 0.303 | -0.0782 (-0.0592) | 0.396 [0.325-0.481] | 0.56 [0.46-0.65] | 0.84 | 13.5% | 0.0% |
| inst_amp_asym | exact angle | slow, resolvable | 115 | 0.29 | -0.0455 (-0.0212) | 0.205 [0.172-0.23] | 0.78 [0.70-0.86] | 0.95 | 3.8% | 0.0% |
| inst_amp_asym | exact angle | still | 22 | 0 | +0.117 (-) | 0.266 [0.239-0.308] | 0.00 [0.00-0.00] | 0.12 | 44.9% | 0.0% |
| inst_amp_mean | exact angle | fast | 290 | 0.455 | -4.0% (+0.0%) | 41.5% [31.3%-50.7%] | 0.82 [0.75-0.88] | 0.98 | 9.1% | 0.0% |
| inst_amp_mean | exact angle | fast, resolvable | 249 | 0.425 | -2.8% (+0.4%) | 15.5% [13.7%-17.0%] | 0.98 [0.97-0.98] | 0.99 | 0.1% | 0.0% |
| inst_amp_mean | exact angle | slow | 207 | 0.448 | -11.1% (-8.9%) | 86.7% [80.4%-90.8%] | 0.71 [0.62-0.77] | 0.74 | 27.8% | 0.0% |
| inst_amp_mean | exact angle | slow, resolvable | 115 | 0.439 | -3.8% (-2.7%) | 38.0% [23.0%-278.9%] | 0.93 [0.90-0.95] | 0.95 | 5.0% | 0.0% |
| inst_amp_mean | exact angle | still | 22 | 0 | - (-) | nan%  | nan  | 0.56 | 49.3% | 0.0% |
| inst_amp_para | exact angle | fast | 290 | -0.364 | +0.0792 (+0.0519) | 0.362 [0.292-0.418] | 0.63 [0.55-0.71] | 0.63 | 31.1% | 0.0% |
| inst_amp_para | exact angle | fast, resolvable | 249 | -0.343 | +0.0657 (+0.0394) | 0.193 [0.167-0.217] | 0.84 [0.80-0.88] | 0.79 | 20.4% | 0.0% |
| inst_amp_para | exact angle | slow | 207 | -0.0572 | +0.0654 (+0.0334) | 0.273 [0.221-0.422] | 0.32 [-0.07-0.65] | 0.76 | 16.1% | 0.0% |
| inst_amp_para | exact angle | slow, resolvable | 115 | -0.0406 | +0.044 (+0.0102) | 0.172 [0.145-0.213] | 0.87 [0.79-0.91] | 0.81 | 7.4% | 0.0% |
| inst_amp_para | exact angle | still | 22 | 0 | +0.0267 (-) | 0.147 [0.131-0.163] | 0.00 [0.00-0.00] | 0.81 | 15.8% | 0.0% |
| inst_angle_mean | exact angle | fast | 290 | 0.236 | +0.000241 (-4.42e-06) | 0.0436 [0.0402-0.0478] | 1.00 [0.99-1.00] | 1.00 | 0.0% | 0.0% |
| inst_angle_mean | exact angle | fast, resolvable | 249 | 0.227 | +0.000103 (-4.42e-06) | 0.0471 [0.0432-0.0514] | 0.99 [0.99-1.00] | 1.00 | 0.0% | 0.0% |
| inst_angle_mean | exact angle | slow | 207 | 0.95 | -0.00275 (-0.0044) | 0.115 [0.1-0.13] | 0.99 [0.99-1.00] | 1.00 | 0.2% | 0.0% |
| inst_angle_mean | exact angle | slow, resolvable | 115 | 0.867 | +0.00536 (-0.000886) | 0.0879 [0.0736-0.105] | 1.00 [0.99-1.00] | 1.00 | 0.0% | 0.0% |
| inst_angle_mean | exact angle | still | 22 | 1.07 | +0.00372 (-0.00586) | 0.128 [0.0955-0.17] | 1.00 [1.00-1.00] | 0.99 | 0.0% | 0.0% |
| inst_angle_sd | exact angle | fast | 290 | 0.0794 | +0.0143 (+0.000386) | 0.0385 [0.0359-0.0406] | 0.98 [0.98-0.99] | 0.99 | 0.0% | 0.0% |
| inst_angle_sd | exact angle | fast, resolvable | 249 | 0.0953 | +0.0118 (+0.000137) | 0.0354 [0.032-0.0398] | 0.99 [0.98-0.99] | 0.99 | 0.0% | 0.0% |
| inst_angle_sd | exact angle | slow | 207 | 0.0524 | +0.0443 (+0.00168) | 0.171 [0.146-0.203] | 0.51 [0.31-0.69] | 0.98 | 2.9% | 0.0% |
| inst_angle_sd | exact angle | slow, resolvable | 115 | 0.0864 | +0.0355 (+0.00139) | 0.169 [0.122-0.209] | 0.74 [0.56-0.84] | 0.98 | 1.8% | 0.0% |
| inst_angle_sd | exact angle | still | 22 | 0 | +0.151 (+0) | 0.345 [0.263-0.423] | 0.00 [0.00-0.00] | -0.21 | 55.6% | 0.0% |
| inst_confident_frac | no true value | fast | 290 | - | | | | | | |
| inst_confident_frac | no true value | fast, resolvable | 249 | - | | | | | | |
| inst_confident_frac | no true value | slow | 207 | - | | | | | | |
| inst_confident_frac | no true value | slow, resolvable | 115 | - | | | | | | |
| inst_confident_frac | no true value | still | 22 | - | | | | | | |
| inst_curvature_mean | exact angle | fast | 290 | 0.0475 | +0.3% (-7.7%) | 120.4% [95.6%-163.6%] | 0.48 [0.34-0.59] | 0.79 | 26.1% | 0.0% |
| inst_curvature_mean | exact angle | fast, resolvable | 249 | 0.0401 | +5.2% (-6.0%) | 139.0% [101.1%-187.1%] | 0.70 [0.61-0.79] | 0.89 | 16.5% | 0.0% |
| inst_curvature_mean | exact angle | slow | 207 | 0.141 | -10.7% (-11.0%) | 75.1% [58.5%-80.5%] | 0.50 [0.36-0.62] | 0.55 | 33.6% | 0.0% |
| inst_curvature_mean | exact angle | slow, resolvable | 115 | 0.1 | -1.2% (-4.8%) | 27.2% [23.5%-35.3%] | 0.92 [0.87-0.96] | 0.86 | 9.6% | 0.0% |
| inst_curvature_mean | exact angle | still | 22 | 0.119 | +1.9% (+2.9%) | 14.9% [10.6%-24.2%] | 0.96 [0.91-0.98] | 0.95 | 11.6% | 0.0% |
| inst_direction | simulator | fast | 290 | | 89.5% right (91.1%) | | | | | 0.0% |
| inst_direction | simulator | fast, resolvable | 249 | | 97.8% right (99.9%) | | | | | 0.0% |
| inst_direction | simulator | slow | 207 | | 80.1% right (84.7%) | | | | | 0.0% |
| inst_direction | simulator | slow, resolvable | 115 | | 93.9% right (100.0%) | | | | | 0.0% |
| inst_direction | simulator | still | 22 | - | | | | | | |
| inst_excess | no true value | fast | 290 | - | | | | | | |
| inst_excess | no true value | fast, resolvable | 249 | - | | | | | | |
| inst_excess | no true value | slow | 207 | - | | | | | | |
| inst_excess | no true value | slow, resolvable | 115 | - | | | | | | |
| inst_excess | no true value | still | 22 | - | | | | | | |
| inst_freq_hz | simulator | fast | 290 | 21.4 | -0.0% (-0.0%) | 1.4% [1.1%-1.7%] | 0.77 [0.66-0.89] | 1.00 | 1.2% | 0.0% |
| inst_freq_hz | simulator | fast, resolvable | 249 | 21.2 | -0.0% (+0.0%) | 1.6% [1.3%-2.0%] | 0.73 [0.62-0.87] | 1.00 | 1.4% | 0.0% |
| inst_freq_hz | simulator | slow | 207 | 6.19 | +0.0% (-0.0%) | 33.3% [7.7%-56.2%] | 0.59 [0.48-0.72] | 1.00 | 9.2% | 0.0% |
| inst_freq_hz | simulator | slow, resolvable | 115 | 7.38 | +0.0% (-0.0%) | 3.8% [1.8%-34.9%] | 0.48 [0.31-0.75] | 1.00 | 6.2% | 0.0% |
| inst_freq_hz | simulator | still | 22 | - | | | | | | |
| inst_freq_sd_hz | simulator | fast | 290 | 0 | +0.177 (+0.0132) | 0.535 [0.474-0.606] | 0.00 [0.00-0.00] | 1.00 | 1.0% | 0.0% |
| inst_freq_sd_hz | simulator | fast, resolvable | 249 | 0 | +0.177 (+0.00842) | 0.573 [0.514-0.644] | 0.00 [0.00-0.00] | 1.00 | 1.2% | 0.0% |
| inst_freq_sd_hz | simulator | slow | 207 | 0 | +0.0455 (+7.05e-05) | 1.28 [0.523-2.17] | 0.00 [0.00-0.00] | 0.98 | 14.9% | 0.0% |
| inst_freq_sd_hz | simulator | slow, resolvable | 115 | 0 | +0.0479 (+4.41e-05) | 0.333 [0.15-1.34] | 0.00 [0.00-0.00] | 0.99 | 9.7% | 0.0% |
| inst_freq_sd_hz | simulator | still | 22 | - | | | | | | |
| inst_phase_asym | exact angle | fast | 290 | 2.98 | -0.0829 (-0.0296) | 4.7 [1.14-16.4] | -0.19 [-0.31--0.07] | 0.99 | 11.1% | 0.0% |
| inst_phase_asym | exact angle | fast, resolvable | 249 | 2.55 | -0.0435 (-0.0134) | 0.547 [0.479-0.626] | 0.95 [0.93-0.97] | 0.99 | 1.1% | 0.0% |
| inst_phase_asym | exact angle | slow | 207 | -4.96 | +0.446 (+0.225) | 16.9 [16.1-18.8] | -0.15 [-0.18--0.11] | 0.38 | 39.0% | 0.0% |
| inst_phase_asym | exact angle | slow, resolvable | 115 | -3.54 | +0.168 (+0.0637) | 1.19 [0.883-1.83] | 0.83 [0.74-0.91] | 0.90 | 13.9% | 0.0% |
| inst_phase_asym | exact angle | still | 22 | - | | | | | | |
| inst_phase_para | exact angle | fast | 290 | -0.0333 | -0.0615 (-0.0801) | 0.604 [0.555-0.633] | 0.19 [0.13-0.28] | 0.63 | 24.3% | 0.0% |
| inst_phase_para | exact angle | fast, resolvable | 249 | -0.0346 | -0.0777 (-0.1) | 0.596 [0.55-0.632] | 0.30 [0.23-0.37] | 0.68 | 24.4% | 0.0% |
| inst_phase_para | exact angle | slow | 207 | 0.0159 | -0.0157 (-0.006) | 1.22 [1.05-1.45] | 0.01 [-0.01-0.03] | 0.67 | 21.8% | 0.0% |
| inst_phase_para | exact angle | slow, resolvable | 115 | 0.016 | +0.0218 (+0.0263) | 0.845 [0.734-0.968] | 0.06 [0.00-0.13] | 0.82 | 14.0% | 0.0% |
| inst_phase_para | exact angle | still | 22 | - | | | | | | |
| inst_phase_slope | exact angle | fast | 290 | 0.123 | -0.00463 (-0.00195) | 0.317 [0.0706-0.424] | 0.02 [-0.12-0.18] | 0.99 | 11.3% | 0.0% |
| inst_phase_slope | exact angle | fast, resolvable | 249 | 0.111 | -0.00302 (-0.001) | 0.0296 [0.0244-0.0351] | 0.75 [0.64-0.87] | 1.00 | 1.8% | 0.0% |
| inst_phase_slope | exact angle | slow | 207 | -0.195 | +0.0146 (+0.00651) | 0.819 [0.611-0.97] | -0.18 [-0.22--0.13] | 0.84 | 34.6% | 0.0% |
| inst_phase_slope | exact angle | slow, resolvable | 115 | -0.154 | +0.00637 (+0.00265) | 0.0933 [0.0578-0.238] | 0.23 [-0.08-0.60] | 0.96 | 12.4% | 0.0% |
| inst_phase_slope | exact angle | still | 22 | - | | | | | | |
| inst_wavelength_px | exact angle | fast | 290 | 51 | +3.6% (+1.8%) | 64.2% [43.4%-78.4%] | 0.65 [0.55-0.76] | 1.00 | 1.5% | 0.0% |
| inst_wavelength_px | exact angle | fast, resolvable | 249 | 56.7 | +2.4% (+0.9%) | 30.4% [22.7%-37.0%] | 0.73 [0.58-0.86] | 1.00 | 1.7% | 0.0% |
| inst_wavelength_px | exact angle | slow | 207 | 32.2 | +7.4% (+3.6%) | 799.8% [514.3%-1394.7%] | -0.12 [-0.19--0.03] | 1.00 | 10.6% | 0.0% |
| inst_wavelength_px | exact angle | slow, resolvable | 115 | 40.7 | +3.8% (+1.6%) | 49.7% [30.7%-89.6%] | 0.55 [0.36-0.73] | 1.00 | 1.8% | 0.0% |
| inst_wavelength_px | exact angle | still | 22 | - | | | | | | |

## waveform

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | CCC [5-95%] | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|
| wave_amp_asym | exact angle | fast | 290 | 0.13 | -0.124 (-0.121) | 0.227 [0.213-0.241] | 0.20 [0.16-0.24] | 0.69 | 46.9% | 0.0% |
| wave_amp_asym | exact angle | fast, resolvable | 249 | 0.121 | -0.115 (-0.11) | 0.216 [0.203-0.231] | 0.24 [0.20-0.29] | 0.72 | 41.9% | 0.0% |
| wave_amp_asym | exact angle | slow | 207 | 0.307 | -0.143 (-0.146) | 0.424 [0.377-0.48] | 0.47 [0.38-0.56] | 0.26 | 41.6% | 0.5% |
| wave_amp_asym | exact angle | slow, resolvable | 115 | 0.288 | -0.117 (-0.117) | 0.35 [0.318-0.397] | 0.63 [0.55-0.69] | 0.51 | 32.4% | 0.8% |
| wave_amp_asym | exact angle | still | 22 | 0 | +0.123 (+0.0337) | 0.466 [0.369-0.525] | 0.00 [0.00-0.00] | -2.03 | 55.5% | 3.9% |
| wave_amp_integral | exact angle | fast | 290 | 17.9 | -27.0% (-24.0%) | 72.9% [67.4%-76.4%] | 0.52 [0.42-0.61] | 0.12 | 43.8% | 0.0% |
| wave_amp_integral | exact angle | fast, resolvable | 249 | 15.4 | -23.6% (-20.4%) | 53.4% [47.6%-57.3%] | 0.82 [0.78-0.85] | 0.48 | 34.8% | 0.0% |
| wave_amp_integral | exact angle | slow | 207 | 19.9 | -30.8% (-38.1%) | 90.8% [83.9%-98.4%] | 0.49 [0.41-0.58] | 0.17 | 35.2% | 0.5% |
| wave_amp_integral | exact angle | slow, resolvable | 115 | 15.9 | -17.9% (-24.8%) | 94.4% [52.4%-242.2%] | 0.81 [0.78-0.85] | 0.73 | 16.3% | 0.8% |
| wave_amp_integral | exact angle | still | 22 | 0 | - (-) | nan%  | nan  | 0.66 | 29.1% | 3.9% |
| wave_amp_mean | exact angle | fast | 290 | 0.454 | -28.3% (-22.4%) | 71.9% [65.9%-74.5%] | 0.52 [0.44-0.61] | 0.47 | 37.6% | 0.0% |
| wave_amp_mean | exact angle | fast, resolvable | 249 | 0.425 | -25.1% (-18.7%) | 52.0% [47.2%-57.5%] | 0.73 [0.68-0.77] | 0.69 | 28.2% | 0.0% |
| wave_amp_mean | exact angle | slow | 207 | 0.448 | -29.5% (-32.0%) | 89.3% [82.2%-92.0%] | 0.55 [0.47-0.63] | 0.69 | 21.2% | 0.5% |
| wave_amp_mean | exact angle | slow, resolvable | 115 | 0.439 | -19.3% (-19.4%) | 82.2% [48.5%-207.1%] | 0.77 [0.72-0.81] | 0.87 | 5.2% | 0.8% |
| wave_amp_mean | exact angle | still | 22 | 0 | - (-) | nan%  | nan  | 0.81 | 16.8% | 3.9% |
| wave_amp_para | exact angle | fast | 290 | -0.364 | +0.247 (+0.246) | 0.527 [0.475-0.579] | 0.25 [0.21-0.28] | -3.77 | 90.2% | 0.0% |
| wave_amp_para | exact angle | fast, resolvable | 249 | -0.342 | +0.227 (+0.231) | 0.48 [0.419-0.527] | 0.32 [0.28-0.36] | -2.68 | 89.1% | 0.0% |
| wave_amp_para | exact angle | slow | 207 | -0.057 | +0.0926 (+0.0834) | 0.411 [0.32-0.504] | 0.19 [-0.01-0.41] | 0.31 | 37.7% | 0.5% |
| wave_amp_para | exact angle | slow, resolvable | 115 | -0.0405 | +0.0835 (+0.0831) | 0.316 [0.271-0.369] | 0.51 [0.39-0.60] | 0.41 | 35.1% | 0.8% |
| wave_amp_para | exact angle | still | 22 | 0 | +0.0573 (+0.0178) | 0.277 [0.211-0.337] | 0.00 [0.00-0.00] | -3.09 | 54.6% | 3.9% |
| wave_angular_amp | exact angle | fast | 290 | 0.976 | -14.4% (-28.4%) | 58.8% [48.1%-74.8%] | 0.63 [0.55-0.71] | 0.72 | 18.8% | 0.0% |
| wave_angular_amp | exact angle | fast, resolvable | 249 | 0.894 | -11.5% (-25.1%) | 39.0% [34.9%-45.9%] | 0.86 [0.83-0.88] | 0.81 | 8.1% | 0.0% |
| wave_angular_amp | exact angle | slow | 207 | 0.958 | -8.0% (-23.0%) | 106.6% [82.2%-240.1%] | 0.60 [0.54-0.64] | 0.62 | 21.3% | 0.5% |
| wave_angular_amp | exact angle | slow, resolvable | 115 | 0.94 | +3.0% (-13.2%) | 170.1% [79.4%-509.5%] | 0.67 [0.61-0.74] | 0.78 | 12.7% | 0.8% |
| wave_angular_amp | exact angle | still | 22 | 0 | - (-) | nan%  | nan  | 0.04 | 53.2% | 3.9% |
| wave_bad_window | same analysis, exact flagellum | fast | 290 | | 70.0% right (99.1%) | | | | | 0.0% |
| wave_bad_window | same analysis, exact flagellum | fast, resolvable | 249 | | 69.3% right (100.0%) | | | | | 0.0% |
| wave_bad_window | same analysis, exact flagellum | slow | 207 | | 29.6% right (91.4%) | | | | | 0.5% |
| wave_bad_window | same analysis, exact flagellum | slow, resolvable | 115 | | 30.6% right (96.3%) | | | | | 0.8% |
| wave_bad_window | same analysis, exact flagellum | still | 22 | | 25.2% right (100.0%) | | | | | 3.9% |
| wave_censored | same analysis, exact flagellum | fast | 290 | | 88.5% right (100.0%) | | | | | 0.0% |
| wave_censored | same analysis, exact flagellum | fast, resolvable | 249 | | 87.9% right (100.0%) | | | | | 0.0% |
| wave_censored | same analysis, exact flagellum | slow | 207 | | 31.1% right (84.0%) | | | | | 0.5% |
| wave_censored | same analysis, exact flagellum | slow, resolvable | 115 | | 30.2% right (91.0%) | | | | | 0.8% |
| wave_censored | same analysis, exact flagellum | still | 22 | | 34.0% right (100.0%) | | | | | 3.9% |
| wave_direction | simulator | fast | 290 | | 89.7% right (86.0%) | | | | | 0.0% |
| wave_direction | simulator | fast, resolvable | 249 | | 97.6% right (93.1%) | | | | | 0.0% |
| wave_direction | simulator | slow | 207 | | 79.0% right (81.7%) | | | | | 0.5% |
| wave_direction | simulator | slow, resolvable | 115 | | 91.3% right (98.7%) | | | | | 0.8% |
| wave_direction | simulator | still | 22 | - | | | | | | |
| wave_disp_amp_max | exact angle | fast | 290 | 7.06 | +54.6% (+23.6%) | 196.9% [167.4%-234.7%] | 0.60 [0.56-0.65] | 0.91 | 9.3% | 0.0% |
| wave_disp_amp_max | exact angle | fast, resolvable | 249 | 7.83 | +49.3% (+23.3%) | 187.2% [142.7%-240.3%] | 0.62 [0.57-0.67] | 0.92 | 8.8% | 0.0% |
| wave_disp_amp_max | exact angle | slow | 207 | 4.47 | +57.8% (+13.1%) | 691.6% [391.3%-912.1%] | 0.65 [0.60-0.71] | 0.97 | 0.5% | 0.5% |
| wave_disp_amp_max | exact angle | slow, resolvable | 115 | 5.59 | +38.4% (+11.4%) | 190.0% [120.2%-313.8%] | 0.72 [0.65-0.77] | 0.97 | 0.1% | 0.8% |
| wave_disp_amp_max | exact angle | still | 22 | 0 | - (-) | nan%  | nan  | 0.94 | 12.4% | 3.9% |
| wave_disp_amp_mean | exact angle | fast | 290 | 3.93 | +64.6% (+31.3%) | 200.8% [172.1%-235.7%] | 0.58 [0.53-0.61] | 0.92 | 19.1% | 0.0% |
| wave_disp_amp_mean | exact angle | fast, resolvable | 249 | 4.23 | +61.2% (+31.7%) | 200.1% [169.0%-241.0%] | 0.59 [0.54-0.64] | 0.92 | 20.0% | 0.0% |
| wave_disp_amp_mean | exact angle | slow | 207 | 2.32 | +68.4% (+20.4%) | 765.4% [419.9%-944.0%] | 0.64 [0.59-0.69] | 0.95 | 1.3% | 0.5% |
| wave_disp_amp_mean | exact angle | slow, resolvable | 115 | 2.92 | +57.5% (+19.9%) | 235.1% [153.1%-348.1%] | 0.67 [0.61-0.72] | 0.96 | 0.8% | 0.8% |
| wave_disp_amp_mean | exact angle | still | 22 | 0 | - (-) | nan%  | nan  | 0.95 | 3.5% | 3.9% |
| wave_disp_amp_tip | exact angle | fast | 290 | 5.53 | +86.0% (+37.3%) | 416.9% [350.1%-515.3%] | 0.45 [0.40-0.49] | 0.88 | 19.8% | 0.0% |
| wave_disp_amp_tip | exact angle | fast, resolvable | 249 | 6.39 | +82.7% (+37.0%) | 416.5% [354.0%-507.0%] | 0.47 [0.41-0.51] | 0.89 | 20.0% | 0.0% |
| wave_disp_amp_tip | exact angle | slow | 207 | 3.93 | +62.7% (+13.0%) | 827.6% [511.4%-1244.4%] | 0.63 [0.56-0.69] | 0.97 | 0.3% | 0.5% |
| wave_disp_amp_tip | exact angle | slow, resolvable | 115 | 5.19 | +40.7% (+10.6%) | 194.7% [146.8%-363.3%] | 0.71 [0.64-0.77] | 0.98 | 0.0% | 0.8% |
| wave_disp_amp_tip | exact angle | still | 22 | 0 | - (-) | nan%  | nan  | 0.95 | 9.8% | 3.9% |
| wave_excess | no true value | fast | 290 | - | | | | | | |
| wave_excess | no true value | fast, resolvable | 249 | - | | | | | | |
| wave_excess | no true value | slow | 207 | - | | | | | | |
| wave_excess | no true value | slow, resolvable | 115 | - | | | | | | |
| wave_excess | no true value | still | 22 | - | | | | | | |
| wave_fit_error | same analysis, exact flagellum | fast | 290 | 0.315 | +0.0657 (+0.000361) | 0.275 [0.233-0.324] | 0.65 [0.59-0.71] | 0.87 | 12.3% | 0.0% |
| wave_fit_error | same analysis, exact flagellum | fast, resolvable | 249 | 0.313 | +0.0731 (+0.000952) | 0.269 [0.219-0.327] | 0.65 [0.58-0.72] | 0.89 | 12.0% | 0.0% |
| wave_fit_error | same analysis, exact flagellum | slow | 207 | 0.0943 | +0.0229 (+6.43e-05) | 0.168 [0.141-0.216] | 0.57 [0.50-0.66] | 0.88 | 10.5% | 0.5% |
| wave_fit_error | same analysis, exact flagellum | slow, resolvable | 115 | 0.0989 | +0.0254 (+2.61e-05) | 0.17 [0.133-0.259] | 0.59 [0.48-0.68] | 0.88 | 11.0% | 0.8% |
| wave_fit_error | same analysis, exact flagellum | still | 22 | 0.0222 | +0.11 (-1.73e-18) | 0.375 [0.203-0.5] | -0.00 [-0.00-0.00] | 0.55 | 33.6% | 3.9% |
| wave_flow | same analysis, exact flagellum | fast | 290 | -0.76 | +0.111 (+0.0306) | 0.612 [0.42-1.09] | 0.11 [0.03-0.20] | 0.91 | 16.7% | 0.0% |
| wave_flow | same analysis, exact flagellum | fast, resolvable | 249 | -0.741 | +0.0953 (+0.0205) | 0.261 [0.228-0.288] | 0.69 [0.64-0.74] | 0.95 | 4.7% | 0.0% |
| wave_flow | same analysis, exact flagellum | slow | 207 | 0.614 | -0.439 (+0.0521) | 0.81 [0.735-0.878] | 0.03 [-0.01-0.07] | -0.29 | 68.4% | 0.0% |
| wave_flow | same analysis, exact flagellum | slow, resolvable | 115 | 0.629 | -0.302 (+0.0949) | 0.646 [0.587-0.696] | 0.12 [0.07-0.19] | -0.61 | 51.8% | 0.0% |
| wave_flow | same analysis, exact flagellum | still | 22 | - | | | | | | |
| wave_flow_coherence | same analysis, exact flagellum | fast | 290 | 0.76 | -0.107 (-0.0301) | 0.367 [0.308-0.425] | 0.45 [0.36-0.55] | 0.92 | 12.3% | 0.0% |
| wave_flow_coherence | same analysis, exact flagellum | fast, resolvable | 249 | 0.741 | -0.0941 (-0.0205) | 0.247 [0.213-0.278] | 0.70 [0.64-0.75] | 0.95 | 4.5% | 0.0% |
| wave_flow_coherence | same analysis, exact flagellum | slow | 207 | 0.614 | -0.351 (+0.0954) | 0.586 [0.543-0.643] | 0.10 [0.06-0.14] | -0.09 | 76.4% | 0.0% |
| wave_flow_coherence | same analysis, exact flagellum | slow, resolvable | 115 | 0.629 | -0.281 (+0.0949) | 0.542 [0.484-0.588] | 0.14 [0.08-0.21] | -1.29 | 63.6% | 0.0% |
| wave_flow_coherence | same analysis, exact flagellum | still | 22 | - | | | | | | |
| wave_flow_direction | simulator | fast | 290 | | 90.4% right (91.4%) | | | | | 0.0% |
| wave_flow_direction | simulator | fast, resolvable | 249 | | 98.8% right (100.0%) | | | | | 0.0% |
| wave_flow_direction | simulator | slow | 207 | | 74.4% right (81.8%) | | | | | 0.0% |
| wave_flow_direction | simulator | slow, resolvable | 115 | | 91.3% right (100.0%) | | | | | 0.0% |
| wave_flow_direction | simulator | still | 22 | - | | | | | | |
| wave_freq_central_hz | simulator | fast | 290 | 21.4 | -0.5% (-0.4%) | 5.4% [3.7%-7.8%] | 0.52 [0.41-0.66] | 1.00 | 4.1% | 0.0% |
| wave_freq_central_hz | simulator | fast, resolvable | 249 | 21.2 | -0.5% (-0.4%) | 5.5% [3.8%-8.1%] | 0.56 [0.44-0.72] | 1.00 | 3.4% | 0.0% |
| wave_freq_central_hz | simulator | slow | 207 | 6.19 | +4.6% (+0.8%) | 131.3% [92.7%-161.0%] | 0.17 [0.11-0.26] | 0.90 | 16.8% | 0.5% |
| wave_freq_central_hz | simulator | slow, resolvable | 115 | 7.38 | +3.4% (+0.6%) | 87.7% [50.6%-134.0%] | 0.17 [0.06-0.30] | 0.94 | 12.8% | 0.8% |
| wave_freq_central_hz | simulator | still | 22 | - | | | | | | |
| wave_freq_distal_hz | simulator | fast | 290 | 21.4 | -0.6% (-0.4%) | 8.5% [5.5%-36.0%] | 0.50 [0.40-0.61] | 1.00 | 4.7% | 0.0% |
| wave_freq_distal_hz | simulator | fast, resolvable | 249 | 21.2 | -0.6% (-0.4%) | 8.2% [4.6%-35.9%] | 0.53 [0.43-0.65] | 1.00 | 4.1% | 0.0% |
| wave_freq_distal_hz | simulator | slow | 207 | 6.19 | +5.4% (+0.6%) | 157.3% [119.0%-199.8%] | 0.09 [0.03-0.18] | 0.90 | 19.8% | 0.5% |
| wave_freq_distal_hz | simulator | slow, resolvable | 115 | 7.38 | +4.3% (+0.6%) | 120.7% [69.5%-168.7%] | 0.11 [0.01-0.24] | 0.94 | 14.3% | 0.8% |
| wave_freq_distal_hz | simulator | still | 22 | - | | | | | | |
| wave_freq_dominance | same analysis, exact flagellum | fast | 290 | 0.268 | -0.0715 (-0.00114) | 0.185 [0.174-0.202] | 0.45 [0.38-0.50] | 0.42 | 45.1% | 0.0% |
| wave_freq_dominance | same analysis, exact flagellum | fast, resolvable | 249 | 0.27 | -0.065 (-0.000544) | 0.186 [0.17-0.208] | 0.45 [0.38-0.51] | 0.44 | 42.1% | 0.0% |
| wave_freq_dominance | same analysis, exact flagellum | slow | 207 | 0.184 | +0.0388 (-0.00246) | 0.251 [0.23-0.277] | 0.40 [0.32-0.48] | 0.62 | 24.2% | 0.5% |
| wave_freq_dominance | same analysis, exact flagellum | slow, resolvable | 115 | 0.202 | +0.0466 (-0.00245) | 0.273 [0.243-0.306] | 0.30 [0.21-0.40] | 0.57 | 27.9% | 0.8% |
| wave_freq_dominance | same analysis, exact flagellum | still | 22 | 0.0267 | +0.168 (-3.47e-18) | 0.346 [0.269-0.408] | -0.00 [-0.00-0.00] | -0.14 | 59.0% | 3.9% |
| wave_freq_drift_hz | simulator | fast | 290 | 0 | +0 (+0) | 0.603 [0.499-0.702] | 0.00 [0.00-0.00] | 1.00 | 10.7% | 9.7% |
| wave_freq_drift_hz | simulator | fast, resolvable | 249 | 0 | +0 (+0) | 0.591 [0.499-0.68] | 0.00 [0.00-0.00] | 1.00 | 10.1% | 10.3% |
| wave_freq_drift_hz | simulator | slow | 207 | 0 | +0.139 (+0) | 1.24 [0.804-1.89] | 0.00 [0.00-0.00] | 0.84 | 28.9% | 57.0% |
| wave_freq_drift_hz | simulator | slow, resolvable | 115 | 0 | +0 (+0) | 0.71 [0.607-0.776] | 0.00 [0.00-0.00] | 1.00 | 21.2% | 55.7% |
| wave_freq_drift_hz | simulator | still | 22 | - | | | | | | |
| wave_freq_hz | simulator | fast | 290 | 21.4 | -0.5% (-0.4%) | 4.4% [3.5%-7.1%] | 0.62 [0.50-0.74] | 1.00 | 3.5% | 0.0% |
| wave_freq_hz | simulator | fast, resolvable | 249 | 21.2 | -0.5% (-0.4%) | 4.6% [3.6%-6.4%] | 0.66 [0.57-0.77] | 1.00 | 3.0% | 0.0% |
| wave_freq_hz | simulator | slow | 207 | 6.19 | +4.5% (+0.8%) | 122.9% [92.7%-153.0%] | 0.20 [0.13-0.30] | 0.91 | 16.0% | 0.5% |
| wave_freq_hz | simulator | slow, resolvable | 115 | 7.38 | +3.4% (+0.6%) | 82.5% [47.1%-125.1%] | 0.22 [0.09-0.39] | 0.94 | 11.4% | 0.8% |
| wave_freq_hz | simulator | still | 22 | - | | | | | | |
| wave_freq_proximal_hz | simulator | fast | 290 | 21.4 | -0.5% (-0.3%) | 5.2% [3.6%-7.7%] | 0.61 [0.51-0.74] | 1.00 | 3.9% | 0.0% |
| wave_freq_proximal_hz | simulator | fast, resolvable | 249 | 21.2 | -0.5% (-0.4%) | 5.5% [3.7%-8.1%] | 0.64 [0.55-0.76] | 1.00 | 3.5% | 0.0% |
| wave_freq_proximal_hz | simulator | slow | 207 | 6.19 | +4.6% (+0.8%) | 117.4% [89.7%-140.8%] | 0.23 [0.15-0.33] | 0.87 | 19.4% | 0.5% |
| wave_freq_proximal_hz | simulator | slow, resolvable | 115 | 7.38 | +3.5% (+0.4%) | 90.5% [56.1%-134.2%] | 0.10 [0.01-0.26] | 0.91 | 15.2% | 0.8% |
| wave_freq_proximal_hz | simulator | still | 22 | - | | | | | | |
| wave_freq_track_sd_hz | simulator | fast | 290 | 3.58e-15 | +0.285 (+0) | 4.18 [2.74-5.89] | 0.28 [0.15-0.41] | 1.00 | 8.9% | 6.8% |
| wave_freq_track_sd_hz | simulator | fast, resolvable | 249 | 3.58e-15 | +0.285 (+0) | 3.57 [1-5.34] | 0.23 [0.11-0.36] | 1.00 | 8.3% | 6.8% |
| wave_freq_track_sd_hz | simulator | slow | 207 | 0 | +0.517 (+0) | 5.93 [3.99-6.7] | 0.43 [0.27-0.58] | 0.98 | 13.5% | 47.1% |
| wave_freq_track_sd_hz | simulator | slow, resolvable | 115 | 0 | +0.397 (+0) | 4.55 [1.18-5.69] | 0.56 [0.36-0.76] | 1.00 | 7.5% | 48.2% |
| wave_freq_track_sd_hz | simulator | still | 22 | - | | | | | | |
| wave_interp_frac | input | fast | 290 | 0.0533 | +0.0133 (-0.0533) | 0.178 [0.162-0.19] | 0.11 [0.08-0.14] | 0.91 | 25.2% | 0.0% |
| wave_interp_frac | input | fast, resolvable | 249 | 0.0533 | +0.0133 (-0.0533) | 0.178 [0.164-0.191] | 0.11 [0.08-0.14] | 0.91 | 25.4% | 0.0% |
| wave_interp_frac | input | slow | 207 | 0.0533 | +0.0945 (-0.0533) | 0.24 [0.223-0.253] | 0.04 [0.02-0.05] | -0.53 | 55.4% | 0.5% |
| wave_interp_frac | input | slow, resolvable | 115 | 0.0533 | +0.103 (-0.0533) | 0.246 [0.227-0.26] | 0.04 [0.02-0.06] | -0.68 | 57.8% | 0.8% |
| wave_interp_frac | input | still | 22 | 0.0533 | +0.134 (-0.0533) | 0.287 [0.252-0.322] | 0.00 [-0.02-0.03] | -5.89 | 74.3% | 3.9% |
| wave_length_px | simulator | fast | 290 | 54 | +1.3% (-1.8%) | 8.5% [7.5%-9.5%] | 0.99 [0.99-1.00] | 0.99 | 1.6% | 0.0% |
| wave_length_px | simulator | fast, resolvable | 249 | 48.4 | +1.7% (-1.3%) | 7.3% [6.0%-8.0%] | 1.00 [1.00-1.00] | 0.99 | 0.0% | 0.0% |
| wave_length_px | simulator | slow | 207 | 53.7 | +0.3% (-7.4%) | 13.8% [12.4%-15.3%] | 0.98 [0.97-0.99] | 0.93 | 10.0% | 0.5% |
| wave_length_px | simulator | slow, resolvable | 115 | 42.6 | +1.7% (-6.0%) | 11.1% [9.6%-12.6%] | 1.00 [0.99-1.00] | 0.97 | 0.8% | 0.8% |
| wave_length_px | simulator | still | 22 | 31.8 | +2.7% (-11.9%) | 9.9% [7.3%-13.2%] | 1.00 [0.99-1.00] | 0.99 | 0.0% | 3.9% |
| wave_phase_asym | exact angle | fast | 290 | 2.98 | -0.808 (-0.916) | 7.94 [4.17-15] | -0.11 [-0.19-0.02] | 0.92 | 19.7% | 0.0% |
| wave_phase_asym | exact angle | fast, resolvable | 249 | 2.55 | -0.735 (-0.844) | 1.52 [1.28-1.78] | 0.73 [0.64-0.81] | 0.94 | 8.5% | 0.0% |
| wave_phase_asym | exact angle | slow | 207 | -5 | +0.994 (+0.864) | 17.3 [15.6-19] | -0.10 [-0.13--0.08] | -0.54 | 53.0% | 0.5% |
| wave_phase_asym | exact angle | slow, resolvable | 115 | -3.48 | +0.577 (+0.606) | 2.02 [1.62-3.59] | 0.67 [0.57-0.76] | 0.73 | 31.6% | 0.8% |
| wave_phase_asym | exact angle | still | 22 | - | | | | | | |
| wave_phase_cycles | exact angle | fast | 290 | 1.11 | -0.488 (-0.527) | 1.77 [1.33-2.18] | 0.30 [0.21-0.40] | 0.59 | 54.5% | 0.0% |
| wave_phase_cycles | exact angle | fast, resolvable | 249 | 1 | -0.454 (-0.482) | 0.8 [0.767-0.856] | 0.54 [0.48-0.61] | 0.75 | 47.6% | 0.0% |
| wave_phase_cycles | exact angle | slow | 207 | 1.79 | -0.699 (-0.641) | 5.46 [3.72-5.88] | -0.04 [-0.06--0.01] | -6.83 | 84.3% | 0.5% |
| wave_phase_cycles | exact angle | slow, resolvable | 115 | 1.39 | -0.481 (-0.482) | 0.92 [0.85-0.967] | 0.52 [0.46-0.58] | -1.35 | 77.2% | 0.8% |
| wave_phase_cycles | exact angle | still | 22 | - | | | | | | |
| wave_phase_para | exact angle | fast | 290 | -0.0175 | +0.174 (+0.165) | 0.686 [0.587-0.742] | 0.09 [0.04-0.16] | 0.48 | 32.7% | 0.0% |
| wave_phase_para | exact angle | fast, resolvable | 249 | -0.0176 | +0.199 (+0.193) | 0.581 [0.509-0.657] | 0.22 [0.14-0.30] | 0.58 | 29.9% | 0.0% |
| wave_phase_para | exact angle | slow | 207 | 0.0106 | -0.258 (-0.39) | 1.08 [0.94-1.21] | -0.00 [-0.02-0.02] | 0.04 | 42.1% | 0.5% |
| wave_phase_para | exact angle | slow, resolvable | 115 | 0.00851 | -0.324 (-0.409) | 0.846 [0.736-0.983] | -0.03 [-0.08-0.02] | 0.41 | 38.7% | 0.8% |
| wave_phase_para | exact angle | still | 22 | - | | | | | | |
| wave_phase_rsq | exact angle | fast | 290 | 0.989 | -0.0162 (-0.0132) | 0.193 [0.146-0.302] | -0.01 [-0.03-0.03] | 0.98 | 10.5% | 0.0% |
| wave_phase_rsq | exact angle | fast, resolvable | 249 | 0.986 | -0.0135 (-0.0105) | 0.108 [0.0781-0.165] | 0.05 [-0.00-0.14] | 0.99 | 6.7% | 0.0% |
| wave_phase_rsq | exact angle | slow | 207 | 0.999 | -0.0485 (-0.0294) | 0.66 [0.585-0.714] | -0.00 [-0.01-0.01] | 0.97 | 20.4% | 0.5% |
| wave_phase_rsq | exact angle | slow, resolvable | 115 | 0.998 | -0.0244 (-0.0172) | 0.382 [0.254-0.612] | 0.03 [0.00-0.06] | 0.99 | 10.3% | 0.8% |
| wave_phase_rsq | exact angle | still | 22 | - | | | | | | |
| wave_phase_slope | exact angle | fast | 290 | 0.123 | -0.0434 (-0.0487) | 0.265 [0.152-0.367] | 0.08 [-0.04-0.21] | 0.89 | 16.6% | 0.0% |
| wave_phase_slope | exact angle | fast, resolvable | 249 | 0.111 | -0.0389 (-0.0416) | 0.0955 [0.0857-0.104] | 0.66 [0.55-0.74] | 0.93 | 5.8% | 0.0% |
| wave_phase_slope | exact angle | slow | 207 | -0.193 | +0.0554 (+0.0354) | 0.77 [0.606-0.898] | -0.13 [-0.15--0.11] | -0.58 | 49.1% | 0.5% |
| wave_phase_slope | exact angle | slow, resolvable | 115 | -0.154 | +0.0299 (+0.0231) | 0.169 [0.127-0.288] | 0.01 [-0.15-0.28] | 0.70 | 29.9% | 0.8% |
| wave_phase_slope | exact angle | still | 22 | - | | | | | | |
| wave_resolvable_hz | same analysis, exact flagellum | fast | 290 | 3.33 | +0 (+0) | 4.73 [3.51-5.6] | 0.00 [-0.00-0.00] | 1.00 | 9.1% | 0.0% |
| wave_resolvable_hz | same analysis, exact flagellum | fast, resolvable | 249 | 3.33 | +0 (+0) | 5.29 [4.17-6.28] | 0.00 [-0.00-0.00] | 1.00 | 10.4% | 0.0% |
| wave_resolvable_hz | same analysis, exact flagellum | slow | 207 | 3.33 | +5.29 (+0) | 19.4 [17.5-21.7] | 0.03 [0.00-0.06] | -0.24 | 42.5% | 0.5% |
| wave_resolvable_hz | same analysis, exact flagellum | slow, resolvable | 115 | 3.33 | +5.93 (+0) | 21.7 [17.5-24.4] | 0.03 [0.00-0.08] | -0.57 | 46.7% | 0.8% |
| wave_resolvable_hz | same analysis, exact flagellum | still | 22 | 3.33 | +8.57 (+0) | 24.4 [21.7-24.4] | 0.00 [-0.00-0.00] | -1.26 | 52.0% | 3.9% |
| wave_speed_px_s | exact angle | fast | 290 | -1.08e+03 | +39.5% (+38.3%) | 572.6% [465.9%-729.1%] | 0.32 [0.26-0.40] | 0.56 | 44.4% | 0.0% |
| wave_speed_px_s | exact angle | fast, resolvable | 249 | -1.19e+03 | +44.7% (+43.2%) | 405.5% [316.5%-479.7%] | 0.39 [0.31-0.47] | 0.50 | 39.2% | 0.0% |
| wave_speed_px_s | exact angle | slow | 207 | 174 | +21.5% (+13.7%) | 4509.0% [2927.8%-6050.3%] | -0.11 [-0.16--0.06] | 0.98 | 21.8% | 0.5% |
| wave_speed_px_s | exact angle | slow, resolvable | 115 | 278 | +20.2% (+16.7%) | 723.9% [282.7%-1330.9%] | 0.10 [-0.00-0.23] | 0.99 | 11.2% | 0.8% |
| wave_speed_px_s | exact angle | still | 22 | - | | | | | | |
| wave_static_asym | exact angle | fast | 290 | -1.6e-06 | -0.000546 (-2.78e-05) | 0.0439 [0.039-0.051] | 0.00 [-0.00-0.01] | 1.00 | 0.0% | 0.0% |
| wave_static_asym | exact angle | fast, resolvable | 249 | 5.59e-07 | -0.000959 (-1.23e-06) | 0.0478 [0.0428-0.0554] | 0.00 [-0.00-0.01] | 1.00 | 0.0% | 0.0% |
| wave_static_asym | exact angle | slow | 207 | 1.28 | +0.00608 (-0.0782) | 0.272 [0.213-0.314] | 0.92 [0.87-0.97] | 0.90 | 5.7% | 0.5% |
| wave_static_asym | exact angle | slow, resolvable | 115 | 1.14 | +0.0118 (-0.0791) | 0.251 [0.2-0.291] | 0.93 [0.88-0.97] | 0.92 | 4.4% | 0.8% |
| wave_static_asym | exact angle | still | 22 | 1.84 | -0.00063 (-0.364) | 0.242 [0.172-0.295] | 0.99 [0.99-1.00] | 0.95 | 3.9% | 3.9% |
| wave_static_mean | exact angle | fast | 290 | 0.212 | -0.00295 (-0.00388) | 0.0383 [0.0323-0.044] | 1.00 [0.99-1.00] | 1.00 | 0.0% | 0.0% |
| wave_static_mean | exact angle | fast, resolvable | 249 | 0.206 | -0.00342 (-0.00393) | 0.0415 [0.0366-0.0466] | 0.99 [0.99-1.00] | 1.00 | 0.0% | 0.0% |
| wave_static_mean | exact angle | slow | 207 | 0.874 | +0.0252 (-0.0175) | 0.141 [0.129-0.159] | 0.98 [0.97-0.99] | 0.98 | 0.4% | 0.5% |
| wave_static_mean | exact angle | slow, resolvable | 115 | 0.846 | +0.029 (-0.0151) | 0.116 [0.0999-0.141] | 0.98 [0.97-0.99] | 0.99 | 0.2% | 0.8% |
| wave_static_mean | exact angle | still | 22 | 0.955 | +0.000392 (-0.156) | 0.179 [0.127-0.198] | 0.99 [0.99-1.00] | 0.97 | 0.7% | 3.9% |
| wave_static_para | exact angle | fast | 290 | 3.04e-05 | -0.000396 (-4.66e-05) | 0.042 [0.0367-0.0479] | 0.01 [0.00-0.02] | 0.98 | 0.8% | 0.0% |
| wave_static_para | exact angle | fast, resolvable | 249 | 2.46e-05 | -0.000633 (-6.77e-05) | 0.0443 [0.04-0.0499] | 0.01 [0.00-0.02] | 0.98 | 0.9% | 0.0% |
| wave_static_para | exact angle | slow | 207 | 0.304 | +0.0097 (+0.0168) | 0.216 [0.186-0.281] | 0.87 [0.82-0.91] | 0.64 | 17.9% | 0.5% |
| wave_static_para | exact angle | slow, resolvable | 115 | 0.341 | -0.00333 (-0.00407) | 0.183 [0.153-0.214] | 0.88 [0.81-0.94] | 0.73 | 13.7% | 0.8% |
| wave_static_para | exact angle | still | 22 | 0.555 | -0.000368 (+1.16e-09) | 0.189 [0.134-0.235] | 0.98 [0.95-0.99] | 0.69 | 22.6% | 3.9% |
| wave_wavelength_px | exact angle | fast | 290 | 50.9 | +63.8% (+67.2%) | 613.0% [512.7%-776.3%] | 0.27 [0.20-0.36] | 0.98 | 15.8% | 0.0% |
| wave_wavelength_px | exact angle | fast, resolvable | 249 | 56.7 | +55.4% (+58.1%) | 471.9% [375.4%-580.5%] | 0.35 [0.27-0.43] | 0.98 | 15.5% | 0.0% |
| wave_wavelength_px | exact angle | slow | 207 | 32.5 | +41.0% (+27.7%) | 3718.3% [2320.6%-5095.1%] | -0.21 [-0.25--0.17] | 0.98 | 18.9% | 0.5% |
| wave_wavelength_px | exact angle | slow, resolvable | 115 | 40.8 | +23.3% (+17.9%) | 268.2% [149.4%-631.4%] | 0.08 [-0.04-0.20] | 1.00 | 7.2% | 0.8% |
| wave_wavelength_px | exact angle | still | 22 | - | | | | | | |
| wave_wavelength_ratio | exact angle | fast | 290 | 0.947 | +62.4% (+77.5%) | 600.4% [475.0%-765.6%] | 0.47 [0.38-0.57] | 0.98 | 18.3% | 0.0% |
| wave_wavelength_ratio | exact angle | fast, resolvable | 249 | 1.11 | +51.7% (+61.8%) | 443.2% [339.9%-556.4%] | 0.55 [0.46-0.63] | 0.98 | 19.2% | 0.0% |
| wave_wavelength_ratio | exact angle | slow | 207 | 0.565 | +41.0% (+35.6%) | 3785.2% [2280.8%-4994.4%] | -0.01 [-0.07-0.08] | 1.00 | 13.5% | 0.5% |
| wave_wavelength_ratio | exact angle | slow, resolvable | 115 | 0.808 | +21.6% (+25.0%) | 245.1% [133.9%-594.1%] | 0.47 [0.34-0.59] | 1.00 | 7.8% | 0.8% |
| wave_wavelength_ratio | exact angle | still | 22 | - | | | | | | |
| wave_window_frames | same analysis, exact flagellum | fast | 290 | 75 | +0 (+0) | 44 [38-47] | 0.00 [0.00-0.00] | 1.00 | 21.1% | 0.0% |
| wave_window_frames | same analysis, exact flagellum | fast, resolvable | 249 | 75 | +0 (+0) | 46 [41-49] | 0.00 [0.00-0.00] | 1.00 | 23.6% | 0.0% |
| wave_window_frames | same analysis, exact flagellum | slow | 207 | 75 | -45 (+0) | 64 [63-65] | 0.02 [0.00-0.05] | -0.59 | 72.1% | 0.5% |
| wave_window_frames | same analysis, exact flagellum | slow, resolvable | 115 | 75 | -48 (+0) | 65 [63-66] | 0.03 [0.00-0.07] | -0.40 | 70.6% | 0.8% |
| wave_window_frames | same analysis, exact flagellum | still | 22 | 75 | -54 (+0) | 66 [65-66] | 0.00 [0.00-0.00] | 0.58 | 69.2% | 3.9% |
| wave_xy_fit_error | same analysis, exact flagellum | fast | 290 | 0.0255 | +0.00744 (-0.000344) | 0.0292 [0.0263-0.0327] | 0.81 [0.75-0.86] | 0.96 | 5.4% | 0.0% |
| wave_xy_fit_error | same analysis, exact flagellum | fast, resolvable | 249 | 0.0235 | +0.00808 (-0.000217) | 0.0291 [0.0259-0.0338] | 0.82 [0.76-0.87] | 0.96 | 5.7% | 0.0% |
| wave_xy_fit_error | same analysis, exact flagellum | slow | 207 | 0.0275 | +0.0131 (+0.000332) | 0.0646 [0.0565-0.0741] | 0.40 [0.29-0.53] | 0.93 | 9.1% | 0.5% |
| wave_xy_fit_error | same analysis, exact flagellum | slow, resolvable | 115 | 0.0314 | +0.0124 (+0.000338) | 0.0628 [0.0535-0.0707] | 0.39 [0.29-0.46] | 0.91 | 8.2% | 0.8% |
| wave_xy_fit_error | same analysis, exact flagellum | still | 22 | 0.00698 | +0.0233 (-9.6e-06) | 0.0961 [0.0565-0.125] | 0.12 [0.10-0.16] | 0.57 | 29.8% | 3.9% |

## kinematic

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | CCC [5-95%] | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|
| area_mean | exact outline | fast | 290 | 2.41e+03 | +0.0% (+0.0%) | 0.5% [0.5%-0.6%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| area_mean | exact outline | slow | 207 | 1.97e+03 | +0.0% (+0.0%) | 0.4% [0.4%-0.5%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| area_mean | exact outline | still | 22 | 1.52e+03 | +0.0% (+0.0%) | 0.0% [0.0%-0.0%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| area_std | exact outline | fast | 290 | 231 | +0 (+0) | 6.18 [5.66-6.67] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| area_std | exact outline | slow | 207 | 156 | +0 (+0) | 4.5 [4.12-4.89] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| area_std | exact outline | still | 22 | 5.68e-14 | +0 (+0) | 1.2e-12 [3.41e-13-2.43e-12] | 0.33 [0.04-0.41] | 1.00 | 0.0% | 0.0% |
| aspect_mean | exact outline | fast | 290 | 0.926 | +0 (+0) | 0.0116 [0.0096-0.0142] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| aspect_mean | exact outline | slow | 207 | 0.965 | +0 (+0) | 0.00976 [0.00867-0.0109] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| aspect_mean | exact outline | still | 22 | 0.806 | +0 (+0) | 4.44e-16 [1.11e-16-8.88e-16] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| aspect_std | exact outline | fast | 290 | 0.101 | +0 (+0) | 0.0055 [0.00452-0.00695] | 1.00 [1.00-1.00] | 1.00 | 0.2% | 0.0% |
| aspect_std | exact outline | slow | 207 | 0.129 | +0 (+0) | 0.00474 [0.00417-0.00559] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| aspect_std | exact outline | still | 22 | 6.94e-18 | +0 (+0) | 4.44e-16 [2.11e-16-9.6e-16] | 0.47 [0.19-0.60] | 1.00 | 0.0% | 0.0% |
| conf_mean | input | fast | 290 | 0.7 | +0 (+0.3) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| conf_mean | input | slow | 207 | 0.701 | +0 (+0.299) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| conf_mean | input | still | 22 | 0.7 | +0 (+0.3) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| conf_std | input | fast | 290 | 0.17 | +0 (-0.17) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| conf_std | input | slow | 207 | 0.171 | +0 (-0.171) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| conf_std | input | still | 22 | 0.17 | +0 (-0.17) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| immotile_frac | swimming | fast | 290 | 0 | +0 (+0) | 0.08 [0.019-0.16] | 0.92 [0.89-0.95] | 1.00 | 8.5% | 0.0% |
| immotile_frac | swimming | slow | 207 | 1 | +0 (+0) | 0.94 [0.899-0.96] | 0.28 [0.19-0.36] | -3.87 | 59.9% | 0.0% |
| immotile_frac | swimming | still | 22 | 1 | +0 (+0) | 0 [0-0] | nan  | 1.00 | 0.0% | 0.0% |
| net_displacement | swimming | fast | 290 | 16 | +0.457 (+0.403) | 3.88 [3.56-4.33] | 0.95 [0.94-0.96] | 0.88 | 7.7% | 0.0% |
| net_displacement | swimming | slow | 207 | 4.84 | +0.32 (+0.23) | 5.44 [4.75-6.25] | 0.14 [0.07-0.21] | 0.62 | 22.2% | 0.0% |
| net_displacement | swimming | still | 22 | 0 | +0.488 (+0) | 0.93 [0.897-0.964] | 0.00 [0.00-0.00] | 0.99 | 0.0% | 0.0% |
| path_length | swimming | fast | 290 | 16 | +0.373 (+0.34) | 2.95 [2.54-3.6] | 0.98 [0.97-0.98] | 0.95 | 7.0% | 0.0% |
| path_length | swimming | slow | 207 | 4.86 | +1.41 (+1.34) | 9.67 [8.45-11.3] | 0.03 [-0.02-0.08] | 0.34 | 34.8% | 0.0% |
| path_length | swimming | still | 22 | 0 | +0.842 (+0) | 1.06 [1.03-1.08] | 0.00 [0.00-0.00] | 0.99 | 0.0% | 0.0% |
| present_frac | input | fast | 290 | 0.98 | +0 (+0.02) | 0 [0-0] | 1.00 [1.00-1.00] | - | - | 0.0% |
| present_frac | input | slow | 207 | 0.98 | +0 (+0.02) | 0 [0-0] | 1.00 [1.00-1.00] | - | - | 0.0% |
| present_frac | input | still | 22 | 0.98 | +0 (+0.02) | 0 [0-0] | 1.00 [1.00-1.00] | - | - | 0.0% |
| radius_gyration | swimming | fast | 290 | 4.72 | +0.548 (+0.535) | 2.3 [2.01-2.65] | 0.85 [0.82-0.88] | 0.81 | 21.1% | 0.0% |
| radius_gyration | swimming | slow | 207 | 1.43 | +0.641 (+0.596) | 2.53 [2.22-2.71] | 0.06 [0.02-0.11] | 0.49 | 31.0% | 0.0% |
| radius_gyration | swimming | still | 22 | 8.06e-13 | +0.42 (-6.89e-13) | 0.457 [0.452-0.466] | 0.00 [-0.00-0.00] | 1.00 | 0.0% | 0.0% |
| speed_max | swimming | fast | 290 | 32.7 | +6.66 (+4.46) | 17.3 [15.6-18.8] | 0.82 [0.80-0.84] | 0.97 | 1.2% | 0.0% |
| speed_max | swimming | slow | 207 | 9.92 | +11.3 (+9.73) | 43.4 [35.1-49.4] | 0.00 [-0.02-0.02] | 0.73 | 26.8% | 0.0% |
| speed_max | swimming | still | 22 | 0 | +3.7 (+0) | 4.82 [4.59-4.95] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| speed_mean | swimming | fast | 290 | 32.7 | +0.815 (+0.694) | 6.02 [4.99-7.39] | 0.98 [0.97-0.98] | 0.99 | 0.0% | 0.0% |
| speed_mean | swimming | slow | 207 | 9.92 | +2.89 (+2.74) | 19.7 [17.2-23] | 0.03 [-0.02-0.07] | 0.84 | 17.5% | 0.0% |
| speed_mean | swimming | still | 22 | 0 | +1.72 (+0) | 2.17 [2.11-2.21] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| speed_median | swimming | fast | 290 | 32.7 | +0.746 (+0.602) | 6.2 [5.4-7.37] | 0.98 [0.97-0.98] | 0.99 | 0.0% | 0.0% |
| speed_median | swimming | slow | 207 | 9.92 | +2.5 (+2.34) | 18.9 [16.9-22.2] | 0.03 [-0.02-0.08] | 0.85 | 16.7% | 0.0% |
| speed_median | swimming | still | 22 | 0 | +1.65 (+0) | 2.14 [2.07-2.21] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| speed_p90 | swimming | fast | 290 | 32.7 | +4.56 (+3.76) | 13.5 [12.1-15.4] | 0.89 [0.87-0.90] | 0.98 | 0.6% | 0.0% |
| speed_p90 | swimming | slow | 207 | 9.92 | +8.71 (+8.03) | 36.7 [31.1-43.4] | 0.00 [-0.02-0.03] | 0.79 | 23.7% | 0.0% |
| speed_p90 | swimming | still | 22 | 0 | +2.81 (+0) | 3.5 [3.36-3.58] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| speed_std | swimming | fast | 290 | 3.25e-12 | +2.46 (+1.82) | 6.17 [5.51-7.44] | 0.00 [0.00-0.00] | 0.96 | 6.9% | 0.0% |
| speed_std | swimming | slow | 207 | 1.07e-05 | +4.09 (+3.77) | 13.1 [11.8-14.5] | 0.00 [-0.00-0.00] | 0.52 | 41.7% | 0.0% |
| speed_std | swimming | still | 22 | 0 | +0.811 (+0) | 1.05 [1.02-1.09] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| straightness | swimming | fast | 290 | 1 | -0.00342 (-0.00173) | 0.11 [0.0974-0.124] | 0.00 [-0.00-0.00] | 1.00 | 1.9% | 0.0% |
| straightness | swimming | slow | 207 | 0.997 | -0.276 (-0.281) | 0.747 [0.701-0.795] | -0.00 [-0.00--0.00] | 0.10 | 39.8% | 55.7% |
| straightness | swimming | still | 22 | - | | | | | | |
| turn_abs_mean | swimming | fast | 290 | 0.143 | +1.18 (+0.844) | 4.04 [3.58-4.32] | 0.00 [-0.00-0.00] | 0.97 | 4.5% | 0.0% |
| turn_abs_mean | swimming | slow | 207 | 0.516 | +7.81 (+8.24) | 24 [23-24.8] | -0.00 [-0.00-0.00] | -0.53 | 49.2% | 41.1% |
| turn_abs_mean | swimming | still | 22 | - | | | | | | |
| turn_abs_p90 | swimming | fast | 290 | 0.143 | +2.4 (+1.59) | 7.09 [6.53-8.15] | 0.00 [-0.00-0.00] | 0.97 | 3.4% | 0.0% |
| turn_abs_p90 | swimming | slow | 207 | 0.638 | +12.4 (+12.4) | 29.5 [29-29.8] | -0.00 [-0.00-0.00] | -2.41 | 55.6% | 41.1% |
| turn_abs_p90 | swimming | still | 22 | - | | | | | | |
| turn_n_valid | exact keypoints | fast | 290 | 50 | +0 (+0) | 1 [0-1] | 1.00 [0.99-1.00] | 1.00 | 0.3% | 0.0% |
| turn_n_valid | exact keypoints | slow | 207 | 4 | +0 (+0) | 4 [4-4.05] | 0.98 [0.97-0.99] | 1.00 | 1.7% | 0.0% |
| turn_n_valid | exact keypoints | still | 22 | 0 | +0 (+0) | 0 [0-0] | nan  | 1.00 | 0.0% | 0.0% |
| turn_std | swimming | fast | 290 | 0 | +1.6 (+1.13) | 4.83 [4.37-5.17] | 0.00 [-0.00-0.00] | 0.96 | 5.3% | 0.0% |
| turn_std | swimming | slow | 207 | 0.0804 | +5.25 (+4.84) | 23.6 [22-24.9] | -0.00 [-0.00-0.00] | 0.36 | 42.0% | 41.1% |
| turn_std | swimming | still | 22 | - | | | | | | |

## pose

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | CCC [5-95%] | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|
| body_displacement_per_len | swimming | fast | 290 | 0.414 | +0.00658 (+0.00104) | 0.0368 [0.0352-0.039] | 1.00 [1.00-1.00] | 0.99 | 0.0% | 0.0% |
| body_displacement_per_len | swimming | slow | 207 | 0.124 | +0.00265 (+0.000326) | 0.0334 [0.0316-0.0352] | 0.95 [0.94-0.95] | 0.94 | 0.2% | 0.0% |
| body_displacement_per_len | swimming | still | 22 | 0 | +0.02 (+0) | 0.0387 [0.0336-0.043] | 0.00 [0.00-0.00] | 0.95 | 1.9% | 0.0% |
| body_immotile_frac | swimming | fast | 290 | 0 | +0 (+0) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| body_immotile_frac | swimming | slow | 207 | 1 | +0 (+0) | 0.5 [0.46-0.54] | 0.74 [0.69-0.78] | -0.21 | 36.1% | 0.0% |
| body_immotile_frac | swimming | still | 22 | 1 | +0 (+0) | 0.08 [0.06-0.1] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| body_len_mean | simulator | fast | 290 | 40.9 | -0.4% (-0.3%) | 2.5% [2.2%-3.0%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| body_len_mean | simulator | slow | 207 | 40.7 | -0.4% (-0.3%) | 2.8% [2.3%-3.5%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| body_len_mean | simulator | still | 22 | 43.6 | -0.4% (-0.2%) | 6.2% [1.2%-11.7%] | 0.98 [0.96-1.00] | 1.00 | 0.0% | 0.0% |
| body_len_std | simulator | fast | 290 | 0 | +0.937 (+7.26e-14) | 1.09 [1.08-1.1] | 0.00 [0.00-0.00] | 0.89 | 100.0% | 0.0% |
| body_len_std | simulator | slow | 207 | 0 | +0.942 (+7.89e-14) | 1.09 [1.08-1.1] | 0.00 [0.00-0.00] | 0.97 | 99.8% | 0.0% |
| body_len_std | simulator | still | 22 | 0 | +0.95 (+5.33e-15) | 1.12 [1.09-1.15] | 0.00 [0.00-0.00] | 0.68 | 100.0% | 0.0% |
| body_net_displacement | swimming | fast | 290 | 16 | +0.144 (+1.26e-05) | 1.21 [1.19-1.24] | 1.00 [1.00-1.00] | 0.98 | 0.0% | 0.0% |
| body_net_displacement | swimming | slow | 207 | 4.84 | +0.0592 (+7.75e-05) | 1.15 [1.12-1.16] | 0.91 [0.89-0.92] | 0.87 | 0.6% | 0.0% |
| body_net_displacement | swimming | still | 22 | 0 | +0.812 (+0) | 1.38 [1.34-1.42] | 0.00 [0.00-0.00] | 0.86 | 20.2% | 0.0% |
| body_path_length | swimming | fast | 290 | 16 | +0.158 (-0.000146) | 1.96 [1.63-2.11] | 0.99 [0.99-0.99] | 0.99 | 0.0% | 0.0% |
| body_path_length | swimming | slow | 207 | 4.86 | +0.383 (-0.000754) | 0.867 [0.827-0.918] | 0.94 [0.93-0.94] | 0.98 | 0.0% | 0.0% |
| body_path_length | swimming | still | 22 | 0 | +2.15 (+0) | 2.78 [2.64-2.91] | 0.00 [0.00-0.00] | 0.87 | 99.0% | 0.0% |
| body_radius_gyration | swimming | fast | 290 | 4.72 | +0.0724 (+2.21e-06) | 0.618 [0.568-0.642] | 0.99 [0.99-0.99] | 0.99 | 0.0% | 0.0% |
| body_radius_gyration | swimming | slow | 207 | 1.43 | +0.148 (+1.79e-05) | 0.288 [0.282-0.293] | 0.91 [0.91-0.92] | 0.98 | 0.0% | 0.0% |
| body_radius_gyration | swimming | still | 22 | 8.06e-13 | +0.639 (-6.62e-13) | 0.729 [0.715-0.74] | -0.00 [-0.00-0.00] | 0.97 | 100.0% | 0.0% |
| body_rotation_speed | swimming | fast | 290 | 0.146 | +0.193 (+0.00114) | 0.394 [0.369-0.416] | 0.06 [0.03-0.08] | 0.99 | 0.0% | 0.0% |
| body_rotation_speed | swimming | slow | 207 | 0.516 | +0.146 (+0.0327) | 0.554 [0.505-0.596] | 0.25 [0.20-0.32] | 0.99 | 0.0% | 0.0% |
| body_rotation_speed | swimming | still | 22 | 0 | +0.273 (+8.67e-15) | 0.418 [0.368-0.485] | 0.00 [0.00-0.00] | 0.99 | 0.0% | 0.0% |
| body_speed_mean | swimming | fast | 290 | 32.7 | +0.361 (-0.000293) | 4 [3.29-4.34] | 0.99 [0.99-0.99] | 1.00 | 0.0% | 0.0% |
| body_speed_mean | swimming | slow | 207 | 9.92 | +0.792 (-0.00151) | 1.79 [1.69-1.88] | 0.93 [0.93-0.94] | 1.00 | 0.0% | 0.0% |
| body_speed_mean | swimming | still | 22 | 0 | +4.39 (+0) | 5.66 [5.42-5.98] | 0.00 [0.00-0.00] | 0.97 | 13.6% | 0.0% |
| body_speed_median | swimming | fast | 290 | 32.7 | +0.416 (-0.000296) | 3.77 [3.05-4.19] | 0.99 [0.99-0.99] | 1.00 | 0.0% | 0.0% |
| body_speed_median | swimming | slow | 207 | 9.92 | +0.758 (-0.00146) | 1.96 [1.87-2.04] | 0.93 [0.92-0.93] | 0.99 | 0.0% | 0.0% |
| body_speed_median | swimming | still | 22 | 0 | +4.22 (+0) | 5.51 [5.28-5.7] | 0.00 [0.00-0.00] | 0.96 | 26.6% | 0.0% |
| body_speed_p90 | swimming | fast | 290 | 32.7 | +4.32 (-0.000224) | 7.19 [6.86-7.5] | 0.96 [0.95-0.96] | 1.00 | 0.0% | 0.0% |
| body_speed_p90 | swimming | slow | 207 | 9.92 | +4.61 (-0.00081) | 6.49 [6.34-6.63] | 0.43 [0.40-0.45] | 0.99 | 0.0% | 0.0% |
| body_speed_p90 | swimming | still | 22 | 0 | +7.39 (+0) | 9.62 [9.17-9.92] | 0.00 [0.00-0.00] | 0.96 | 18.4% | 0.0% |
| body_straightness | swimming | fast | 290 | 1 | -0.0056 (+1.68e-05) | 0.0529 [0.0501-0.0567] | -0.00 [-0.00-0.00] | 1.00 | 0.2% | 0.0% |
| body_straightness | swimming | slow | 207 | 0.997 | -0.0211 (+0.000264) | 0.125 [0.11-0.154] | 0.00 [-0.00-0.01] | 0.99 | 0.0% | 91.6% |
| body_straightness | swimming | still | 22 | - | | | | | | |
| body_turn_abs_mean | swimming | fast | 290 | 0.143 | +1.27 (+1.42e-09) | 2.54 [2.37-2.67] | -0.00 [-0.01-0.00] | 0.98 | 0.4% | 0.0% |
| body_turn_abs_mean | swimming | slow | 207 | 0.516 | +3.52 (-0.000669) | 7.95 [6.95-8.77] | 0.00 [-0.00-0.01] | 0.94 | 5.8% | 77.2% |
| body_turn_abs_mean | swimming | still | 22 | - | | | | | | |
| body_turn_abs_p90 | swimming | fast | 290 | 0.143 | +2.58 (+0.00116) | 4.93 [4.64-5.2] | -0.00 [-0.00-0.00] | 0.99 | 0.0% | 0.0% |
| body_turn_abs_p90 | swimming | slow | 207 | 0.638 | +5.45 (-0.0381) | 9.98 [9.35-11.4] | 0.00 [-0.00-0.00] | 0.91 | 10.6% | 77.2% |
| body_turn_abs_p90 | swimming | still | 22 | - | | | | | | |
| body_turn_n_valid | exact keypoints | fast | 290 | 50 | +0 (+0) | 0 [0-3] | 0.95 [0.92-0.97] | 1.00 | 4.0% | 0.0% |
| body_turn_n_valid | exact keypoints | slow | 207 | 0 | +0 (+0) | 8 [6-12] | 0.39 [0.33-0.44] | 1.00 | 9.9% | 0.0% |
| body_turn_n_valid | exact keypoints | still | 22 | 0 | +0 (+0) | 0 [0-0] | nan  | 1.00 | 0.0% | 0.0% |
| body_turn_std | swimming | fast | 290 | 0 | +1.67 (+0.000869) | 3.1 [2.94-3.24] | -0.00 [-0.00-0.00] | 0.96 | 2.5% | 0.0% |
| body_turn_std | swimming | slow | 207 | 0.0804 | +2.44 (-0.0255) | 6.12 [5.19-6.7] | -0.00 [-0.00-0.00] | 0.95 | 1.7% | 77.2% |
| body_turn_std | swimming | still | 22 | - | | | | | | |
| flagellum_complete_frac | input | fast | 290 | 0.94 | +0 (+0.06) | 0 [0-0] | 1.00 [1.00-1.00] | - | - | 0.0% |
| flagellum_complete_frac | input | slow | 207 | 0.94 | +0 (+0.06) | 0 [0-0] | 1.00 [1.00-1.00] | - | - | 0.0% |
| flagellum_complete_frac | input | still | 22 | 0.94 | +0 (+0.06) | 0 [0-0] | 1.00 [1.00-1.00] | - | - | 0.0% |
| flagellum_len_cv | simulator | fast | 290 | 0 | +0.0327 (+0.00162) | 0.0712 [0.0645-0.0777] | 0.00 [0.00-0.00] | 0.90 | 18.6% | 0.0% |
| flagellum_len_cv | simulator | slow | 207 | 0 | +0.0661 (+0.00748) | 0.13 [0.12-0.14] | 0.00 [0.00-0.00] | 0.81 | 28.2% | 0.0% |
| flagellum_len_cv | simulator | still | 22 | 0 | +0.0873 (+1.4e-16) | 0.179 [0.139-0.194] | 0.00 [0.00-0.00] | -0.27 | 64.0% | 0.0% |
| flagellum_len_mean | simulator | fast | 290 | 54 | +0.1% (-0.3%) | 7.8% [6.5%-9.2%] | 0.99 [0.99-0.99] | 0.99 | 4.9% | 0.0% |
| flagellum_len_mean | simulator | slow | 207 | 53.7 | -1.0% (-1.6%) | 13.4% [11.8%-16.1%] | 0.98 [0.97-0.98] | 0.96 | 8.4% | 0.0% |
| flagellum_len_mean | simulator | still | 22 | 31.8 | +1.1% (-0.1%) | 10.1% [6.0%-11.6%] | 1.00 [1.00-1.00] | 0.99 | 0.0% | 0.0% |
| flagellum_len_std | simulator | fast | 290 | 0 | +1.54 (+0.0765) | 2.68 [2.36-2.99] | 0.00 [0.00-0.00] | 0.96 | 29.5% | 0.0% |
| flagellum_len_std | simulator | slow | 207 | 0 | +2.89 (+0.37) | 4.54 [4.31-4.92] | 0.00 [0.00-0.00] | 0.81 | 73.9% | 0.0% |
| flagellum_len_std | simulator | still | 22 | 0 | +3.24 (+3.55e-15) | 4.99 [4.52-5.26] | 0.00 [0.00-0.00] | -2.54 | 95.8% | 0.0% |
| kpt_conf_mean | input | fast | 290 | 0.65 | +0 (+0.35) | 1.11e-16 [1.11e-16-1.11e-16] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| kpt_conf_mean | input | slow | 207 | 0.65 | +0 (+0.35) | 1.11e-16 [1.11e-16-1.11e-16] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| kpt_conf_mean | input | still | 22 | 0.649 | +0 (+0.351) | 1.11e-16 [1.11e-16-1.11e-16] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_elongation | exact keypoints | fast | 290 | 12.1 | -0.182 (+0) | 3.17 [2.27-4.29] | 0.75 [0.60-0.94] | 0.99 | 7.4% | 0.0% |
| shape_elongation | exact keypoints | slow | 207 | 4.14 | -0.00395 (+0) | 0.365 [0.306-0.423] | 0.99 [0.99-0.99] | 1.00 | 0.1% | 0.0% |
| shape_elongation | exact keypoints | still | 22 | 7.29 | -0.015 (+0) | 5.27 [0.996-9.47] | 0.97 [0.95-0.98] | 1.00 | 10.3% | 0.0% |
| shape_extent_mean | exact keypoints | fast | 290 | 85.8 | -0.0% (+0.0%) | 0.8% [0.7%-0.8%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_extent_mean | exact keypoints | slow | 207 | 65.1 | +0.2% (+0.0%) | 1.1% [1.0%-1.2%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_extent_mean | exact keypoints | still | 22 | 57.9 | +0.1% (+0.0%) | 1.2% [0.9%-1.3%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_extent_std | exact keypoints | fast | 290 | 1.54 | +0.721 (+0) | 1.41 [1.36-1.47] | 0.77 [0.71-0.82] | 0.97 | 0.2% | 0.0% |
| shape_extent_std | exact keypoints | slow | 207 | 1.55 | +0.479 (+0) | 1.07 [1-1.14] | 0.88 [0.83-0.90] | 0.98 | 0.0% | 0.0% |
| shape_extent_std | exact keypoints | still | 22 | 3.55e-15 | +1.22 (+0) | 1.55 [1.47-1.64] | -0.00 [-0.00-0.00] | 0.96 | 41.8% | 0.0% |
| shape_pc1_mean | exact keypoints | fast | 290 | 85.7 | -0.0% (+0.0%) | 0.8% [0.7%-0.8%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_pc1_mean | exact keypoints | slow | 207 | 65.1 | +0.2% (+0.0%) | 1.1% [1.0%-1.2%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_pc1_mean | exact keypoints | still | 22 | 57.9 | +0.1% (+0.0%) | 1.2% [0.9%-1.3%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | fast | 290 | 7.97 | +2.8% (+0.0%) | 14.5% [12.2%-17.9%] | 1.00 [1.00-1.00] | 0.99 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | slow | 207 | 17.2 | +0.9% (+0.0%) | 6.2% [5.2%-7.0%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | still | 22 | 7.58 | +2.3% (+0.0%) | 23.7% [12.2%-49.1%] | 1.00 [0.99-1.00] | 0.99 | 0.0% | 0.0% |
| tip_angle_std | exact angle | fast | 290 | 0.0569 | +0.0171 (+2.74e-06) | 0.0368 [0.0341-0.0394] | 0.98 [0.97-0.98] | 0.99 | 0.1% | 0.0% |
| tip_angle_std | exact angle | slow | 207 | 0.0784 | +0.0259 (+6.33e-06) | 0.116 [0.0796-0.151] | 0.87 [0.84-0.97] | 0.99 | 2.2% | 0.0% |
| tip_angle_std | exact angle | still | 22 | 3.47e-18 | +0.0902 (+0) | 0.266 [0.155-0.286] | 0.00 [-0.00-0.00] | 0.76 | 33.0% | 0.0% |

## context

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | CCC [5-95%] | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|
| ctx_area_mean | exact outline | fast | 290 | 2.43e+03 | -0.0% (+0.0%) | 0.5% [0.4%-0.5%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_area_mean | exact outline | slow | 207 | 1.97e+03 | +0.0% (+0.0%) | 0.4% [0.4%-0.5%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_area_mean | exact outline | still | 22 | 1.52e+03 | +0.0% (+0.0%) | 0.0% [0.0%-0.0%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_area_std | exact outline | fast | 290 | 277 | +0.172 (+0) | 5.76 [5.21-6.29] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_area_std | exact outline | slow | 207 | 238 | +0.165 (+0) | 5.08 [4.64-5.7] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_area_std | exact outline | still | 22 | 1.71e-13 | +0 (+0) | 1.19e-12 [4.55e-13-2.58e-12] | 0.39 [0.20-0.54] | 1.00 | 0.0% | 0.0% |
| ctx_aspect_mean | exact outline | fast | 290 | 0.928 | +2.92e-05 (+0) | 0.0102 [0.00823-0.0132] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_aspect_mean | exact outline | slow | 207 | 0.979 | +4.34e-06 (+0) | 0.0109 [0.00988-0.0125] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_aspect_mean | exact outline | still | 22 | 0.806 | +0 (+0) | 4.44e-16 [2.22e-16-8.88e-16] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_aspect_std | exact outline | fast | 290 | 0.127 | +8.62e-05 (+0) | 0.00601 [0.0048-0.00707] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_aspect_std | exact outline | slow | 207 | 0.226 | +0.000148 (+0) | 0.00557 [0.00492-0.00646] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_aspect_std | exact outline | still | 22 | 3.47e-17 | +0 (+0) | 4.44e-16 [2.22e-16-1.01e-15] | 0.76 [0.26-0.89] | 1.00 | 0.0% | 0.0% |
| ctx_conf_mean | input | fast | 290 | 0.7 | +0 (+0.3) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_conf_mean | input | slow | 207 | 0.701 | +0 (+0.299) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_conf_mean | input | still | 22 | 0.7 | +0 (+0.3) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_conf_std | input | fast | 290 | 0.172 | +0 (-0.172) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_conf_std | input | slow | 207 | 0.172 | +0 (-0.172) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_conf_std | input | still | 22 | 0.171 | +0 (-0.171) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_immotile_frac | swimming | fast | 290 | 0 | +0 (+0) | 0.08 [0.02-0.19] | 0.92 [0.89-0.95] | 1.00 | 8.2% | 0.0% |
| ctx_immotile_frac | swimming | slow | 207 | 1 | +0 (+0) | 0.9 [0.856-0.94] | 0.29 [0.21-0.38] | -14.06 | 72.9% | 0.0% |
| ctx_immotile_frac | swimming | still | 22 | 1 | +0 (+0) | 0 [0-0] | nan  | 1.00 | 0.0% | 0.0% |
| ctx_net_displacement | swimming | fast | 290 | 32.4 | +0.609 (+0.502) | 5.02 [4.4-5.79] | 0.98 [0.98-0.98] | 0.99 | 0.0% | 0.0% |
| ctx_net_displacement | swimming | slow | 207 | 9.71 | +0.268 (+0.214) | 9.15 [8.14-10.3] | 0.20 [0.10-0.30] | 0.89 | 8.7% | 0.0% |
| ctx_net_displacement | swimming | still | 22 | 0 | +0.517 (+0) | 0.895 [0.875-0.934] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_path_length | swimming | fast | 290 | 32.4 | +0.76 (+0.68) | 5.9 [4.87-7.34] | 0.98 [0.97-0.98] | 0.99 | 0.4% | 0.0% |
| ctx_path_length | swimming | slow | 207 | 9.82 | +3.01 (+2.84) | 18.9 [15.7-21.9] | 0.03 [-0.02-0.09] | 0.74 | 23.1% | 0.0% |
| ctx_path_length | swimming | still | 22 | 0 | +1.7 (+0) | 2.01 [1.95-2.05] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_present_frac | input | fast | 290 | 0.97 | +0 (+0.03) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_present_frac | input | slow | 207 | 0.97 | +0 (+0.03) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_present_frac | input | still | 22 | 0.97 | +0 (+0.03) | 0 [0-0] | 1.00 [1.00-1.00] | - | - | 0.0% |
| ctx_radius_gyration | swimming | fast | 290 | 9.44 | +0.401 (+0.381) | 2.32 [2.01-2.76] | 0.96 [0.95-0.97] | 0.98 | 0.6% | 0.0% |
| ctx_radius_gyration | swimming | slow | 207 | 2.84 | +0.443 (+0.412) | 3.23 [2.86-3.6] | 0.14 [0.07-0.23] | 0.84 | 14.8% | 0.0% |
| ctx_radius_gyration | swimming | still | 22 | 1.83e-12 | +0.422 (-1.44e-12) | 0.449 [0.444-0.454] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_speed_max | swimming | fast | 290 | 32.7 | +7.57 (+4.62) | 18.7 [16.9-20.6] | 0.80 [0.77-0.82] | 0.96 | 2.5% | 0.0% |
| ctx_speed_max | swimming | slow | 207 | 9.92 | +13.9 (+12.6) | 47.5 [43.6-56.7] | -0.00 [-0.02-0.01] | 0.79 | 23.3% | 0.0% |
| ctx_speed_max | swimming | still | 22 | 0 | +4.11 (+0) | 4.98 [4.82-5.14] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_speed_mean | swimming | fast | 290 | 32.7 | +0.784 (+0.687) | 5.96 [5.02-7.47] | 0.98 [0.97-0.98] | 0.99 | 0.6% | 0.0% |
| ctx_speed_mean | swimming | slow | 207 | 9.92 | +3.04 (+2.86) | 19 [16.2-22.5] | 0.03 [-0.02-0.09] | 0.74 | 23.1% | 0.0% |
| ctx_speed_mean | swimming | still | 22 | 0 | +1.72 (+0) | 2.03 [1.97-2.07] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_speed_median | swimming | fast | 290 | 32.7 | +0.712 (+0.588) | 5.89 [5.06-7.02] | 0.98 [0.97-0.98] | 0.99 | 0.0% | 0.0% |
| ctx_speed_median | swimming | slow | 207 | 9.92 | +2.49 (+2.28) | 18 [15.2-21.7] | 0.03 [-0.02-0.09] | 0.79 | 19.5% | 0.0% |
| ctx_speed_median | swimming | still | 22 | 0 | +1.62 (+0) | 1.98 [1.91-2.05] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_speed_p90 | swimming | fast | 290 | 32.7 | +4.7 (+3.9) | 13.7 [12.2-15.5] | 0.89 [0.87-0.90] | 0.97 | 0.7% | 0.0% |
| ctx_speed_p90 | swimming | slow | 207 | 9.92 | +10.1 (+9.43) | 37 [31.3-45.6] | 0.00 [-0.02-0.02] | 0.69 | 27.2% | 0.0% |
| ctx_speed_p90 | swimming | still | 22 | 0 | +2.86 (+0) | 3.37 [3.26-3.48] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_speed_std | swimming | fast | 290 | 3.35e-12 | +2.5 (+1.89) | 6.3 [5.41-7.09] | 0.00 [0.00-0.00] | 0.95 | 9.1% | 0.0% |
| ctx_speed_std | swimming | slow | 207 | 1.26e-05 | +4.72 (+4.53) | 13.6 [12.1-15.5] | 0.00 [-0.00-0.00] | 0.61 | 38.5% | 0.0% |
| ctx_speed_std | swimming | still | 22 | 0 | +0.857 (+0) | 1.03 [1-1.05] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_straightness | swimming | fast | 290 | 0.999 | -0.00691 (-0.00361) | 0.0737 [0.0635-0.0827] | -0.00 [-0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_straightness | swimming | slow | 207 | 0.989 | -0.299 (-0.311) | 0.741 [0.689-0.777] | -0.00 [-0.01--0.00] | -0.68 | 53.1% | 55.1% |
| ctx_straightness | swimming | still | 22 | - | | | | | | |
| ctx_turn_abs_mean | swimming | fast | 290 | 0.143 | +1.18 (+0.856) | 4.02 [3.55-4.32] | 0.00 [-0.00-0.00] | 0.97 | 4.7% | 0.0% |
| ctx_turn_abs_mean | swimming | slow | 207 | 0.51 | +6.67 (+7.1) | 23.7 [22.2-24.6] | -0.00 [-0.00-0.00] | -1.25 | 51.7% | 32.8% |
| ctx_turn_abs_mean | swimming | still | 22 | - | | | | | | |
| ctx_turn_abs_p90 | swimming | fast | 290 | 0.143 | +2.51 (+1.6) | 7.08 [6.58-8.04] | 0.00 [-0.00-0.00] | 0.97 | 3.6% | 0.0% |
| ctx_turn_abs_p90 | swimming | slow | 207 | 0.655 | +11.5 (+11.7) | 29.4 [28.8-29.8] | -0.00 [-0.00-0.00] | -2.48 | 54.4% | 32.8% |
| ctx_turn_abs_p90 | swimming | still | 22 | - | | | | | | |
| ctx_turn_n_valid | exact keypoints | fast | 290 | 100 | +0 (+0) | 1 [0-2] | 1.00 [0.99-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_turn_n_valid | exact keypoints | slow | 207 | 12 | +0 (+0) | 6 [5-7] | 0.99 [0.98-0.99] | 1.00 | 0.9% | 0.0% |
| ctx_turn_n_valid | exact keypoints | still | 22 | 0 | +0 (+0) | 0 [0-0] | nan  | 1.00 | 0.0% | 0.0% |
| ctx_turn_std | swimming | fast | 290 | 0 | +1.61 (+1.14) | 4.83 [4.33-5.26] | 0.00 [-0.00-0.00] | 0.96 | 5.5% | 0.0% |
| ctx_turn_std | swimming | slow | 207 | 0.0946 | +5.35 (+5.28) | 23.3 [22-24.8] | -0.00 [-0.00--0.00] | 0.15 | 45.7% | 32.8% |
| ctx_turn_std | swimming | still | 22 | - | | | | | | |

## Per-frame rates against the swimming

| series | beat | frames | with a value | median abs true | median error | p90 abs | correlation |
|---|---|---|---|---|---|---|---|
| body_speed | fast | 106434 | 0.95 | 33.3 | 0.854 | 5.76 | 0.98 |
| body_speed | slow | 77074 | 0.95 | 9.88 | 0.824 | 5.37 | 0.67 |
| body_speed | still | 8800 | 0.95 | 0 | 4.11 | 7.57 | nan |
| body_rotation | fast | 106434 | 0.95 | 0.151 | -0.000432 | 0.696 | 0.38 |
| body_rotation | slow | 77074 | 0.95 | 0.456 | -0.00183 | 1.22 | 0.27 |
| body_rotation | still | 8800 | 0.95 | 0 | 0.00114 | 0.594 | nan |
| body_turn | fast | 106434 | 0.77 | 0.151 | -0.00692 | 3.27 | 0.09 |
| body_turn | slow | 77074 | 0.03 | 0.456 | -0.271 | 8.68 | 0.08 |
| body_turn | still | 8800 | 0.00 | 0 | nan | nan | nan |
| speed | fast | 106434 | 0.95 | 33.3 | 1.13 | 9.29 | 0.94 |
| speed | slow | 77074 | 0.95 | 9.88 | 2.59 | 23.3 | 0.07 |
| speed | still | 8800 | 0.95 | 0 | 1.62 | 2.93 | nan |
| turn | fast | 106434 | 0.77 | 0.151 | 0.0435 | 5.22 | 0.04 |
| turn | slow | 77074 | 0.25 | 0.456 | 0.149 | 28.9 | -0.00 |
| turn | still | 8800 | 0.00 | 0 | nan | nan | nan |

## Off in every run

Share of clips whose error exceeds the real within-behaviour sd, per run:

* real: 490 cells, real noise, 100 fps, 0.325 um/px
* iid: 490 cells, iid noise, 100 fps, 0.325 um/px
* fps50: 184 cells, real noise, 50 fps, 0.325 um/px
* fps200: 200 cells, real noise, 200 fps, 0.325 um/px
* px065: 195 cells, real noise, 100 fps, 0.65 um/px
* fast: 195 cells, real noise, 100 fps, 0.325 um/px, tip-to-base beats of 24 to 40 Hz
* turn: 195 cells, real noise, 100 fps, 0.325 um/px, turning up to 8 rad/s

| feature | beat | real | iid | fps50 | fps200 | px065 | fast | turn |
|---|---|---|---|---|---|---|---|---|
| area_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| area_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| area_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| area_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| area_std | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| area_std | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| aspect_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| aspect_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| aspect_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| aspect_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 5% |
| aspect_std | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| aspect_std | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_displacement_per_len | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_displacement_per_len | slow | 0% | 0% | 1% | 0% | 8% | 0% | 0% |
| body_displacement_per_len | still | 2% | 0% | 2% | 2% | 24% | 2% | 2% |
| body_immotile_frac | fast | 0% | 0% | 0% | 0% | 11% | 0% | 0% |
| body_immotile_frac | slow | 36% | 12% | 46% | 31% | 15% | 30% | 41% |
| body_immotile_frac | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_len_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_len_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_len_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_len_std | fast | 100% | 95% | 100% | 100% | 100% | 100% | 100% |
| body_len_std | slow | 100% | 0% | 100% | 100% | 100% | 99% | 100% |
| body_len_std | still | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| body_net_displacement | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_net_displacement | slow | 1% | 0% | 1% | 1% | 1% | 1% | 1% |
| body_net_displacement | still | 20% | 0% | 18% | 18% | 18% | 18% | 18% |
| body_path_length | fast | 0% | 0% | 12% | 0% | 0% | 0% | 0% |
| body_path_length | slow | 0% | 0% | 1% | 0% | 0% | 0% | 0% |
| body_path_length | still | 99% | 0% | 100% | 3% | 100% | 100% | 100% |
| body_radius_gyration | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_radius_gyration | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_radius_gyration | still | 100% | 0% | 100% | 100% | 100% | 100% | 100% |
| body_rotation_speed | fast | 0% | 0% | 0% | 0% | 3% | 0% | 0% |
| body_rotation_speed | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_rotation_speed | still | 0% | 0% | 0% | 0% | 18% | 0% | 0% |
| body_speed_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_speed_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_speed_mean | still | 14% | 0% | 34% | 3% | 9% | 9% | 9% |
| body_speed_median | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_speed_median | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_speed_median | still | 27% | 0% | 56% | 9% | 24% | 24% | 24% |
| body_speed_p90 | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_speed_p90 | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_speed_p90 | still | 18% | 0% | 38% | 6% | 16% | 16% | 16% |
| body_straightness | fast | 0% | 0% | 0% | 2% | 1% | 0% | 0% |
| body_straightness | slow | 0% | 0% | 0% | 1% | - | 0% | 0% |
| body_turn_abs_mean | fast | 0% | 0% | 1% | 0% | 6% | 1% | 0% |
| body_turn_abs_mean | slow | 6% | 0% | 3% | 5% | 100% | 0% | 8% |
| body_turn_abs_p90 | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_turn_abs_p90 | slow | 11% | 0% | 10% | 7% | 100% | 5% | 17% |
| body_turn_n_valid | fast | 4% | 1% | 4% | 2% | 13% | 4% | 3% |
| body_turn_n_valid | slow | 10% | 6% | 10% | 7% | 0% | 30% | 9% |
| body_turn_n_valid | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_turn_std | fast | 2% | 0% | 4% | 1% | 15% | 5% | 1% |
| body_turn_std | slow | 2% | 0% | 0% | 0% | 0% | 0% | 2% |
| conf_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| conf_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| conf_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| conf_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| conf_std | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| conf_std | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_area_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_area_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_area_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_area_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_area_std | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_area_std | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_aspect_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_aspect_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_aspect_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_aspect_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 1% |
| ctx_aspect_std | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_aspect_std | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_std | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_std | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_immotile_frac | fast | 8% | 8% | 10% | 5% | 15% | 6% | 13% |
| ctx_immotile_frac | slow | 73% | 73% | 76% | 68% | 55% | 61% | 64% |
| ctx_immotile_frac | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_net_displacement | fast | 0% | 0% | 2% | 0% | 0% | 0% | 49% |
| ctx_net_displacement | slow | 9% | 9% | 25% | 2% | 1% | 7% | 19% |
| ctx_net_displacement | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_path_length | fast | 0% | 0% | 12% | 0% | 0% | 0% | 75% |
| ctx_path_length | slow | 23% | 23% | 49% | 9% | 10% | 25% | 37% |
| ctx_path_length | still | 0% | 0% | 45% | 0% | 0% | 0% | 0% |
| ctx_present_frac | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_present_frac | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_radius_gyration | fast | 1% | 1% | 5% | 0% | 0% | 1% | 73% |
| ctx_radius_gyration | slow | 15% | 15% | 28% | 11% | 1% | 13% | 26% |
| ctx_radius_gyration | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_speed_max | fast | 3% | 3% | 22% | 1% | 0% | 1% | 78% |
| ctx_speed_max | slow | 23% | 23% | 39% | 19% | 6% | 21% | 36% |
| ctx_speed_max | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_speed_mean | fast | 1% | 1% | 7% | 1% | 0% | 0% | 75% |
| ctx_speed_mean | slow | 23% | 23% | 26% | 22% | 10% | 25% | 37% |
| ctx_speed_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_speed_median | fast | 0% | 0% | 3% | 0% | 0% | 0% | 75% |
| ctx_speed_median | slow | 20% | 20% | 22% | 21% | 8% | 24% | 32% |
| ctx_speed_median | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_speed_p90 | fast | 1% | 1% | 8% | 0% | 0% | 0% | 77% |
| ctx_speed_p90 | slow | 27% | 27% | 36% | 23% | 11% | 26% | 40% |
| ctx_speed_p90 | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_speed_std | fast | 9% | 9% | 36% | 7% | 0% | 5% | 71% |
| ctx_speed_std | slow | 39% | 39% | 53% | 30% | 14% | 47% | 46% |
| ctx_speed_std | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_straightness | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_straightness | slow | 53% | 53% | 53% | 54% | 96% | 54% | 37% |
| ctx_turn_abs_mean | fast | 5% | 5% | 6% | 4% | 4% | 3% | 1% |
| ctx_turn_abs_mean | slow | 52% | 52% | 56% | 62% | 59% | 59% | 48% |
| ctx_turn_abs_p90 | fast | 4% | 4% | 6% | 3% | 2% | 2% | 4% |
| ctx_turn_abs_p90 | slow | 54% | 54% | 61% | 62% | 59% | 58% | 55% |
| ctx_turn_n_valid | fast | 0% | 0% | 0% | 0% | 2% | 1% | 0% |
| ctx_turn_n_valid | slow | 1% | 1% | 1% | 1% | 0% | 0% | 0% |
| ctx_turn_n_valid | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_turn_std | fast | 6% | 6% | 14% | 5% | 4% | 3% | 6% |
| ctx_turn_std | slow | 46% | 46% | 56% | 50% | 47% | 56% | 44% |
| flagellum_len_cv | fast | 19% | 6% | 22% | 21% | 60% | 22% | 23% |
| flagellum_len_cv | slow | 28% | 3% | 25% | 29% | 64% | 24% | 26% |
| flagellum_len_cv | still | 64% | 31% | 71% | 71% | 88% | 71% | 71% |
| flagellum_len_mean | fast | 5% | 5% | 8% | 7% | 0% | 8% | 8% |
| flagellum_len_mean | slow | 8% | 9% | 8% | 8% | 0% | 5% | 8% |
| flagellum_len_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| flagellum_len_std | fast | 30% | 13% | 32% | 33% | 30% | 31% | 33% |
| flagellum_len_std | slow | 74% | 19% | 76% | 76% | 70% | 71% | 76% |
| flagellum_len_std | still | 96% | 68% | 92% | 92% | 94% | 92% | 92% |
| immotile_frac | fast | 9% | 9% | 10% | 5% | 15% | 7% | 14% |
| immotile_frac | slow | 60% | 60% | 60% | 59% | 46% | 46% | 55% |
| immotile_frac | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| inst_amp_asym | fast | 10% | 9% | 11% | 11% | 12% | 8% | 9% |
| inst_amp_asym | fast, resolvable | 3% | 2% | 7% | 4% | 7% | 1% | 3% |
| inst_amp_asym | slow | 14% | 13% | 15% | 18% | 21% | 8% | 16% |
| inst_amp_asym | slow, resolvable | 4% | 3% | 5% | 9% | 11% | 9% | 5% |
| inst_amp_asym | still | 45% | 0% | 48% | 48% | 51% | 48% | 48% |
| inst_amp_mean | fast | 9% | 9% | 49% | 11% | 15% | 12% | 12% |
| inst_amp_mean | fast, resolvable | 0% | 0% | 40% | 0% | 3% | 1% | 0% |
| inst_amp_mean | slow | 28% | 25% | 25% | 31% | 35% | 28% | 28% |
| inst_amp_mean | slow, resolvable | 5% | 4% | 6% | 12% | 16% | 16% | 7% |
| inst_amp_mean | still | 49% | 37% | 48% | 48% | 88% | 48% | 48% |
| inst_amp_para | fast | 31% | 32% | 59% | 30% | 44% | 35% | 31% |
| inst_amp_para | fast, resolvable | 20% | 21% | 52% | 18% | 34% | 24% | 20% |
| inst_amp_para | slow | 16% | 15% | 16% | 19% | 26% | 33% | 16% |
| inst_amp_para | slow, resolvable | 7% | 6% | 7% | 6% | 19% | 20% | 7% |
| inst_amp_para | still | 16% | 0% | 10% | 11% | 26% | 12% | 12% |
| inst_angle_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| inst_angle_mean | fast, resolvable | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| inst_angle_mean | slow | 0% | 0% | 0% | 0% | 0% | 2% | 0% |
| inst_angle_mean | slow, resolvable | 0% | 0% | 0% | 0% | 0% | 3% | 0% |
| inst_angle_mean | still | 0% | 0% | 0% | 0% | 6% | 0% | 0% |
| inst_angle_sd | fast | 0% | 0% | 0% | 0% | 7% | 1% | 0% |
| inst_angle_sd | fast, resolvable | 0% | 0% | 0% | 0% | 8% | 0% | 0% |
| inst_angle_sd | slow | 3% | 2% | 3% | 2% | 15% | 8% | 2% |
| inst_angle_sd | slow, resolvable | 2% | 2% | 2% | 3% | 16% | 9% | 2% |
| inst_angle_sd | still | 56% | 20% | 56% | 56% | 80% | 56% | 56% |
| inst_curvature_mean | fast | 26% | 29% | 33% | 30% | 61% | 30% | 32% |
| inst_curvature_mean | fast, resolvable | 16% | 20% | 22% | 19% | 55% | 21% | 21% |
| inst_curvature_mean | slow | 34% | 37% | 29% | 31% | 55% | 33% | 31% |
| inst_curvature_mean | slow, resolvable | 10% | 16% | 6% | 6% | 38% | 4% | 6% |
| inst_curvature_mean | still | 12% | 18% | 21% | 21% | 50% | 21% | 21% |
| inst_freq_hz | fast | 1% | 0% | 13% | 0% | 1% | 1% | 0% |
| inst_freq_hz | fast, resolvable | 1% | 0% | 12% | 0% | 0% | 1% | 1% |
| inst_freq_hz | slow | 9% | 18% | 9% | 13% | 16% | 9% | 9% |
| inst_freq_hz | slow, resolvable | 6% | 10% | 4% | 4% | 12% | 8% | 7% |
| inst_freq_sd_hz | fast | 1% | 3% | 21% | 1% | 7% | 2% | 1% |
| inst_freq_sd_hz | fast, resolvable | 1% | 4% | 22% | 2% | 8% | 2% | 1% |
| inst_freq_sd_hz | slow | 15% | 17% | 12% | 15% | 27% | 17% | 14% |
| inst_freq_sd_hz | slow, resolvable | 10% | 10% | 8% | 7% | 19% | 9% | 9% |
| inst_phase_asym | fast | 11% | 11% | 30% | 12% | 13% | 12% | 12% |
| inst_phase_asym | fast, resolvable | 1% | 1% | 18% | 1% | 2% | 1% | 1% |
| inst_phase_asym | slow | 39% | 38% | 35% | 36% | 44% | 42% | 37% |
| inst_phase_asym | slow, resolvable | 14% | 12% | 10% | 14% | 23% | 15% | 15% |
| inst_phase_para | fast | 24% | 25% | 29% | 27% | 23% | 20% | 21% |
| inst_phase_para | fast, resolvable | 24% | 24% | 28% | 28% | 22% | 19% | 20% |
| inst_phase_para | slow | 22% | 21% | 18% | 24% | 27% | 30% | 23% |
| inst_phase_para | slow, resolvable | 14% | 11% | 10% | 16% | 22% | 21% | 17% |
| inst_phase_slope | fast | 11% | 11% | 28% | 11% | 18% | 12% | 11% |
| inst_phase_slope | fast, resolvable | 2% | 1% | 17% | 2% | 7% | 1% | 2% |
| inst_phase_slope | slow | 35% | 34% | 30% | 32% | 50% | 32% | 32% |
| inst_phase_slope | slow, resolvable | 12% | 12% | 10% | 14% | 34% | 15% | 15% |
| inst_wavelength_px | fast | 1% | 1% | 5% | 3% | 2% | 1% | 3% |
| inst_wavelength_px | fast, resolvable | 2% | 1% | 5% | 4% | 2% | 1% | 3% |
| inst_wavelength_px | slow | 11% | 6% | 8% | 9% | 9% | 13% | 9% |
| inst_wavelength_px | slow, resolvable | 2% | 1% | 2% | 2% | 2% | 3% | 3% |
| kpt_conf_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| kpt_conf_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| kpt_conf_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| net_displacement | fast | 8% | 8% | 14% | 6% | 1% | 10% | 79% |
| net_displacement | slow | 22% | 22% | 38% | 14% | 8% | 18% | 33% |
| net_displacement | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| path_length | fast | 7% | 7% | 21% | 0% | 0% | 4% | 82% |
| path_length | slow | 35% | 35% | 53% | 18% | 20% | 40% | 48% |
| path_length | still | 0% | 0% | 100% | 0% | 0% | 0% | 0% |
| radius_gyration | fast | 21% | 21% | 17% | 34% | 7% | 30% | 85% |
| radius_gyration | slow | 31% | 31% | 35% | 34% | 13% | 36% | 41% |
| radius_gyration | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_elongation | fast | 7% | 7% | 11% | 9% | 22% | 8% | 10% |
| shape_elongation | slow | 0% | 0% | 0% | 0% | 1% | 0% | 0% |
| shape_elongation | still | 10% | 9% | 17% | 17% | 25% | 17% | 17% |
| shape_extent_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_extent_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_extent_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_extent_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_extent_std | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_extent_std | still | 42% | 3% | 37% | 37% | 33% | 37% | 37% |
| shape_pc1_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_pc1_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_pc1_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_pc2_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_pc2_mean | slow | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_pc2_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| speed_max | fast | 1% | 1% | 16% | 0% | 0% | 0% | 77% |
| speed_max | slow | 27% | 27% | 42% | 22% | 12% | 28% | 40% |
| speed_max | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| speed_mean | fast | 0% | 0% | 3% | 0% | 0% | 0% | 75% |
| speed_mean | slow | 17% | 17% | 21% | 18% | 6% | 20% | 28% |
| speed_mean | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| speed_median | fast | 0% | 0% | 2% | 0% | 0% | 0% | 74% |
| speed_median | slow | 17% | 17% | 20% | 17% | 6% | 20% | 26% |
| speed_median | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| speed_p90 | fast | 1% | 1% | 8% | 0% | 0% | 0% | 77% |
| speed_p90 | slow | 24% | 24% | 29% | 20% | 9% | 22% | 35% |
| speed_p90 | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| speed_std | fast | 7% | 7% | 31% | 5% | 0% | 3% | 63% |
| speed_std | slow | 42% | 42% | 57% | 37% | 19% | 54% | 49% |
| speed_std | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| straightness | fast | 2% | 2% | 0% | 5% | 2% | 2% | 2% |
| straightness | slow | 40% | 40% | 44% | 34% | 74% | 43% | 28% |
| tip_angle_std | fast | 0% | 0% | 0% | 0% | 3% | 0% | 0% |
| tip_angle_std | slow | 2% | 1% | 2% | 2% | 11% | 0% | 2% |
| tip_angle_std | still | 33% | 13% | 50% | 50% | 83% | 50% | 50% |
| turn_abs_mean | fast | 4% | 4% | 6% | 3% | 3% | 2% | 2% |
| turn_abs_mean | slow | 49% | 49% | 53% | 57% | 62% | 54% | 41% |
| turn_abs_p90 | fast | 3% | 3% | 6% | 3% | 2% | 2% | 4% |
| turn_abs_p90 | slow | 56% | 56% | 61% | 63% | 66% | 59% | 52% |
| turn_n_valid | fast | 0% | 0% | 0% | 1% | 3% | 1% | 0% |
| turn_n_valid | slow | 2% | 2% | 1% | 1% | 0% | 3% | 1% |
| turn_n_valid | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| turn_std | fast | 5% | 5% | 13% | 4% | 3% | 3% | 5% |
| turn_std | slow | 42% | 42% | 53% | 45% | 48% | 53% | 39% |
| wave_amp_asym | fast | 47% | 41% | 42% | 45% | 50% | 49% | 46% |
| wave_amp_asym | fast, resolvable | 42% | 36% | 36% | 40% | 46% | 45% | 40% |
| wave_amp_asym | slow | 42% | 37% | 36% | 48% | 51% | 37% | 43% |
| wave_amp_asym | slow, resolvable | 32% | 25% | 28% | 32% | 48% | 44% | 35% |
| wave_amp_asym | still | 56% | 27% | 50% | 50% | 43% | 50% | 50% |
| wave_amp_integral | fast | 44% | 44% | 35% | 38% | 33% | 47% | 45% |
| wave_amp_integral | fast, resolvable | 35% | 35% | 23% | 26% | 21% | 38% | 34% |
| wave_amp_integral | slow | 35% | 37% | 29% | 40% | 23% | 34% | 39% |
| wave_amp_integral | slow, resolvable | 16% | 16% | 11% | 14% | 8% | 19% | 20% |
| wave_amp_integral | still | 29% | 1% | 37% | 37% | 11% | 37% | 37% |
| wave_amp_mean | fast | 38% | 34% | 33% | 31% | 51% | 47% | 38% |
| wave_amp_mean | fast, resolvable | 28% | 24% | 21% | 20% | 43% | 40% | 27% |
| wave_amp_mean | slow | 21% | 20% | 17% | 27% | 25% | 13% | 20% |
| wave_amp_mean | slow, resolvable | 5% | 3% | 4% | 8% | 10% | 10% | 6% |
| wave_amp_mean | still | 17% | 3% | 27% | 27% | 27% | 27% | 27% |
| wave_amp_para | fast | 90% | 90% | 83% | 87% | 87% | 89% | 86% |
| wave_amp_para | fast, resolvable | 89% | 89% | 80% | 85% | 86% | 87% | 84% |
| wave_amp_para | slow | 38% | 31% | 39% | 39% | 48% | 39% | 37% |
| wave_amp_para | slow, resolvable | 35% | 27% | 33% | 32% | 43% | 28% | 30% |
| wave_amp_para | still | 55% | 37% | 42% | 42% | 50% | 42% | 42% |
| wave_angular_amp | fast | 19% | 19% | 19% | 20% | 27% | 17% | 18% |
| wave_angular_amp | fast, resolvable | 8% | 8% | 7% | 9% | 17% | 6% | 7% |
| wave_angular_amp | slow | 21% | 21% | 22% | 24% | 29% | 17% | 22% |
| wave_angular_amp | slow, resolvable | 13% | 12% | 18% | 17% | 24% | 19% | 15% |
| wave_angular_amp | still | 53% | 58% | 47% | 47% | 50% | 47% | 47% |
| wave_disp_amp_max | fast | 9% | 4% | 9% | 9% | 8% | 13% | 9% |
| wave_disp_amp_max | fast, resolvable | 9% | 4% | 10% | 10% | 8% | 13% | 9% |
| wave_disp_amp_max | slow | 1% | 0% | 0% | 1% | 0% | 0% | 0% |
| wave_disp_amp_max | slow, resolvable | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| wave_disp_amp_max | still | 12% | 2% | 12% | 12% | 13% | 12% | 12% |
| wave_disp_amp_mean | fast | 19% | 12% | 16% | 20% | 10% | 24% | 17% |
| wave_disp_amp_mean | fast, resolvable | 20% | 13% | 19% | 23% | 11% | 25% | 18% |
| wave_disp_amp_mean | slow | 1% | 1% | 1% | 1% | 0% | 0% | 1% |
| wave_disp_amp_mean | slow, resolvable | 1% | 0% | 2% | 2% | 1% | 0% | 1% |
| wave_disp_amp_mean | still | 4% | 0% | 2% | 2% | 2% | 2% | 2% |
| wave_disp_amp_tip | fast | 20% | 11% | 14% | 19% | 12% | 24% | 17% |
| wave_disp_amp_tip | fast, resolvable | 20% | 11% | 17% | 21% | 13% | 25% | 19% |
| wave_disp_amp_tip | slow | 0% | 1% | 0% | 0% | 0% | 0% | 0% |
| wave_disp_amp_tip | slow, resolvable | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| wave_disp_amp_tip | still | 10% | 1% | 8% | 8% | 10% | 8% | 8% |
| wave_fit_error | fast | 12% | 8% | 47% | 9% | 34% | 26% | 16% |
| wave_fit_error | fast, resolvable | 12% | 7% | 50% | 9% | 36% | 26% | 13% |
| wave_fit_error | slow | 11% | 9% | 12% | 4% | 9% | 8% | 9% |
| wave_fit_error | slow, resolvable | 11% | 9% | 12% | 2% | 9% | 10% | 8% |
| wave_fit_error | still | 34% | 32% | 28% | 32% | 58% | 32% | 32% |
| wave_flow | fast | 17% | 23% | 38% | 36% | 36% | 17% | 19% |
| wave_flow | fast, resolvable | 5% | 12% | 27% | 26% | 26% | 5% | 7% |
| wave_flow | slow | 68% | 74% | 52% | 76% | 85% | 71% | 63% |
| wave_flow | slow, resolvable | 52% | 61% | 35% | 66% | 76% | 56% | 45% |
| wave_flow_coherence | fast | 12% | 20% | 34% | 33% | 32% | 13% | 15% |
| wave_flow_coherence | fast, resolvable | 5% | 13% | 27% | 25% | 23% | 5% | 6% |
| wave_flow_coherence | slow | 76% | 83% | 56% | 78% | 89% | 82% | 71% |
| wave_flow_coherence | slow, resolvable | 64% | 72% | 41% | 76% | 84% | 72% | 56% |
| wave_freq_central_hz | fast | 4% | 0% | 12% | 2% | 15% | 10% | 5% |
| wave_freq_central_hz | fast, resolvable | 3% | 0% | 11% | 2% | 12% | 7% | 4% |
| wave_freq_central_hz | slow | 17% | 11% | 10% | 38% | 31% | 9% | 15% |
| wave_freq_central_hz | slow, resolvable | 13% | 5% | 7% | 29% | 23% | 6% | 11% |
| wave_freq_distal_hz | fast | 5% | 0% | 18% | 2% | 15% | 13% | 4% |
| wave_freq_distal_hz | fast, resolvable | 4% | 0% | 15% | 2% | 11% | 10% | 3% |
| wave_freq_distal_hz | slow | 20% | 13% | 13% | 39% | 32% | 9% | 16% |
| wave_freq_distal_hz | slow, resolvable | 14% | 5% | 10% | 31% | 22% | 9% | 11% |
| wave_freq_dominance | fast | 45% | 42% | 94% | 38% | 56% | 69% | 49% |
| wave_freq_dominance | fast, resolvable | 42% | 39% | 94% | 32% | 59% | 68% | 45% |
| wave_freq_dominance | slow | 24% | 7% | 49% | 20% | 37% | 21% | 24% |
| wave_freq_dominance | slow, resolvable | 28% | 5% | 46% | 22% | 39% | 27% | 30% |
| wave_freq_dominance | still | 59% | 1% | 33% | 56% | 83% | 56% | 56% |
| wave_freq_drift_hz | fast | 11% | 5% | 15% | 21% | 36% | 10% | 11% |
| wave_freq_drift_hz | fast, resolvable | 10% | 4% | 14% | 21% | 32% | 11% | 9% |
| wave_freq_drift_hz | slow | 29% | 19% | 24% | 36% | 32% | 48% | 30% |
| wave_freq_drift_hz | slow, resolvable | 21% | 10% | 18% | 26% | 32% | 21% | 22% |
| wave_freq_hz | fast | 4% | 0% | 15% | 2% | 15% | 11% | 4% |
| wave_freq_hz | fast, resolvable | 3% | 0% | 13% | 1% | 13% | 8% | 3% |
| wave_freq_hz | slow | 16% | 10% | 12% | 38% | 27% | 6% | 15% |
| wave_freq_hz | slow, resolvable | 11% | 4% | 8% | 29% | 19% | 6% | 11% |
| wave_freq_proximal_hz | fast | 4% | 0% | 16% | 3% | 20% | 12% | 5% |
| wave_freq_proximal_hz | fast, resolvable | 4% | 0% | 13% | 2% | 17% | 9% | 4% |
| wave_freq_proximal_hz | slow | 19% | 13% | 18% | 43% | 31% | 12% | 17% |
| wave_freq_proximal_hz | slow, resolvable | 15% | 8% | 15% | 37% | 25% | 7% | 13% |
| wave_freq_track_sd_hz | fast | 9% | 4% | 11% | 6% | 19% | 13% | 13% |
| wave_freq_track_sd_hz | fast, resolvable | 8% | 3% | 9% | 5% | 14% | 11% | 12% |
| wave_freq_track_sd_hz | slow | 13% | 18% | 3% | 19% | 16% | 55% | 15% |
| wave_freq_track_sd_hz | slow, resolvable | 7% | 8% | 2% | 0% | 13% | 55% | 11% |
| wave_interp_frac | fast | 25% | 6% | 29% | 24% | 71% | 28% | 28% |
| wave_interp_frac | fast, resolvable | 25% | 6% | 28% | 23% | 68% | 26% | 27% |
| wave_interp_frac | slow | 55% | 30% | 63% | 55% | 81% | 61% | 56% |
| wave_interp_frac | slow, resolvable | 58% | 34% | 61% | 58% | 79% | 73% | 56% |
| wave_interp_frac | still | 74% | 48% | 76% | 76% | 84% | 76% | 76% |
| wave_length_px | fast | 2% | 2% | 1% | 2% | 0% | 2% | 3% |
| wave_length_px | fast, resolvable | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| wave_length_px | slow | 10% | 14% | 12% | 9% | 2% | 5% | 11% |
| wave_length_px | slow, resolvable | 1% | 3% | 2% | 3% | 0% | 8% | 2% |
| wave_length_px | still | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| wave_phase_asym | fast | 20% | 18% | 36% | 19% | 33% | 20% | 20% |
| wave_phase_asym | fast, resolvable | 8% | 7% | 26% | 8% | 20% | 10% | 9% |
| wave_phase_asym | slow | 53% | 47% | 53% | 50% | 69% | 52% | 49% |
| wave_phase_asym | slow, resolvable | 32% | 22% | 33% | 26% | 56% | 34% | 29% |
| wave_phase_cycles | fast | 54% | 54% | 57% | 51% | 68% | 50% | 51% |
| wave_phase_cycles | fast, resolvable | 48% | 47% | 48% | 44% | 62% | 44% | 43% |
| wave_phase_cycles | slow | 84% | 84% | 88% | 86% | 96% | 83% | 87% |
| wave_phase_cycles | slow, resolvable | 77% | 78% | 83% | 82% | 94% | 74% | 83% |
| wave_phase_para | fast | 33% | 35% | 32% | 31% | 30% | 32% | 30% |
| wave_phase_para | fast, resolvable | 30% | 34% | 30% | 28% | 28% | 32% | 28% |
| wave_phase_para | slow | 42% | 44% | 49% | 44% | 48% | 45% | 45% |
| wave_phase_para | slow, resolvable | 39% | 39% | 46% | 48% | 55% | 42% | 41% |
| wave_phase_rsq | fast | 10% | 11% | 24% | 9% | 26% | 9% | 10% |
| wave_phase_rsq | fast, resolvable | 7% | 7% | 22% | 9% | 21% | 6% | 9% |
| wave_phase_rsq | slow | 20% | 18% | 18% | 22% | 33% | 20% | 19% |
| wave_phase_rsq | slow, resolvable | 10% | 5% | 7% | 8% | 21% | 10% | 9% |
| wave_phase_slope | fast | 17% | 14% | 34% | 16% | 59% | 17% | 17% |
| wave_phase_slope | fast, resolvable | 6% | 4% | 24% | 6% | 52% | 7% | 7% |
| wave_phase_slope | slow | 49% | 40% | 43% | 48% | 77% | 47% | 45% |
| wave_phase_slope | slow, resolvable | 30% | 18% | 26% | 24% | 68% | 32% | 28% |
| wave_resolvable_hz | fast | 9% | 0% | 3% | 21% | 36% | 10% | 13% |
| wave_resolvable_hz | fast, resolvable | 10% | 0% | 3% | 23% | 41% | 11% | 15% |
| wave_resolvable_hz | slow | 42% | 4% | 14% | 59% | 68% | 48% | 40% |
| wave_resolvable_hz | slow, resolvable | 47% | 3% | 16% | 59% | 63% | 58% | 46% |
| wave_resolvable_hz | still | 52% | 1% | 26% | 62% | 70% | 48% | 48% |
| wave_speed_px_s | fast | 44% | 43% | 55% | 47% | 51% | 56% | 47% |
| wave_speed_px_s | fast, resolvable | 39% | 39% | 52% | 45% | 48% | 54% | 45% |
| wave_speed_px_s | slow | 22% | 15% | 14% | 26% | 28% | 15% | 19% |
| wave_speed_px_s | slow, resolvable | 11% | 3% | 7% | 10% | 17% | 10% | 9% |
| wave_static_asym | fast | 0% | 0% | 0% | 0% | 1% | 0% | 0% |
| wave_static_asym | fast, resolvable | 0% | 0% | 0% | 0% | 1% | 0% | 0% |
| wave_static_asym | slow | 6% | 5% | 2% | 7% | 8% | 6% | 3% |
| wave_static_asym | slow, resolvable | 4% | 3% | 1% | 8% | 9% | 9% | 1% |
| wave_static_asym | still | 4% | 36% | 6% | 6% | 17% | 6% | 6% |
| wave_static_mean | fast | 0% | 0% | 0% | 0% | 1% | 0% | 0% |
| wave_static_mean | fast, resolvable | 0% | 0% | 0% | 0% | 1% | 0% | 0% |
| wave_static_mean | slow | 0% | 1% | 0% | 1% | 1% | 0% | 0% |
| wave_static_mean | slow, resolvable | 0% | 0% | 0% | 0% | 1% | 0% | 0% |
| wave_static_mean | still | 1% | 4% | 2% | 2% | 9% | 2% | 2% |
| wave_static_para | fast | 1% | 0% | 1% | 1% | 3% | 1% | 1% |
| wave_static_para | fast, resolvable | 1% | 0% | 1% | 1% | 3% | 1% | 1% |
| wave_static_para | slow | 18% | 13% | 13% | 27% | 33% | 16% | 19% |
| wave_static_para | slow, resolvable | 14% | 9% | 9% | 25% | 32% | 19% | 13% |
| wave_static_para | still | 23% | 36% | 15% | 15% | 35% | 15% | 15% |
| wave_wavelength_px | fast | 16% | 14% | 26% | 21% | 25% | 20% | 21% |
| wave_wavelength_px | fast, resolvable | 16% | 14% | 26% | 22% | 24% | 18% | 21% |
| wave_wavelength_px | slow | 19% | 13% | 16% | 17% | 20% | 20% | 19% |
| wave_wavelength_px | slow, resolvable | 7% | 1% | 7% | 4% | 13% | 10% | 7% |
| wave_wavelength_ratio | fast | 18% | 18% | 26% | 22% | 39% | 24% | 24% |
| wave_wavelength_ratio | fast, resolvable | 19% | 19% | 27% | 24% | 39% | 23% | 25% |
| wave_wavelength_ratio | slow | 13% | 10% | 13% | 13% | 20% | 13% | 13% |
| wave_wavelength_ratio | slow, resolvable | 8% | 2% | 7% | 5% | 14% | 10% | 6% |
| wave_window_frames | fast | 21% | 2% | 28% | 25% | 61% | 21% | 24% |
| wave_window_frames | fast, resolvable | 24% | 2% | 28% | 27% | 66% | 23% | 27% |
| wave_window_frames | slow | 72% | 25% | 69% | 75% | 81% | 83% | 74% |
| wave_window_frames | slow, resolvable | 71% | 25% | 72% | 71% | 76% | 90% | 73% |
| wave_window_frames | still | 69% | 20% | 71% | 71% | 85% | 71% | 71% |
| wave_xy_fit_error | fast | 5% | 3% | 17% | 7% | 19% | 11% | 10% |
| wave_xy_fit_error | fast, resolvable | 6% | 3% | 20% | 5% | 22% | 12% | 10% |
| wave_xy_fit_error | slow | 9% | 5% | 8% | 7% | 10% | 10% | 6% |
| wave_xy_fit_error | slow, resolvable | 8% | 5% | 9% | 4% | 11% | 15% | 4% |
| wave_xy_fit_error | still | 30% | 16% | 38% | 40% | 45% | 40% | 40% |
