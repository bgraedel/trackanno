# Accuracy of every clip feature

10574 clips of 0.5 s from 490 cells, real noise, 100 fps, 0.325 um/px. Measured with jitter and dropouts unless marked; clean = noise-free keypoints; line = a centerline track. Bias: median error (rel = measured / true - 1). p90: 90th percentile of the absolute error, with its 5-95% interval over resampled cells. CCC: Lin's concordance with the truth over the clips of that beat type. R: share of the real within-behaviour spread not taken up by the error (1 - (error sd / real sd)^2, both robust, so rare gross errors do not show). Off: share of clips whose error exceeds the real within-behaviour sd. Both put the error in the real clips' units first, and judge a wave_* column by the real spread of its inst_* counterpart where there is one. Resolvable: at least 2.5 beat cycles in the spectral window and a wavelength of at least 2.5 keypoint spacings.

## beat

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | CCC [5-95%] | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|
| inst_amp_asym | exact angle | fast | 290 | 0.13 | -0.0282 (-0.0126) | 0.159 [0.136-0.185] | 0.60 [0.50-0.67] | 0.95 | 10.1% | 0.0% |
| inst_amp_asym | exact angle | fast, resolvable | 249 | 0.122 | -0.0226 (-0.00828) | 0.0941 [0.0799-0.112] | 0.80 [0.73-0.85] | 0.97 | 2.9% | 0.0% |
| inst_amp_asym | exact angle | slow | 207 | 0.303 | -0.0782 (-0.0595) | 0.397 [0.325-0.481] | 0.56 [0.46-0.65] | 0.82 | 14.9% | 0.0% |
| inst_amp_asym | exact angle | slow, resolvable | 115 | 0.29 | -0.0455 (-0.0212) | 0.205 [0.173-0.23] | 0.78 [0.70-0.86] | 0.94 | 4.0% | 0.0% |
| inst_amp_asym | exact angle | still | 22 | 0 | +0.117 (-) | 0.266 [0.239-0.308] | 0.00 [0.00-0.00] | 0.30 | 41.4% | 0.0% |
| inst_amp_mean | exact angle | fast | 290 | 0.455 | -4.0% (+0.0%) | 41.5% [31.3%-50.8%] | 0.82 [0.75-0.88] | 0.98 | 10.3% | 0.0% |
| inst_amp_mean | exact angle | fast, resolvable | 249 | 0.425 | -2.8% (+0.4%) | 15.5% [13.7%-17.0%] | 0.98 [0.97-0.98] | 0.99 | 0.6% | 0.0% |
| inst_amp_mean | exact angle | slow | 207 | 0.447 | -11.1% (-8.9%) | 86.7% [80.4%-90.8%] | 0.71 [0.62-0.77] | 0.78 | 25.0% | 0.0% |
| inst_amp_mean | exact angle | slow, resolvable | 115 | 0.439 | -3.8% (-2.6%) | 38.0% [22.9%-278.9%] | 0.93 [0.90-0.95] | 0.96 | 4.4% | 0.0% |
| inst_amp_mean | exact angle | still | 22 | 0 | - (-) | -  | -  | 0.51 | 52.2% | 0.0% |
| inst_amp_para | exact angle | fast | 290 | -0.364 | +0.0794 (+0.0523) | 0.362 [0.292-0.417] | 0.63 [0.55-0.71] | 0.74 | 27.2% | 0.0% |
| inst_amp_para | exact angle | fast, resolvable | 249 | -0.343 | +0.0658 (+0.0394) | 0.193 [0.167-0.217] | 0.84 [0.80-0.88] | 0.84 | 16.0% | 0.0% |
| inst_amp_para | exact angle | slow | 207 | -0.0582 | +0.0655 (+0.0331) | 0.273 [0.221-0.426] | 0.32 [-0.07-0.65] | 0.76 | 16.3% | 0.0% |
| inst_amp_para | exact angle | slow, resolvable | 115 | -0.0406 | +0.0444 (+0.0104) | 0.172 [0.145-0.212] | 0.87 [0.79-0.91] | 0.81 | 7.7% | 0.0% |
| inst_amp_para | exact angle | still | 22 | 0 | +0.0267 (-) | 0.147 [0.131-0.163] | 0.00 [0.00-0.00] | 0.84 | 10.1% | 0.0% |
| inst_angle_mean | exact angle | fast | 290 | 0.236 | +0.000206 (-4.07e-06) | 0.0436 [0.0402-0.0478] | 1.00 [0.99-1.00] | 1.00 | 0.0% | 0.0% |
| inst_angle_mean | exact angle | fast, resolvable | 249 | 0.227 | +4.37e-05 (-4.02e-06) | 0.047 [0.0432-0.0513] | 0.99 [0.99-1.00] | 1.00 | 0.0% | 0.0% |
| inst_angle_mean | exact angle | slow | 207 | 0.95 | -0.0029 (-0.00446) | 0.115 [0.101-0.13] | 0.99 [0.99-1.00] | 1.00 | 0.2% | 0.0% |
| inst_angle_mean | exact angle | slow, resolvable | 115 | 0.867 | +0.00532 (-0.000941) | 0.088 [0.0741-0.105] | 1.00 [0.99-1.00] | 1.00 | 0.0% | 0.0% |
| inst_angle_mean | exact angle | still | 22 | 1.07 | +0.00361 (-0.00583) | 0.128 [0.0954-0.17] | 1.00 [1.00-1.00] | 0.99 | 0.0% | 0.0% |
| inst_angle_sd | exact angle | fast | 290 | 0.0795 | +0.0142 (+0.000346) | 0.0382 [0.0357-0.0405] | 0.98 [0.98-0.99] | 0.99 | 0.0% | 0.0% |
| inst_angle_sd | exact angle | fast, resolvable | 249 | 0.0953 | +0.0117 (+0.000131) | 0.0353 [0.0319-0.0397] | 0.99 [0.98-0.99] | 0.99 | 0.0% | 0.0% |
| inst_angle_sd | exact angle | slow | 207 | 0.0529 | +0.044 (+0.00152) | 0.171 [0.146-0.203] | 0.51 [0.31-0.69] | 0.99 | 1.3% | 0.0% |
| inst_angle_sd | exact angle | slow, resolvable | 115 | 0.0862 | +0.0349 (+0.00136) | 0.169 [0.122-0.209] | 0.74 [0.56-0.84] | 0.99 | 0.2% | 0.0% |
| inst_angle_sd | exact angle | still | 22 | 0 | +0.151 (+1.04e-17) | 0.345 [0.263-0.423] | -0.00 [-0.00-0.00] | 0.58 | 33.8% | 0.0% |
| inst_confident_frac | no true value | fast | 290 | - | | | | | | |
| inst_confident_frac | no true value | fast, resolvable | 249 | - | | | | | | |
| inst_confident_frac | no true value | slow | 207 | - | | | | | | |
| inst_confident_frac | no true value | slow, resolvable | 115 | - | | | | | | |
| inst_confident_frac | no true value | still | 22 | - | | | | | | |
| inst_curvature_mean | exact angle | fast | 290 | 0.0475 | +0.3% (-7.7%) | 120.4% [95.6%-163.6%] | 0.48 [0.34-0.59] | 0.70 | 28.4% | 0.0% |
| inst_curvature_mean | exact angle | fast, resolvable | 249 | 0.0401 | +5.2% (-6.0%) | 139.0% [101.1%-187.1%] | 0.70 [0.61-0.79] | 0.85 | 18.4% | 0.0% |
| inst_curvature_mean | exact angle | slow | 207 | 0.141 | -10.7% (-11.0%) | 75.1% [58.5%-80.5%] | 0.50 [0.36-0.62] | 0.51 | 34.0% | 0.0% |
| inst_curvature_mean | exact angle | slow, resolvable | 115 | 0.1 | -1.2% (-4.8%) | 27.2% [23.5%-35.3%] | 0.92 [0.87-0.96] | 0.85 | 9.8% | 0.0% |
| inst_curvature_mean | exact angle | still | 22 | 0.119 | +1.9% (+2.9%) | 14.9% [10.6%-24.2%] | 0.96 [0.91-0.98] | 0.94 | 14.5% | 0.0% |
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
| inst_freq_hz | simulator | fast | 290 | 21.4 | -0.0% (-0.0%) | 1.4% [1.1%-1.7%] | 0.77 [0.66-0.89] | 1.00 | 1.5% | 0.0% |
| inst_freq_hz | simulator | fast, resolvable | 249 | 21.2 | -0.0% (+0.0%) | 1.6% [1.3%-2.0%] | 0.73 [0.62-0.87] | 1.00 | 1.8% | 0.0% |
| inst_freq_hz | simulator | slow | 207 | 6.19 | +0.0% (-0.0%) | 33.3% [7.7%-56.2%] | 0.59 [0.48-0.72] | 1.00 | 8.7% | 0.0% |
| inst_freq_hz | simulator | slow, resolvable | 115 | 7.38 | +0.0% (-0.0%) | 3.8% [1.8%-34.9%] | 0.48 [0.31-0.75] | 1.00 | 5.8% | 0.0% |
| inst_freq_hz | simulator | still | 22 | - | | | | | | |
| inst_freq_sd_hz | same analysis, exact flagellum | fast | 290 | 0.00258 | +0.0856 (+1.01e-05) | 0.23 [0.213-0.252] | 0.43 [0.26-0.62] | 1.00 | 0.4% | 0.0% |
| inst_freq_sd_hz | same analysis, exact flagellum | fast, resolvable | 249 | 0.00105 | +0.0797 (+6.57e-06) | 0.219 [0.198-0.248] | 0.43 [0.30-0.61] | 1.00 | 0.5% | 0.0% |
| inst_freq_sd_hz | same analysis, exact flagellum | slow | 207 | 1.35e-05 | +0.035 (+6.69e-06) | 1.23 [0.476-2.14] | 0.04 [0.01-0.09] | 1.00 | 9.2% | 0.0% |
| inst_freq_sd_hz | same analysis, exact flagellum | slow, resolvable | 115 | 7.34e-06 | +0.0372 (+8.95e-06) | 0.312 [0.135-1.3] | 0.06 [0.00-0.16] | 1.00 | 5.6% | 0.0% |
| inst_freq_sd_hz | same analysis, exact flagellum | still | 22 | - | | | | | | |
| inst_phase_asym | exact angle | fast | 290 | 2.97 | -0.0692 (-0.0156) | 4.7 [1.12-16.4] | -0.19 [-0.31--0.07] | 0.99 | 11.1% | 0.0% |
| inst_phase_asym | exact angle | fast, resolvable | 249 | 2.54 | -0.0286 (+0.0032) | 0.534 [0.474-0.612] | 0.95 [0.93-0.97] | 0.99 | 1.1% | 0.0% |
| inst_phase_asym | exact angle | slow | 207 | -4.93 | +0.429 (+0.211) | 16.9 [16.1-18.8] | -0.15 [-0.19--0.11] | 0.35 | 39.1% | 0.0% |
| inst_phase_asym | exact angle | slow, resolvable | 115 | -3.5 | +0.152 (+0.0475) | 1.17 [0.881-1.79] | 0.83 [0.74-0.91] | 0.90 | 14.0% | 0.0% |
| inst_phase_asym | exact angle | still | 22 | - | | | | | | |
| inst_phase_para | exact angle | fast | 290 | -0.0016 | -0.0884 (-0.114) | 0.625 [0.577-0.65] | 0.18 [0.12-0.27] | 0.60 | 26.2% | 0.0% |
| inst_phase_para | exact angle | fast, resolvable | 249 | -0.00573 | -0.102 (-0.146) | 0.616 [0.573-0.644] | 0.28 [0.22-0.36] | 0.65 | 26.5% | 0.0% |
| inst_phase_para | exact angle | slow | 207 | -0.00672 | +0.0147 (+0.0167) | 1.23 [1.05-1.43] | 0.01 [-0.01-0.02] | 0.64 | 22.8% | 0.0% |
| inst_phase_para | exact angle | slow, resolvable | 115 | -0.00406 | +0.0474 (+0.0456) | 0.837 [0.723-0.964] | 0.06 [0.00-0.12] | 0.82 | 14.9% | 0.0% |
| inst_phase_para | exact angle | still | 22 | - | | | | | | |
| inst_phase_slope | exact angle | fast | 290 | 0.122 | -0.00313 (-0.000654) | 0.318 [0.0706-0.423] | 0.01 [-0.13-0.18] | 0.99 | 11.5% | 0.0% |
| inst_phase_slope | exact angle | fast, resolvable | 249 | 0.11 | -0.00179 (+0.001) | 0.0276 [0.0234-0.0336] | 0.76 [0.64-0.87] | 1.00 | 1.8% | 0.0% |
| inst_phase_slope | exact angle | slow | 207 | -0.192 | +0.0135 (+0.00327) | 0.817 [0.608-0.966] | -0.18 [-0.23--0.13] | 0.84 | 34.0% | 0.0% |
| inst_phase_slope | exact angle | slow, resolvable | 115 | -0.153 | +0.00472 (+0.000854) | 0.0891 [0.057-0.235] | 0.24 [-0.08-0.61] | 0.96 | 11.5% | 0.0% |
| inst_phase_slope | exact angle | still | 22 | - | | | | | | |
| inst_uncertain | no true value | fast | 290 | - | | | | | | |
| inst_uncertain | no true value | fast, resolvable | 249 | - | | | | | | |
| inst_uncertain | no true value | slow | 207 | - | | | | | | |
| inst_uncertain | no true value | slow, resolvable | 115 | - | | | | | | |
| inst_uncertain | no true value | still | 22 | - | | | | | | |
| inst_wavelength_px | exact angle | fast | 290 | 51.6 | +2.4% (+0.6%) | 62.7% [42.5%-76.7%] | 0.66 [0.57-0.76] | 1.00 | 1.8% | 0.0% |
| inst_wavelength_px | exact angle | fast, resolvable | 249 | 57.2 | +1.2% (-0.7%) | 29.3% [21.9%-35.7%] | 0.75 [0.61-0.86] | 1.00 | 2.0% | 0.0% |
| inst_wavelength_px | exact angle | slow | 207 | 32.7 | +6.5% (+2.2%) | 781.6% [513.4%-1393.4%] | -0.12 [-0.19--0.03] | 1.00 | 10.8% | 0.0% |
| inst_wavelength_px | exact angle | slow, resolvable | 115 | 41 | +2.7% (+0.5%) | 48.5% [31.0%-82.5%] | 0.56 [0.37-0.75] | 1.00 | 1.9% | 0.0% |
| inst_wavelength_px | exact angle | still | 22 | - | | | | | | |

## waveform

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | CCC [5-95%] | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|
| wave_amp_asym | exact angle | fast | 290 | 0.13 | -0.0598 (-0.0329) | 0.184 [0.166-0.204] | 0.39 [0.32-0.45] | 0.87 | 14.6% | 0.0% |
| wave_amp_asym | exact angle | fast, resolvable | 249 | 0.121 | -0.0519 (-0.0268) | 0.143 [0.13-0.162] | 0.55 [0.49-0.61] | 0.92 | 8.0% | 0.0% |
| wave_amp_asym | exact angle | slow | 207 | 0.307 | -0.108 (-0.0978) | 0.387 [0.348-0.454] | 0.52 [0.43-0.62] | 0.73 | 16.8% | 0.4% |
| wave_amp_asym | exact angle | slow, resolvable | 115 | 0.288 | -0.0846 (-0.0649) | 0.318 [0.261-0.344] | 0.72 [0.65-0.77] | 0.88 | 10.3% | 0.7% |
| wave_amp_asym | exact angle | still | 22 | 0 | +0.163 (+0.0451) | 0.486 [0.386-0.751] | 0.00 [0.00-0.00] | -0.46 | 47.2% | 1.5% |
| wave_amp_integral | exact angle | fast | 290 | 17.9 | -17.6% (-16.3%) | 53.0% [47.2%-65.3%] | 0.66 [0.57-0.75] | 0.76 | 25.4% | 0.0% |
| wave_amp_integral | exact angle | fast, resolvable | 249 | 15.4 | -14.9% (-13.1%) | 33.5% [31.5%-36.0%] | 0.92 [0.90-0.94] | 0.86 | 13.9% | 0.0% |
| wave_amp_integral | exact angle | slow | 207 | 19.9 | -16.7% (-26.9%) | 92.0% [87.5%-151.4%] | 0.60 [0.49-0.70] | 0.47 | 29.5% | 0.4% |
| wave_amp_integral | exact angle | slow, resolvable | 115 | 15.9 | -6.9% (-14.2%) | 121.4% [54.7%-419.6%] | 0.90 [0.87-0.92] | 0.84 | 10.6% | 0.7% |
| wave_amp_integral | exact angle | still | 22 | 0 | - (-) | -  | -  | 0.68 | 27.9% | 1.5% |
| wave_amp_mean | exact angle | fast | 290 | 0.454 | -21.4% (-15.2%) | 51.6% [47.3%-62.5%] | 0.64 [0.56-0.71] | 0.81 | 21.7% | 0.0% |
| wave_amp_mean | exact angle | fast, resolvable | 249 | 0.425 | -18.9% (-12.9%) | 36.1% [34.8%-39.0%] | 0.82 [0.79-0.85] | 0.89 | 11.5% | 0.0% |
| wave_amp_mean | exact angle | slow | 207 | 0.447 | -20.9% (-24.4%) | 89.2% [80.7%-107.8%] | 0.64 [0.56-0.71] | 0.48 | 30.5% | 0.4% |
| wave_amp_mean | exact angle | slow, resolvable | 115 | 0.439 | -12.7% (-13.8%) | 84.2% [36.9%-328.3%] | 0.83 [0.79-0.86] | 0.82 | 13.6% | 0.7% |
| wave_amp_mean | exact angle | still | 22 | 0 | - (-) | -  | -  | 0.24 | 61.0% | 1.5% |
| wave_amp_para | exact angle | fast | 290 | -0.364 | +0.124 (+0.108) | 0.388 [0.348-0.444] | 0.52 [0.45-0.58] | 0.47 | 40.8% | 0.0% |
| wave_amp_para | exact angle | fast, resolvable | 249 | -0.342 | +0.108 (+0.0915) | 0.27 [0.244-0.308] | 0.71 [0.65-0.75] | 0.65 | 31.8% | 0.0% |
| wave_amp_para | exact angle | slow | 207 | -0.0579 | +0.0837 (+0.0398) | 0.363 [0.288-0.467] | 0.30 [0.08-0.54] | 0.64 | 24.7% | 0.4% |
| wave_amp_para | exact angle | slow, resolvable | 115 | -0.0405 | +0.0523 (+0.0197) | 0.252 [0.206-0.274] | 0.73 [0.59-0.81] | 0.74 | 15.8% | 0.7% |
| wave_amp_para | exact angle | still | 22 | 0 | +0.087 (+0.0172) | 0.255 [0.214-0.29] | 0.00 [0.00-0.00] | 0.31 | 34.5% | 1.5% |
| wave_angular_amp | exact angle | fast | 290 | 0.975 | +9.4% (-5.1%) | 84.7% [74.5%-124.6%] | 0.60 [0.52-0.66] | 0.78 | 22.4% | 0.0% |
| wave_angular_amp | exact angle | fast, resolvable | 249 | 0.894 | +14.1% (-3.7%) | 104.4% [69.9%-147.6%] | 0.73 [0.68-0.78] | 0.84 | 14.9% | 0.0% |
| wave_angular_amp | exact angle | slow | 207 | 0.957 | +19.4% (-8.3%) | 170.1% [118.4%-371.7%] | 0.55 [0.50-0.59] | 0.57 | 27.7% | 0.4% |
| wave_angular_amp | exact angle | slow, resolvable | 115 | 0.94 | +28.9% (-3.8%) | 210.2% [100.3%-874.8%] | 0.64 [0.59-0.68] | 0.74 | 21.8% | 0.7% |
| wave_angular_amp | exact angle | still | 22 | 0 | - (-) | -  | -  | 0.51 | 74.9% | 1.5% |
| wave_bad_window | same analysis, exact flagellum | fast | 290 | | 71.3% right (99.1%) | | | | | 0.0% |
| wave_bad_window | same analysis, exact flagellum | fast, resolvable | 249 | | 71.2% right (100.0%) | | | | | 0.0% |
| wave_bad_window | same analysis, exact flagellum | slow | 207 | | 28.9% right (93.9%) | | | | | 0.4% |
| wave_bad_window | same analysis, exact flagellum | slow, resolvable | 115 | | 29.9% right (98.4%) | | | | | 0.7% |
| wave_bad_window | same analysis, exact flagellum | still | 22 | | 25.5% right (100.0%) | | | | | 1.5% |
| wave_censored | same analysis, exact flagellum | fast | 290 | | 89.2% right (100.0%) | | | | | 0.0% |
| wave_censored | same analysis, exact flagellum | fast, resolvable | 249 | | 88.2% right (100.0%) | | | | | 0.0% |
| wave_censored | same analysis, exact flagellum | slow | 207 | | 31.2% right (93.2%) | | | | | 0.4% |
| wave_censored | same analysis, exact flagellum | slow, resolvable | 115 | | 30.0% right (97.1%) | | | | | 0.7% |
| wave_censored | same analysis, exact flagellum | still | 22 | | 44.4% right (100.0%) | | | | | 1.5% |
| wave_direction | simulator | fast | 290 | | 88.8% right (92.0%) | | | | | 0.0% |
| wave_direction | simulator | fast, resolvable | 249 | | 97.1% right (100.0%) | | | | | 0.0% |
| wave_direction | simulator | slow | 207 | | 78.9% right (83.1%) | | | | | 0.4% |
| wave_direction | simulator | slow, resolvable | 115 | | 91.1% right (98.8%) | | | | | 0.7% |
| wave_direction | simulator | still | 22 | - | | | | | | |
| wave_disp_amp_max | exact angle | fast | 290 | 7.09 | +24.6% (-0.5%) | 103.8% [76.9%-130.8%] | 0.87 [0.85-0.89] | 0.98 | 0.1% | 0.0% |
| wave_disp_amp_max | exact angle | fast, resolvable | 249 | 7.87 | +22.5% (-0.1%) | 98.3% [70.1%-139.7%] | 0.88 [0.86-0.90] | 0.98 | 0.1% | 0.0% |
| wave_disp_amp_max | exact angle | slow | 207 | 4.47 | +46.7% (+0.2%) | 729.9% [437.1%-930.1%] | 0.72 [0.66-0.76] | 0.97 | 0.3% | 0.4% |
| wave_disp_amp_max | exact angle | slow, resolvable | 115 | 5.53 | +35.9% (+0.0%) | 203.6% [101.0%-438.0%] | 0.78 [0.73-0.82] | 0.98 | 0.0% | 0.7% |
| wave_disp_amp_max | exact angle | still | 22 | 0 | - (-) | -  | -  | 0.96 | 2.2% | 1.5% |
| wave_disp_amp_mean | exact angle | fast | 290 | 3.93 | +34.5% (+0.5%) | 125.2% [104.3%-156.6%] | 0.82 [0.79-0.84] | 0.98 | 0.2% | 0.0% |
| wave_disp_amp_mean | exact angle | fast, resolvable | 249 | 4.24 | +32.5% (+0.6%) | 124.5% [103.6%-156.7%] | 0.82 [0.79-0.85] | 0.98 | 0.3% | 0.0% |
| wave_disp_amp_mean | exact angle | slow | 207 | 2.32 | +48.8% (-0.6%) | 790.8% [441.9%-937.9%] | 0.75 [0.70-0.79] | 0.97 | 0.6% | 0.4% |
| wave_disp_amp_mean | exact angle | slow, resolvable | 115 | 2.93 | +38.6% (-0.1%) | 209.0% [126.8%-447.2%] | 0.79 [0.73-0.82] | 0.98 | 0.4% | 0.7% |
| wave_disp_amp_mean | exact angle | still | 22 | 0 | - (-) | -  | -  | 0.96 | 0.0% | 1.5% |
| wave_disp_amp_tip | exact angle | fast | 290 | 5.63 | +41.0% (-0.2%) | 238.9% [180.5%-313.1%] | 0.77 [0.73-0.80] | 0.96 | 0.7% | 0.0% |
| wave_disp_amp_tip | exact angle | fast, resolvable | 249 | 6.39 | +37.5% (+0.0%) | 238.7% [175.9%-288.9%] | 0.78 [0.74-0.81] | 0.97 | 0.7% | 0.0% |
| wave_disp_amp_tip | exact angle | slow | 207 | 3.93 | +55.5% (+0.9%) | 862.5% [602.7%-1322.1%] | 0.69 [0.62-0.74] | 0.96 | 0.6% | 0.4% |
| wave_disp_amp_tip | exact angle | slow, resolvable | 115 | 5.06 | +37.1% (+0.2%) | 232.5% [122.8%-434.7%] | 0.77 [0.71-0.81] | 0.97 | 0.0% | 0.7% |
| wave_disp_amp_tip | exact angle | still | 22 | 0 | - (-) | -  | -  | 0.96 | 2.2% | 1.5% |
| wave_excess | no true value | fast | 290 | - | | | | | | |
| wave_excess | no true value | fast, resolvable | 249 | - | | | | | | |
| wave_excess | no true value | slow | 207 | - | | | | | | |
| wave_excess | no true value | slow, resolvable | 115 | - | | | | | | |
| wave_excess | no true value | still | 22 | - | | | | | | |
| wave_fit_error | same analysis, exact flagellum | fast | 290 | 0.359 | +0.0767 (-0.000317) | 0.317 [0.284-0.352] | 0.57 [0.49-0.62] | 0.74 | 25.7% | 0.0% |
| wave_fit_error | same analysis, exact flagellum | fast, resolvable | 249 | 0.358 | +0.0847 (-0.000164) | 0.332 [0.279-0.364] | 0.54 [0.46-0.62] | 0.76 | 25.9% | 0.0% |
| wave_fit_error | same analysis, exact flagellum | slow | 207 | 0.103 | +0.0302 (-0.00208) | 0.188 [0.151-0.229] | 0.55 [0.47-0.65] | 0.85 | 11.7% | 0.4% |
| wave_fit_error | same analysis, exact flagellum | slow, resolvable | 115 | 0.103 | +0.0354 (-0.00121) | 0.189 [0.155-0.26] | 0.57 [0.45-0.66] | 0.87 | 12.5% | 0.7% |
| wave_fit_error | same analysis, exact flagellum | still | 22 | 0.0222 | +0.114 (+1.73e-18) | 0.564 [0.271-0.696] | 0.00 [-0.00-0.00] | 0.65 | 38.1% | 1.5% |
| wave_flow | exact keypoints | fast | 290 | -0.709 | +0.0505 (+0) | 0.247 [0.214-0.281] | 0.92 [0.88-0.94] | 0.95 | 6.5% | 0.0% |
| wave_flow | exact keypoints | fast, resolvable | 249 | -0.731 | +0.059 (+0) | 0.261 [0.229-0.293] | 0.70 [0.64-0.75] | 0.95 | 7.1% | 0.0% |
| wave_flow | exact keypoints | slow | 207 | 0.692 | -0.321 (+0) | 0.822 [0.777-0.856] | 0.43 [0.36-0.50] | -2.15 | 74.8% | 0.0% |
| wave_flow | exact keypoints | slow, resolvable | 115 | 0.766 | -0.362 (+0) | 0.704 [0.648-0.749] | 0.20 [0.15-0.26] | -1.00 | 70.1% | 0.0% |
| wave_flow | exact keypoints | still | 22 | - | | | | | | |
| wave_flow_coherence | exact keypoints | fast | 290 | 0.717 | -0.056 (+0) | 0.231 [0.196-0.259] | 0.76 [0.70-0.81] | 0.95 | 6.2% | 0.0% |
| wave_flow_coherence | exact keypoints | fast, resolvable | 249 | 0.731 | -0.0578 (+0) | 0.244 [0.208-0.268] | 0.71 [0.65-0.77] | 0.95 | 6.8% | 0.0% |
| wave_flow_coherence | exact keypoints | slow | 207 | 0.754 | -0.415 (+0) | 0.715 [0.676-0.748] | 0.14 [0.10-0.19] | -1.79 | 79.5% | 0.0% |
| wave_flow_coherence | exact keypoints | slow, resolvable | 115 | 0.767 | -0.339 (+0) | 0.619 [0.572-0.678] | 0.22 [0.16-0.28] | -1.41 | 75.6% | 0.0% |
| wave_flow_coherence | exact keypoints | still | 22 | - | | | | | | |
| wave_flow_direction | simulator | fast | 290 | | 90.4% right (91.4%) | | | | | 0.0% |
| wave_flow_direction | simulator | fast, resolvable | 249 | | 98.8% right (100.0%) | | | | | 0.0% |
| wave_flow_direction | simulator | slow | 207 | | 74.4% right (81.8%) | | | | | 0.0% |
| wave_flow_direction | simulator | slow, resolvable | 115 | | 91.3% right (100.0%) | | | | | 0.0% |
| wave_flow_direction | simulator | still | 22 | - | | | | | | |
| wave_freq_central_hz | simulator | fast | 290 | 21.4 | -0.4% (-0.4%) | 4.2% [3.5%-6.4%] | 0.64 [0.53-0.78] | 1.00 | 2.4% | 0.0% |
| wave_freq_central_hz | simulator | fast, resolvable | 249 | 21.2 | -0.5% (-0.4%) | 4.6% [3.7%-7.1%] | 0.66 [0.52-0.80] | 1.00 | 1.9% | 0.0% |
| wave_freq_central_hz | simulator | slow | 207 | 6.19 | +2.6% (+0.6%) | 105.2% [76.6%-135.6%] | 0.26 [0.19-0.37] | 0.93 | 14.6% | 0.4% |
| wave_freq_central_hz | simulator | slow, resolvable | 115 | 7.38 | +1.9% (+0.4%) | 65.6% [40.0%-103.6%] | 0.22 [0.08-0.40] | 0.95 | 10.3% | 0.7% |
| wave_freq_central_hz | simulator | still | 22 | - | | | | | | |
| wave_freq_distal_hz | simulator | fast | 290 | 21.4 | -0.5% (-0.4%) | 9.7% [4.0%-46.2%] | 0.51 [0.42-0.63] | 1.00 | 4.6% | 0.0% |
| wave_freq_distal_hz | simulator | fast, resolvable | 249 | 21.2 | -0.6% (-0.4%) | 11.8% [4.6%-53.9%] | 0.50 [0.39-0.63] | 1.00 | 4.5% | 0.0% |
| wave_freq_distal_hz | simulator | slow | 207 | 6.19 | +3.1% (+0.5%) | 140.5% [108.4%-173.8%] | 0.13 [0.05-0.23] | 0.93 | 17.0% | 0.4% |
| wave_freq_distal_hz | simulator | slow, resolvable | 115 | 7.38 | +2.2% (+0.4%) | 105.2% [65.2%-143.3%] | 0.10 [-0.01-0.25] | 0.96 | 13.0% | 0.7% |
| wave_freq_distal_hz | simulator | still | 22 | - | | | | | | |
| wave_freq_dominance | same analysis, exact flagellum | fast | 290 | 0.28 | -0.0808 (+2.95e-05) | 0.214 [0.196-0.23] | 0.36 [0.30-0.41] | 0.38 | 48.5% | 0.0% |
| wave_freq_dominance | same analysis, exact flagellum | fast, resolvable | 249 | 0.283 | -0.0781 (+0.000161) | 0.219 [0.2-0.248] | 0.35 [0.29-0.41] | 0.36 | 46.8% | 0.0% |
| wave_freq_dominance | same analysis, exact flagellum | slow | 207 | 0.2 | +0.0199 (-0.00456) | 0.226 [0.199-0.242] | 0.42 [0.32-0.51] | 0.31 | 29.0% | 0.4% |
| wave_freq_dominance | same analysis, exact flagellum | slow, resolvable | 115 | 0.211 | +0.0274 (-0.00141) | 0.238 [0.214-0.264] | 0.33 [0.24-0.42] | 0.30 | 31.6% | 0.7% |
| wave_freq_dominance | same analysis, exact flagellum | still | 22 | 0.0267 | +0.147 (+1.73e-18) | 0.298 [0.257-0.361] | -0.00 [-0.00-0.00] | -0.24 | 58.1% | 1.5% |
| wave_freq_drift_hz | simulator | fast | 290 | 0 | +0 (+0) | 0.523 [0.435-0.605] | 0.00 [0.00-0.00] | 1.00 | 11.1% | 9.6% |
| wave_freq_drift_hz | simulator | fast, resolvable | 249 | 0 | +0 (+0) | 0.531 [0.441-0.633] | 0.00 [0.00-0.00] | 1.00 | 11.6% | 10.1% |
| wave_freq_drift_hz | simulator | slow | 207 | 0 | +0 (+0) | 0.975 [0.765-1.54] | 0.00 [0.00-0.00] | 1.00 | 9.7% | 54.1% |
| wave_freq_drift_hz | simulator | slow, resolvable | 115 | 0 | +0 (+0) | 0.706 [0.531-0.778] | 0.00 [0.00-0.00] | 1.00 | 1.9% | 52.8% |
| wave_freq_drift_hz | simulator | still | 22 | - | | | | | | |
| wave_freq_hz | simulator | fast | 290 | 21.4 | -0.4% (-0.4%) | 4.7% [3.6%-8.5%] | 0.59 [0.46-0.73] | 1.00 | 3.5% | 0.0% |
| wave_freq_hz | simulator | fast, resolvable | 249 | 21.2 | -0.5% (-0.4%) | 5.6% [3.7%-8.8%] | 0.59 [0.49-0.72] | 1.00 | 3.5% | 0.0% |
| wave_freq_hz | simulator | slow | 207 | 6.19 | +2.1% (+0.8%) | 109.2% [83.1%-138.5%] | 0.28 [0.19-0.40] | 0.94 | 13.8% | 0.4% |
| wave_freq_hz | simulator | slow, resolvable | 115 | 7.38 | +1.9% (+0.4%) | 66.7% [43.6%-109.4%] | 0.25 [0.10-0.45] | 0.95 | 10.2% | 0.7% |
| wave_freq_hz | simulator | still | 22 | - | | | | | | |
| wave_freq_proximal_hz | simulator | fast | 290 | 21.4 | -0.6% (-0.3%) | 44.4% [10.4%-66.6%] | 0.46 [0.37-0.56] | 1.00 | 7.3% | 0.0% |
| wave_freq_proximal_hz | simulator | fast, resolvable | 249 | 21.2 | -0.7% (-0.4%) | 54.5% [17.2%-73.5%] | 0.42 [0.33-0.53] | 1.00 | 8.2% | 0.0% |
| wave_freq_proximal_hz | simulator | slow | 207 | 6.19 | +2.2% (+0.6%) | 95.0% [77.0%-114.6%] | 0.35 [0.22-0.48] | 0.90 | 17.7% | 0.4% |
| wave_freq_proximal_hz | simulator | slow, resolvable | 115 | 7.38 | +1.6% (+0.4%) | 79.2% [51.9%-101.9%] | 0.22 [0.09-0.47] | 0.92 | 14.7% | 0.7% |
| wave_freq_proximal_hz | simulator | still | 22 | - | | | | | | |
| wave_freq_track_sd_hz | simulator | fast | 290 | 3.58e-15 | +0.283 (+0) | 1.26 [0.716-3.41] | 0.41 [0.27-0.55] | 1.00 | 4.0% | 7.2% |
| wave_freq_track_sd_hz | simulator | fast, resolvable | 249 | 3.58e-15 | +0.277 (+0) | 0.986 [0.642-2.68] | 0.36 [0.23-0.49] | 1.00 | 3.9% | 7.9% |
| wave_freq_track_sd_hz | simulator | slow | 207 | 0 | +0.476 (+0) | 3.69 [2.63-4.41] | 0.60 [0.45-0.72] | 1.00 | 4.0% | 41.1% |
| wave_freq_track_sd_hz | simulator | slow, resolvable | 115 | 0 | +0.414 (+0) | 2.02 [1.27-4.41] | 0.74 [0.59-0.84] | 1.00 | 2.3% | 45.9% |
| wave_freq_track_sd_hz | simulator | still | 22 | - | | | | | | |
| wave_interp_frac | input | fast | 290 | 0.0533 | +0.0133 (-) | 0.174 [0.154-0.19] | 0.11 [0.08-0.14] | 0.91 | 30.2% | 0.0% |
| wave_interp_frac | input | fast, resolvable | 249 | 0.0533 | +0.0133 (-) | 0.172 [0.155-0.184] | 0.12 [0.09-0.15] | 0.91 | 29.7% | 0.0% |
| wave_interp_frac | input | slow | 207 | 0.0533 | +0.0974 (-) | 0.24 [0.222-0.256] | 0.04 [0.02-0.05] | -2.40 | 65.3% | 0.4% |
| wave_interp_frac | input | slow, resolvable | 115 | 0.0533 | +0.106 (-) | 0.249 [0.225-0.268] | 0.04 [0.02-0.06] | -2.63 | 67.3% | 0.7% |
| wave_interp_frac | input | still | 22 | 0.0533 | +0.132 (-) | 0.267 [0.232-0.293] | 0.02 [-0.00-0.06] | -7.06 | 77.6% | 1.5% |
| wave_length_px | simulator | fast | 290 | 54 | +3.2% (-0.0%) | 12.1% [10.1%-13.7%] | 0.99 [0.99-1.00] | 1.00 | 0.4% | 0.0% |
| wave_length_px | simulator | fast, resolvable | 249 | 48.4 | +3.7% (-0.0%) | 12.7% [10.6%-14.1%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| wave_length_px | simulator | slow | 207 | 53.7 | +4.3% (-0.9%) | 23.2% [19.6%-25.5%] | 0.98 [0.98-0.99] | 0.92 | 5.7% | 0.4% |
| wave_length_px | simulator | slow, resolvable | 115 | 42.6 | +6.7% (-0.4%) | 25.5% [22.4%-29.5%] | 0.99 [0.99-0.99] | 0.97 | 0.0% | 0.7% |
| wave_length_px | simulator | still | 22 | 31.8 | +8.1% (-0.3%) | 24.8% [19.5%-30.6%] | 0.98 [0.97-0.99] | 0.95 | 0.0% | 1.5% |
| wave_phase_asym | exact angle | fast | 290 | 2.97 | -0.00239 (-0.0362) | 5.49 [1.4-16] | -0.19 [-0.30--0.01] | 0.98 | 11.6% | 0.0% |
| wave_phase_asym | exact angle | fast, resolvable | 249 | 2.54 | +0.0421 (-0.0129) | 0.607 [0.524-0.686] | 0.93 [0.90-0.95] | 0.99 | 1.5% | 0.0% |
| wave_phase_asym | exact angle | slow | 207 | -5 | +0.496 (+0.18) | 17.4 [16.4-19.6] | -0.13 [-0.16--0.10] | -0.57 | 45.5% | 0.4% |
| wave_phase_asym | exact angle | slow, resolvable | 115 | -3.46 | +0.0423 (+0.0353) | 2.27 [1.48-3.13] | 0.72 [0.63-0.81] | 0.76 | 22.5% | 0.7% |
| wave_phase_asym | exact angle | still | 22 | - | | | | | | |
| wave_phase_cycles | exact angle | fast | 290 | 0.947 | +0.0739 (+0.0511) | 0.947 [0.505-1.34] | 0.47 [0.36-0.63] | 0.92 | 11.7% | 0.0% |
| wave_phase_cycles | exact angle | fast, resolvable | 249 | 0.799 | +0.103 (+0.0829) | 0.393 [0.37-0.422] | 0.87 [0.83-0.90] | 0.95 | 2.2% | 0.0% |
| wave_phase_cycles | exact angle | slow | 207 | 1.58 | -0.0941 (-0.039) | 5.04 [2.94-5.45] | -0.05 [-0.07--0.00] | -0.18 | 41.4% | 0.4% |
| wave_phase_cycles | exact angle | slow, resolvable | 115 | 1.12 | +0.0398 (+0.0357) | 0.464 [0.371-0.589] | 0.82 [0.76-0.87] | 0.79 | 15.1% | 0.7% |
| wave_phase_cycles | exact angle | still | 22 | - | | | | | | |
| wave_phase_para | exact angle | fast | 290 | -0.00421 | -0.0837 (-0.0993) | 0.671 [0.613-0.77] | 0.12 [0.07-0.19] | 0.62 | 29.1% | 0.0% |
| wave_phase_para | exact angle | fast, resolvable | 249 | -0.00531 | -0.101 (-0.135) | 0.626 [0.575-0.683] | 0.20 [0.14-0.29] | 0.69 | 27.9% | 0.0% |
| wave_phase_para | exact angle | slow | 207 | -0.00204 | -0.00498 (+0.0216) | 1.51 [1.34-1.69] | 0.00 [-0.01-0.02] | 0.53 | 26.3% | 0.4% |
| wave_phase_para | exact angle | slow, resolvable | 115 | -0.00111 | +0.00664 (+0.0377) | 1.16 [0.987-1.38] | 0.01 [-0.03-0.05] | 0.65 | 21.9% | 0.7% |
| wave_phase_para | exact angle | still | 22 | - | | | | | | |
| wave_phase_rsq | exact angle | fast | 290 | 0.991 | -0.0197 (-0.0161) | 0.376 [0.261-0.443] | 0.06 [0.01-0.14] | 0.98 | 16.1% | 0.0% |
| wave_phase_rsq | exact angle | fast, resolvable | 249 | 0.989 | -0.019 (-0.015) | 0.348 [0.227-0.42] | 0.08 [0.02-0.19] | 0.98 | 15.0% | 0.0% |
| wave_phase_rsq | exact angle | slow | 207 | 1 | -0.0869 (-0.0175) | 0.795 [0.724-0.827] | -0.00 [-0.00-0.00] | 0.74 | 35.3% | 0.4% |
| wave_phase_rsq | exact angle | slow, resolvable | 115 | 1 | -0.0335 (-0.00948) | 0.688 [0.522-0.778] | 0.00 [-0.00-0.01] | 0.96 | 25.2% | 0.7% |
| wave_phase_rsq | exact angle | still | 22 | - | | | | | | |
| wave_phase_slope | exact angle | fast | 290 | 0.122 | -0.00364 (-0.00142) | 0.335 [0.0997-0.416] | 0.01 [-0.12-0.15] | 0.99 | 12.4% | 0.0% |
| wave_phase_slope | exact angle | fast, resolvable | 249 | 0.11 | -0.00238 (-4.09e-05) | 0.0378 [0.0301-0.0528] | 0.65 [0.49-0.79] | 0.99 | 2.9% | 0.0% |
| wave_phase_slope | exact angle | slow | 207 | -0.192 | +0.0329 (+0.00433) | 0.796 [0.603-0.925] | -0.16 [-0.20--0.13] | 0.36 | 43.4% | 0.4% |
| wave_phase_slope | exact angle | slow, resolvable | 115 | -0.153 | +0.00765 (+0.000181) | 0.184 [0.133-0.272] | 0.08 [-0.05-0.26] | 0.93 | 22.1% | 0.7% |
| wave_phase_slope | exact angle | still | 22 | - | | | | | | |
| wave_resolvable_hz | same analysis, exact flagellum | fast | 290 | 3.33 | +0 (+0) | 4.72 [3.53-5.6] | 0.00 [-0.00-0.00] | 1.00 | 7.5% | 0.0% |
| wave_resolvable_hz | same analysis, exact flagellum | fast, resolvable | 249 | 3.33 | +0 (+0) | 5.29 [4.04-7.03] | -0.00 [-0.00-0.00] | 1.00 | 8.7% | 0.0% |
| wave_resolvable_hz | same analysis, exact flagellum | slow | 207 | 3.33 | +4.73 (+0) | 17.6 [15.9-19.4] | -0.00 [-0.00-0.00] | -0.15 | 41.4% | 0.4% |
| wave_resolvable_hz | same analysis, exact flagellum | slow, resolvable | 115 | 3.33 | +5.2 (+0) | 19.4 [15.9-21.7] | -0.00 [-0.00-0.00] | -0.39 | 45.2% | 0.7% |
| wave_resolvable_hz | same analysis, exact flagellum | still | 22 | 3.33 | +7.83 (+0) | 24.4 [15.9-24.4] | 0.00 [-0.00-0.00] | -2.11 | 54.7% | 1.5% |
| wave_speed_px_s | exact angle | fast | 290 | -1.08e+03 | +0.9% (-0.4%) | 230.5% [114.5%-263.2%] | 0.40 [0.25-0.53] | 0.94 | 21.3% | 0.0% |
| wave_speed_px_s | exact angle | fast, resolvable | 249 | -1.2e+03 | +1.3% (-0.3%) | 47.9% [34.4%-81.5%] | 0.45 [0.29-0.64] | 0.96 | 13.3% | 0.0% |
| wave_speed_px_s | exact angle | slow | 207 | 174 | +5.0% (+0.9%) | 3233.2% [1620.7%-4693.9%] | -0.07 [-0.12-0.00] | 0.90 | 29.9% | 0.4% |
| wave_speed_px_s | exact angle | slow, resolvable | 115 | 280 | +4.1% (+1.1%) | 410.7% [241.5%-659.1%] | 0.13 [0.00-0.32] | 0.98 | 16.2% | 0.7% |
| wave_speed_px_s | exact angle | still | 22 | - | | | | | | |
| wave_static_asym | exact angle | fast | 290 | -1.6e-06 | -0.000398 (+4.96e-08) | 0.0577 [0.0484-0.0687] | 0.00 [-0.00-0.00] | 1.00 | 0.1% | 0.0% |
| wave_static_asym | exact angle | fast, resolvable | 249 | 5.59e-07 | -0.00101 (+3.43e-07) | 0.0654 [0.055-0.0765] | 0.00 [-0.00-0.00] | 1.00 | 0.1% | 0.0% |
| wave_static_asym | exact angle | slow | 207 | 1.28 | +0.114 (+0.00217) | 0.399 [0.354-0.447] | 0.83 [0.73-0.92] | 0.90 | 9.8% | 0.4% |
| wave_static_asym | exact angle | slow, resolvable | 115 | 1.14 | +0.126 (+0.0017) | 0.401 [0.333-0.453] | 0.85 [0.75-0.94] | 0.91 | 10.2% | 0.7% |
| wave_static_asym | exact angle | still | 22 | 1.84 | +0.142 (-0.0142) | 0.425 [0.368-0.477] | 0.98 [0.96-0.98] | 0.54 | 30.4% | 1.5% |
| wave_static_mean | exact angle | fast | 290 | 0.212 | -0.00204 (-0.00281) | 0.0325 [0.0267-0.0381] | 1.00 [0.99-1.00] | 1.00 | 0.1% | 0.0% |
| wave_static_mean | exact angle | fast, resolvable | 249 | 0.206 | -0.00181 (-0.00271) | 0.0366 [0.0309-0.0433] | 0.99 [0.99-1.00] | 1.00 | 0.1% | 0.0% |
| wave_static_mean | exact angle | slow | 207 | 0.874 | +0.046 (-0.0116) | 0.179 [0.162-0.201] | 0.97 [0.96-0.98] | 0.97 | 1.1% | 0.4% |
| wave_static_mean | exact angle | slow, resolvable | 115 | 0.846 | +0.0523 (-0.0101) | 0.179 [0.156-0.205] | 0.97 [0.96-0.98] | 0.98 | 0.4% | 0.7% |
| wave_static_mean | exact angle | still | 22 | 0.955 | +0.0911 (-0.0294) | 0.234 [0.2-0.281] | 0.99 [0.98-0.99] | 0.82 | 3.9% | 1.5% |
| wave_static_para | exact angle | fast | 290 | 3.04e-05 | -0.00128 (+3.48e-09) | 0.0692 [0.0582-0.0799] | 0.00 [-0.00-0.00] | 0.98 | 1.7% | 0.0% |
| wave_static_para | exact angle | fast, resolvable | 249 | 2.46e-05 | -0.0016 (+9.47e-08) | 0.0775 [0.0645-0.0876] | 0.00 [-0.00-0.01] | 0.98 | 2.0% | 0.0% |
| wave_static_para | exact angle | slow | 207 | 0.304 | +0.0383 (+0.00606) | 0.273 [0.235-0.332] | 0.73 [0.59-0.82] | 0.86 | 11.9% | 0.4% |
| wave_static_para | exact angle | slow, resolvable | 115 | 0.341 | +0.0319 (+0.00121) | 0.239 [0.204-0.281] | 0.74 [0.57-0.89] | 0.89 | 9.5% | 0.7% |
| wave_static_para | exact angle | still | 22 | 0.555 | +0.00575 (-0.00818) | 0.234 [0.198-0.247] | 0.97 [0.95-0.98] | 0.81 | 15.2% | 1.5% |
| wave_wavelength_px | exact angle | fast | 290 | 51.5 | +3.0% (+1.2%) | 80.1% [62.4%-106.3%] | 0.53 [0.41-0.68] | 1.00 | 3.8% | 0.0% |
| wave_wavelength_px | exact angle | fast, resolvable | 249 | 56.9 | +1.9% (+0.2%) | 40.0% [31.2%-53.0%] | 0.70 [0.59-0.80] | 1.00 | 2.9% | 0.0% |
| wave_wavelength_px | exact angle | slow | 207 | 32.7 | +18.2% (+3.2%) | 2757.3% [1548.6%-3890.1%] | -0.18 [-0.23--0.12] | 0.98 | 20.1% | 0.4% |
| wave_wavelength_px | exact angle | slow, resolvable | 115 | 41 | +4.7% (+0.1%) | 179.0% [114.1%-276.2%] | 0.14 [-0.03-0.32] | 1.00 | 8.1% | 0.7% |
| wave_wavelength_px | exact angle | still | 22 | - | | | | | | |
| wave_wavelength_ratio | exact angle | fast | 290 | 0.951 | -0.2% (+1.6%) | 83.5% [64.7%-101.5%] | 0.73 [0.63-0.81] | 1.00 | 5.0% | 0.0% |
| wave_wavelength_ratio | exact angle | fast, resolvable | 249 | 1.11 | -1.9% (+0.6%) | 39.3% [28.6%-50.7%] | 0.83 [0.76-0.88] | 1.00 | 5.3% | 0.0% |
| wave_wavelength_ratio | exact angle | slow | 207 | 0.565 | +12.8% (+4.5%) | 2575.1% [1413.4%-3739.2%] | 0.03 [-0.06-0.14] | 0.98 | 21.1% | 0.4% |
| wave_wavelength_ratio | exact angle | slow, resolvable | 115 | 0.817 | +0.8% (+1.3%) | 127.1% [79.1%-215.2%] | 0.54 [0.42-0.68] | 1.00 | 12.4% | 0.7% |
| wave_wavelength_ratio | exact angle | still | 22 | - | | | | | | |
| wave_window_frames | same analysis, exact flagellum | fast | 290 | 75 | +0 (+0) | 43.5 [37.5-47.6] | 0.00 [0.00-0.00] | 1.00 | 17.0% | 0.0% |
| wave_window_frames | same analysis, exact flagellum | fast, resolvable | 249 | 75 | +0 (+0) | 46 [41.5-50.5] | 0.00 [0.00-0.00] | 1.00 | 19.2% | 0.0% |
| wave_window_frames | same analysis, exact flagellum | slow | 207 | 75 | -44 (+0) | 63 [62-64] | 0.00 [0.00-0.00] | -0.16 | 69.7% | 0.4% |
| wave_window_frames | same analysis, exact flagellum | slow, resolvable | 115 | 75 | -45.5 (+0) | 64 [62-65] | 0.00 [0.00-0.00] | -0.16 | 68.9% | 0.7% |
| wave_window_frames | same analysis, exact flagellum | still | 22 | 75 | -52.5 (+0) | 66 [63-66] | 0.00 [0.00-0.00] | 0.63 | 66.3% | 1.5% |
| wave_xy_fit_error | same analysis, exact flagellum | fast | 290 | 0.0378 | +0.00914 (-0.000308) | 0.0489 [0.0404-0.0543] | 0.68 [0.59-0.76] | 0.93 | 11.8% | 0.0% |
| wave_xy_fit_error | same analysis, exact flagellum | fast, resolvable | 249 | 0.0378 | +0.01 (-0.000224) | 0.0506 [0.0419-0.0601] | 0.68 [0.59-0.75] | 0.93 | 12.8% | 0.0% |
| wave_xy_fit_error | same analysis, exact flagellum | slow | 207 | 0.0312 | +0.016 (-7.37e-05) | 0.0786 [0.0706-0.0894] | 0.34 [0.24-0.46] | 0.91 | 10.6% | 0.4% |
| wave_xy_fit_error | same analysis, exact flagellum | slow, resolvable | 115 | 0.0381 | +0.0165 (-8.63e-05) | 0.075 [0.0678-0.0807] | 0.34 [0.24-0.43] | 0.89 | 9.6% | 0.7% |
| wave_xy_fit_error | same analysis, exact flagellum | still | 22 | 0.00907 | +0.0363 (-2.99e-06) | 0.115 [0.0872-0.17] | 0.15 [0.11-0.17] | 0.73 | 28.9% | 1.5% |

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
| aspect_std | exact outline | fast | 290 | 0.101 | +0 (+0) | 0.0055 [0.00452-0.00695] | 1.00 [1.00-1.00] | 1.00 | 0.1% | 0.0% |
| aspect_std | exact outline | slow | 207 | 0.129 | +0 (+0) | 0.00474 [0.00417-0.00559] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| aspect_std | exact outline | still | 22 | 6.94e-18 | +0 (+0) | 4.44e-16 [2.11e-16-9.6e-16] | 0.47 [0.19-0.60] | 1.00 | 0.0% | 0.0% |
| conf_mean | input | fast | 290 | 0.7 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| conf_mean | input | slow | 207 | 0.701 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| conf_mean | input | still | 22 | 0.7 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| conf_std | input | fast | 290 | 0.17 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| conf_std | input | slow | 207 | 0.171 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| conf_std | input | still | 22 | 0.17 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| immotile_frac | swimming | fast | 290 | 0 | +0 (+0) | 0.08 [0.019-0.16] | 0.92 [0.89-0.95] | 1.00 | 8.5% | 0.0% |
| immotile_frac | swimming | slow | 207 | 1 | +0 (+0) | 0.94 [0.899-0.96] | 0.28 [0.19-0.36] | -7.46 | 64.4% | 0.0% |
| immotile_frac | swimming | still | 22 | 1 | +0 (+0) | 0 [0-0] | -  | 1.00 | 0.0% | 0.0% |
| net_displacement | swimming | fast | 290 | 16 | +0.457 (+0.403) | 3.88 [3.56-4.33] | 0.95 [0.94-0.96] | 0.96 | 1.6% | 0.0% |
| net_displacement | swimming | slow | 207 | 4.84 | +0.32 (+0.23) | 5.44 [4.75-6.25] | 0.14 [0.07-0.21] | 0.74 | 17.8% | 0.0% |
| net_displacement | swimming | still | 22 | 0 | +0.488 (+0) | 0.93 [0.897-0.964] | 0.00 [0.00-0.00] | 0.99 | 0.0% | 0.0% |
| path_length | swimming | fast | 290 | 16 | +0.373 (+0.34) | 2.95 [2.54-3.6] | 0.98 [0.97-0.98] | 0.99 | 0.1% | 0.0% |
| path_length | swimming | slow | 207 | 4.86 | +1.41 (+1.34) | 9.67 [8.45-11.3] | 0.03 [-0.02-0.08] | 0.83 | 18.6% | 0.0% |
| path_length | swimming | still | 22 | 0 | +0.842 (+0) | 1.06 [1.03-1.08] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| present_frac | input | fast | 290 | 0.98 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| present_frac | input | slow | 207 | 0.98 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| present_frac | input | still | 22 | 0.98 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | - | - | 0.0% |
| radius_gyration | swimming | fast | 290 | 4.72 | +0.548 (+0.535) | 2.3 [2.01-2.65] | 0.85 [0.82-0.88] | 0.92 | 12.3% | 0.0% |
| radius_gyration | swimming | slow | 207 | 1.43 | +0.641 (+0.596) | 2.53 [2.22-2.71] | 0.06 [0.02-0.11] | 0.72 | 21.6% | 0.0% |
| radius_gyration | swimming | still | 22 | 8.06e-13 | +0.42 (-6.89e-13) | 0.457 [0.452-0.466] | 0.00 [-0.00-0.00] | 1.00 | 0.0% | 0.0% |
| speed_max | swimming | fast | 290 | 32.7 | +6.66 (+4.46) | 17.3 [15.6-18.8] | 0.82 [0.80-0.84] | 0.97 | 0.9% | 0.0% |
| speed_max | swimming | slow | 207 | 9.92 | +11.3 (+9.73) | 43.4 [35.1-49.4] | 0.00 [-0.02-0.02] | 0.79 | 24.5% | 0.0% |
| speed_max | swimming | still | 22 | 0 | +3.7 (+0) | 4.82 [4.59-4.95] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| speed_mean | swimming | fast | 290 | 32.7 | +0.815 (+0.694) | 6.02 [4.99-7.39] | 0.98 [0.97-0.98] | 0.99 | 0.0% | 0.0% |
| speed_mean | swimming | slow | 207 | 9.92 | +2.89 (+2.74) | 19.7 [17.2-23] | 0.03 [-0.02-0.07] | 0.83 | 18.2% | 0.0% |
| speed_mean | swimming | still | 22 | 0 | +1.72 (+0) | 2.17 [2.11-2.21] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| speed_median | swimming | fast | 290 | 32.7 | +0.746 (+0.602) | 6.2 [5.4-7.37] | 0.98 [0.97-0.98] | 0.99 | 0.1% | 0.0% |
| speed_median | swimming | slow | 207 | 9.92 | +2.5 (+2.34) | 18.9 [16.9-22.2] | 0.03 [-0.02-0.08] | 0.81 | 19.8% | 0.0% |
| speed_median | swimming | still | 22 | 0 | +1.65 (+0) | 2.14 [2.07-2.21] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| speed_p90 | swimming | fast | 290 | 32.7 | +4.56 (+3.76) | 13.5 [12.1-15.4] | 0.89 [0.87-0.90] | 0.98 | 0.3% | 0.0% |
| speed_p90 | swimming | slow | 207 | 9.92 | +8.71 (+8.03) | 36.7 [31.1-43.4] | 0.00 [-0.02-0.03] | 0.79 | 23.4% | 0.0% |
| speed_p90 | swimming | still | 22 | 0 | +2.81 (+0) | 3.5 [3.36-3.58] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| speed_std | swimming | fast | 290 | 3.25e-12 | +2.46 (+1.82) | 6.17 [5.51-7.44] | 0.00 [0.00-0.00] | 0.98 | 4.1% | 0.0% |
| speed_std | swimming | slow | 207 | 1.07e-05 | +4.09 (+3.77) | 13.1 [11.8-14.5] | 0.00 [-0.00-0.00] | 0.67 | 35.5% | 0.0% |
| speed_std | swimming | still | 22 | 0 | +0.811 (+0) | 1.05 [1.02-1.09] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| straightness | swimming | fast | 290 | 1 | -0.00342 (-0.00173) | 0.11 [0.0974-0.124] | 0.00 [-0.00-0.00] | 1.00 | 0.4% | 0.0% |
| straightness | swimming | slow | 207 | 0.997 | -0.276 (-0.281) | 0.747 [0.701-0.795] | -0.00 [-0.00--0.00] | -1.28 | 54.4% | 55.7% |
| straightness | swimming | still | 22 | - | | | | | | |
| turn_abs_mean | swimming | fast | 290 | 0.143 | +1.18 (+0.844) | 4.04 [3.58-4.32] | 0.00 [-0.00-0.00] | 0.98 | 4.3% | 0.0% |
| turn_abs_mean | swimming | slow | 207 | 0.516 | +7.81 (+8.24) | 24 [23-24.8] | -0.00 [-0.00-0.00] | -1.25 | 52.4% | 41.1% |
| turn_abs_mean | swimming | still | 22 | - | | | | | | |
| turn_abs_p90 | swimming | fast | 290 | 0.143 | +2.4 (+1.59) | 7.09 [6.53-8.15] | 0.00 [-0.00-0.00] | 0.98 | 3.3% | 0.0% |
| turn_abs_p90 | swimming | slow | 207 | 0.638 | +12.4 (+12.4) | 29.5 [29-29.8] | -0.00 [-0.00-0.00] | -2.72 | 56.4% | 41.1% |
| turn_abs_p90 | swimming | still | 22 | - | | | | | | |
| turn_n_valid | exact keypoints | fast | 290 | 50 | +0 (+0) | 1 [0-1] | 1.00 [0.99-1.00] | 1.00 | 0.1% | 0.0% |
| turn_n_valid | exact keypoints | slow | 207 | 4 | +0 (+0) | 4 [4-4.05] | 0.98 [0.97-0.99] | 1.00 | 0.7% | 0.0% |
| turn_n_valid | exact keypoints | still | 22 | 0 | +0 (+0) | 0 [0-0] | -  | 1.00 | 0.0% | 0.0% |
| turn_std | swimming | fast | 290 | 0 | +1.6 (+1.13) | 4.83 [4.37-5.17] | 0.00 [-0.00-0.00] | 0.96 | 5.3% | 0.0% |
| turn_std | swimming | slow | 207 | 0.0804 | +5.25 (+4.84) | 23.6 [22-24.9] | -0.00 [-0.00-0.00] | 0.25 | 43.4% | 41.1% |
| turn_std | swimming | still | 22 | - | | | | | | |

## pose

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | CCC [5-95%] | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|
| body_displacement_per_len | swimming | fast | 290 | 0.414 | +0.00366 (+3.31e-07) | 0.0342 [0.0328-0.0358] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| body_displacement_per_len | swimming | slow | 207 | 0.125 | +0.00143 (+1.95e-06) | 0.0324 [0.0308-0.0342] | 0.95 [0.94-0.96] | 0.98 | 0.0% | 0.0% |
| body_displacement_per_len | swimming | still | 22 | 0 | +0.02 (+0) | 0.0387 [0.0336-0.043] | 0.00 [0.00-0.00] | 0.96 | 1.3% | 0.0% |
| body_immotile_frac | swimming | fast | 290 | 0 | +0 (+0) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| body_immotile_frac | swimming | slow | 207 | 1 | +0 (+0) | 0.5 [0.46-0.54] | 0.74 [0.69-0.78] | -0.83 | 42.9% | 0.0% |
| body_immotile_frac | swimming | still | 22 | 1 | +0 (+0) | 0.08 [0.06-0.1] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| body_len_mean | exact keypoints | fast | 290 | 40.8 | +0.0% (+0.0%) | 1.0% [1.0%-1.1%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| body_len_mean | exact keypoints | slow | 207 | 38.8 | +0.0% (+0.0%) | 1.0% [1.0%-1.1%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| body_len_mean | exact keypoints | still | 22 | 42.5 | +0.1% (+0.0%) | 1.0% [0.9%-1.1%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| body_len_std | exact keypoints | fast | 290 | 7.26e-14 | +0.937 (+0) | 1.09 [1.08-1.1] | -0.00 [-0.00-0.00] | 0.88 | 100.0% | 0.0% |
| body_len_std | exact keypoints | slow | 207 | 7.89e-14 | +0.942 (+0) | 1.09 [1.08-1.1] | 0.00 [-0.00-0.00] | 0.98 | 77.7% | 0.0% |
| body_len_std | exact keypoints | still | 22 | 5.33e-15 | +0.95 (+0) | 1.12 [1.09-1.15] | -0.00 [-0.00-0.00] | 0.86 | 100.0% | 0.0% |
| body_net_displacement | swimming | fast | 290 | 16 | +0.144 (+1.26e-05) | 1.21 [1.19-1.24] | 1.00 [1.00-1.00] | 0.99 | 0.0% | 0.0% |
| body_net_displacement | swimming | slow | 207 | 4.84 | +0.0592 (+7.75e-05) | 1.15 [1.12-1.16] | 0.91 [0.89-0.92] | 0.97 | 0.0% | 0.0% |
| body_net_displacement | swimming | still | 22 | 0 | +0.812 (+0) | 1.38 [1.34-1.42] | 0.00 [0.00-0.00] | 0.95 | 0.8% | 0.0% |
| body_path_length | swimming | fast | 290 | 16 | +0.158 (-0.000146) | 1.96 [1.63-2.11] | 0.99 [0.99-0.99] | 1.00 | 0.0% | 0.0% |
| body_path_length | swimming | slow | 207 | 4.86 | +0.383 (-0.000754) | 0.867 [0.827-0.918] | 0.94 [0.93-0.94] | 1.00 | 0.0% | 0.0% |
| body_path_length | swimming | still | 22 | 0 | +2.15 (+0) | 2.78 [2.64-2.91] | 0.00 [0.00-0.00] | 0.97 | 11.1% | 0.0% |
| body_radius_gyration | swimming | fast | 290 | 4.72 | +0.0724 (+2.21e-06) | 0.618 [0.568-0.642] | 0.99 [0.99-0.99] | 1.00 | 0.0% | 0.0% |
| body_radius_gyration | swimming | slow | 207 | 1.43 | +0.148 (+1.79e-05) | 0.288 [0.282-0.293] | 0.91 [0.91-0.92] | 1.00 | 0.0% | 0.0% |
| body_radius_gyration | swimming | still | 22 | 8.06e-13 | +0.639 (-6.62e-13) | 0.729 [0.715-0.74] | -0.00 [-0.00-0.00] | 0.99 | 51.9% | 0.0% |
| body_rotation_speed | swimming | fast | 290 | 0.146 | +0.193 (+0.00114) | 0.394 [0.369-0.416] | 0.06 [0.03-0.08] | 0.98 | 0.0% | 0.0% |
| body_rotation_speed | swimming | slow | 207 | 0.516 | +0.146 (+0.0327) | 0.554 [0.505-0.596] | 0.25 [0.20-0.32] | 0.99 | 0.0% | 0.0% |
| body_rotation_speed | swimming | still | 22 | 0 | +0.273 (+8.67e-15) | 0.418 [0.368-0.485] | 0.00 [0.00-0.00] | 0.98 | 1.3% | 0.0% |
| body_speed_mean | swimming | fast | 290 | 32.7 | +0.361 (-0.000293) | 4 [3.29-4.34] | 0.99 [0.99-0.99] | 1.00 | 0.0% | 0.0% |
| body_speed_mean | swimming | slow | 207 | 9.92 | +0.792 (-0.00151) | 1.79 [1.69-1.88] | 0.93 [0.93-0.94] | 1.00 | 0.0% | 0.0% |
| body_speed_mean | swimming | still | 22 | 0 | +4.39 (+0) | 5.66 [5.42-5.98] | 0.00 [0.00-0.00] | 0.97 | 11.1% | 0.0% |
| body_speed_median | swimming | fast | 290 | 32.7 | +0.416 (-0.000296) | 3.77 [3.05-4.19] | 0.99 [0.99-0.99] | 1.00 | 0.0% | 0.0% |
| body_speed_median | swimming | slow | 207 | 9.92 | +0.758 (-0.00146) | 1.96 [1.87-2.04] | 0.93 [0.92-0.93] | 0.99 | 0.0% | 0.0% |
| body_speed_median | swimming | still | 22 | 0 | +4.22 (+0) | 5.51 [5.28-5.7] | 0.00 [0.00-0.00] | 0.95 | 56.1% | 0.0% |
| body_speed_p90 | swimming | fast | 290 | 32.7 | +4.32 (-0.000224) | 7.19 [6.86-7.5] | 0.96 [0.95-0.96] | 1.00 | 0.0% | 0.0% |
| body_speed_p90 | swimming | slow | 207 | 9.92 | +4.61 (-0.00081) | 6.49 [6.34-6.63] | 0.43 [0.40-0.45] | 1.00 | 0.0% | 0.0% |
| body_speed_p90 | swimming | still | 22 | 0 | +7.39 (+0) | 9.62 [9.17-9.92] | 0.00 [0.00-0.00] | 0.96 | 19.0% | 0.0% |
| body_straightness | swimming | fast | 290 | 1 | -0.0056 (+1.68e-05) | 0.0529 [0.0501-0.0567] | -0.00 [-0.00-0.00] | 1.00 | 0.0% | 0.0% |
| body_straightness | swimming | slow | 207 | 0.997 | -0.0211 (+0.000264) | 0.125 [0.11-0.154] | 0.00 [-0.00-0.01] | 0.99 | 0.0% | 91.6% |
| body_straightness | swimming | still | 22 | - | | | | | | |
| body_turn_abs_mean | swimming | fast | 290 | 0.143 | +1.27 (+1.42e-09) | 2.54 [2.37-2.67] | -0.00 [-0.01-0.00] | 0.98 | 0.2% | 0.0% |
| body_turn_abs_mean | swimming | slow | 207 | 0.516 | +3.52 (-0.000669) | 7.95 [6.95-8.77] | 0.00 [-0.00-0.01] | 0.94 | 6.1% | 77.2% |
| body_turn_abs_mean | swimming | still | 22 | - | | | | | | |
| body_turn_abs_p90 | swimming | fast | 290 | 0.143 | +2.58 (+0.00116) | 4.93 [4.64-5.2] | -0.00 [-0.00-0.00] | 0.99 | 0.0% | 0.0% |
| body_turn_abs_p90 | swimming | slow | 207 | 0.638 | +5.45 (-0.0381) | 9.98 [9.35-11.4] | 0.00 [-0.00-0.00] | 0.78 | 39.2% | 77.2% |
| body_turn_abs_p90 | swimming | still | 22 | - | | | | | | |
| body_turn_n_valid | exact keypoints | fast | 290 | 50 | +0 (+0) | 0 [0-3] | 0.95 [0.92-0.97] | 1.00 | 2.9% | 0.0% |
| body_turn_n_valid | exact keypoints | slow | 207 | 0 | +0 (+0) | 8 [6-12] | 0.39 [0.33-0.44] | 1.00 | 5.8% | 0.0% |
| body_turn_n_valid | exact keypoints | still | 22 | 0 | +0 (+0) | 0 [0-0] | -  | 1.00 | 0.0% | 0.0% |
| body_turn_std | swimming | fast | 290 | 0 | +1.67 (+0.000869) | 3.1 [2.94-3.24] | -0.00 [-0.00-0.00] | 0.98 | 0.4% | 0.0% |
| body_turn_std | swimming | slow | 207 | 0.0804 | +2.44 (-0.0255) | 6.12 [5.19-6.7] | -0.00 [-0.00-0.00] | 0.96 | 1.3% | 77.2% |
| body_turn_std | swimming | still | 22 | - | | | | | | |
| flagellum_complete_frac | input | fast | 290 | 0.94 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| flagellum_complete_frac | input | slow | 207 | 0.94 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| flagellum_complete_frac | input | still | 22 | 0.94 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | - | - | 0.0% |
| flagellum_len_cv | simulator | fast | 290 | 0 | +0.0327 (+0.00162) | 0.0712 [0.0645-0.0777] | 0.00 [0.00-0.00] | 0.95 | 5.9% | 0.0% |
| flagellum_len_cv | simulator | slow | 207 | 0 | +0.0661 (+0.00748) | 0.13 [0.12-0.14] | 0.00 [0.00-0.00] | 0.84 | 22.9% | 0.0% |
| flagellum_len_cv | simulator | still | 22 | 0 | +0.0873 (+1.4e-16) | 0.179 [0.139-0.194] | 0.00 [0.00-0.00] | 0.37 | 52.5% | 0.0% |
| flagellum_len_mean | simulator | fast | 290 | 54 | +0.1% (-0.3%) | 7.8% [6.5%-9.2%] | 0.99 [0.99-0.99] | 0.99 | 3.3% | 0.0% |
| flagellum_len_mean | simulator | slow | 207 | 53.7 | -1.0% (-1.6%) | 13.4% [11.8%-16.1%] | 0.98 [0.97-0.98] | 0.96 | 8.7% | 0.0% |
| flagellum_len_mean | simulator | still | 22 | 31.8 | +1.1% (-0.1%) | 10.1% [6.0%-11.6%] | 1.00 [1.00-1.00] | 0.99 | 0.0% | 0.0% |
| flagellum_len_std | simulator | fast | 290 | 0 | +1.54 (+0.0765) | 2.68 [2.36-2.99] | 0.00 [0.00-0.00] | 0.98 | 8.2% | 0.0% |
| flagellum_len_std | simulator | slow | 207 | 0 | +2.89 (+0.37) | 4.54 [4.31-4.92] | 0.00 [0.00-0.00] | 0.83 | 67.2% | 0.0% |
| flagellum_len_std | simulator | still | 22 | 0 | +3.24 (+3.55e-15) | 4.99 [4.52-5.26] | 0.00 [0.00-0.00] | -1.60 | 82.2% | 0.0% |
| kpt_conf_mean | input | fast | 290 | 0.65 | +0 (-) | 1.11e-16 [1.11e-16-1.11e-16] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| kpt_conf_mean | input | slow | 207 | 0.65 | +0 (-) | 1.11e-16 [1.11e-16-1.11e-16] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| kpt_conf_mean | input | still | 22 | 0.649 | +0 (-) | 1.11e-16 [1.11e-16-1.11e-16] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_elongation | exact keypoints | fast | 290 | 12.1 | -0.182 (+0) | 3.17 [2.27-4.29] | 0.75 [0.60-0.94] | 0.98 | 9.3% | 0.0% |
| shape_elongation | exact keypoints | slow | 207 | 4.14 | -0.00395 (+0) | 0.365 [0.306-0.423] | 0.99 [0.99-0.99] | 1.00 | 0.1% | 0.0% |
| shape_elongation | exact keypoints | still | 22 | 7.29 | -0.015 (+0) | 5.27 [0.996-9.47] | 0.97 [0.95-0.98] | 1.00 | 10.6% | 0.0% |
| shape_extent_mean | exact keypoints | fast | 290 | 85.8 | -0.0% (+0.0%) | 0.8% [0.7%-0.8%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_extent_mean | exact keypoints | slow | 207 | 65.1 | +0.2% (+0.0%) | 1.1% [1.0%-1.2%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_extent_mean | exact keypoints | still | 22 | 57.9 | +0.1% (+0.0%) | 1.2% [0.9%-1.3%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_extent_std | exact keypoints | fast | 290 | 1.54 | +0.721 (+0) | 1.41 [1.36-1.47] | 0.77 [0.71-0.82] | 0.98 | 0.0% | 0.0% |
| shape_extent_std | exact keypoints | slow | 207 | 1.55 | +0.479 (+0) | 1.07 [1-1.14] | 0.88 [0.83-0.90] | 0.97 | 0.0% | 0.0% |
| shape_extent_std | exact keypoints | still | 22 | 3.55e-15 | +1.22 (+0) | 1.55 [1.47-1.64] | -0.00 [-0.00-0.00] | 0.98 | 3.5% | 0.0% |
| shape_pc1_mean | exact keypoints | fast | 290 | 85.7 | -0.0% (+0.0%) | 0.8% [0.7%-0.8%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_pc1_mean | exact keypoints | slow | 207 | 65.1 | +0.2% (+0.0%) | 1.1% [1.0%-1.2%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_pc1_mean | exact keypoints | still | 22 | 57.9 | +0.1% (+0.0%) | 1.2% [0.9%-1.3%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | fast | 290 | 7.97 | +2.8% (+0.0%) | 14.5% [12.2%-17.9%] | 1.00 [1.00-1.00] | 0.99 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | slow | 207 | 17.2 | +0.9% (+0.0%) | 6.2% [5.2%-7.0%] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | still | 22 | 7.58 | +2.3% (+0.0%) | 23.7% [12.2%-49.1%] | 1.00 [0.99-1.00] | 0.99 | 0.0% | 0.0% |
| tip_angle_std | exact angle | fast | 290 | 0.0569 | +0.0169 (-1.69e-08) | 0.0367 [0.0339-0.0396] | 0.98 [0.97-0.98] | 0.99 | 0.0% | 0.0% |
| tip_angle_std | exact angle | slow | 207 | 0.0784 | +0.0257 (+9.68e-07) | 0.116 [0.0797-0.151] | 0.87 [0.84-0.97] | 0.99 | 1.4% | 0.0% |
| tip_angle_std | exact angle | still | 22 | 6.94e-18 | +0.0902 (+0) | 0.266 [0.155-0.286] | 0.00 [-0.00-0.00] | 0.93 | 20.9% | 0.0% |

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
| ctx_conf_mean | input | fast | 290 | 0.7 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_conf_mean | input | slow | 207 | 0.701 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_conf_mean | input | still | 22 | 0.7 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_conf_std | input | fast | 290 | 0.172 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_conf_std | input | slow | 207 | 0.172 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_conf_std | input | still | 22 | 0.171 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_immotile_frac | swimming | fast | 290 | 0 | +0 (+0) | 0.08 [0.02-0.19] | 0.92 [0.89-0.95] | 1.00 | 8.2% | 0.0% |
| ctx_immotile_frac | swimming | slow | 207 | 1 | +0 (+0) | 0.9 [0.856-0.94] | 0.29 [0.21-0.38] | -13.91 | 72.9% | 0.0% |
| ctx_immotile_frac | swimming | still | 22 | 1 | +0 (+0) | 0 [0-0] | -  | 1.00 | 0.0% | 0.0% |
| ctx_net_displacement | swimming | fast | 290 | 32.4 | +0.609 (+0.502) | 5.02 [4.4-5.79] | 0.98 [0.98-0.98] | 0.99 | 0.0% | 0.0% |
| ctx_net_displacement | swimming | slow | 207 | 9.71 | +0.268 (+0.214) | 9.15 [8.14-10.3] | 0.20 [0.10-0.30] | 0.89 | 8.7% | 0.0% |
| ctx_net_displacement | swimming | still | 22 | 0 | +0.517 (+0) | 0.895 [0.875-0.934] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_path_length | swimming | fast | 290 | 32.4 | +0.76 (+0.68) | 5.9 [4.87-7.34] | 0.98 [0.97-0.98] | 0.99 | 0.4% | 0.0% |
| ctx_path_length | swimming | slow | 207 | 9.82 | +3.01 (+2.84) | 18.9 [15.7-21.9] | 0.03 [-0.02-0.09] | 0.74 | 22.7% | 0.0% |
| ctx_path_length | swimming | still | 22 | 0 | +1.7 (+0) | 2.01 [1.95-2.05] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_present_frac | input | fast | 290 | 0.97 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_present_frac | input | slow | 207 | 0.97 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_present_frac | input | still | 22 | 0.97 | +0 (-) | 0 [0-0] | 1.00 [1.00-1.00] | - | - | 0.0% |
| ctx_radius_gyration | swimming | fast | 290 | 9.44 | +0.401 (+0.381) | 2.32 [2.01-2.76] | 0.96 [0.95-0.97] | 0.98 | 0.6% | 0.0% |
| ctx_radius_gyration | swimming | slow | 207 | 2.84 | +0.443 (+0.412) | 3.23 [2.86-3.6] | 0.14 [0.07-0.23] | 0.84 | 14.8% | 0.0% |
| ctx_radius_gyration | swimming | still | 22 | 1.83e-12 | +0.422 (-1.44e-12) | 0.449 [0.444-0.454] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_speed_max | swimming | fast | 290 | 32.7 | +7.57 (+4.62) | 18.7 [16.9-20.6] | 0.80 [0.77-0.82] | 0.96 | 2.5% | 0.0% |
| ctx_speed_max | swimming | slow | 207 | 9.92 | +13.9 (+12.6) | 47.5 [43.6-56.7] | -0.00 [-0.02-0.01] | 0.79 | 23.3% | 0.0% |
| ctx_speed_max | swimming | still | 22 | 0 | +4.11 (+0) | 4.98 [4.82-5.14] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_speed_mean | swimming | fast | 290 | 32.7 | +0.784 (+0.687) | 5.96 [5.02-7.47] | 0.98 [0.97-0.98] | 0.99 | 0.4% | 0.0% |
| ctx_speed_mean | swimming | slow | 207 | 9.92 | +3.04 (+2.86) | 19 [16.2-22.5] | 0.03 [-0.02-0.09] | 0.74 | 22.7% | 0.0% |
| ctx_speed_mean | swimming | still | 22 | 0 | +1.72 (+0) | 2.03 [1.97-2.07] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_speed_median | swimming | fast | 290 | 32.7 | +0.712 (+0.588) | 5.89 [5.06-7.02] | 0.98 [0.97-0.98] | 0.99 | 0.0% | 0.0% |
| ctx_speed_median | swimming | slow | 207 | 9.92 | +2.49 (+2.28) | 18 [15.2-21.7] | 0.03 [-0.02-0.09] | 0.79 | 19.5% | 0.0% |
| ctx_speed_median | swimming | still | 22 | 0 | +1.62 (+0) | 1.98 [1.91-2.05] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_speed_p90 | swimming | fast | 290 | 32.7 | +4.7 (+3.9) | 13.7 [12.2-15.5] | 0.89 [0.87-0.90] | 0.97 | 0.7% | 0.0% |
| ctx_speed_p90 | swimming | slow | 207 | 9.92 | +10.1 (+9.43) | 37 [31.3-45.6] | 0.00 [-0.02-0.02] | 0.69 | 27.2% | 0.0% |
| ctx_speed_p90 | swimming | still | 22 | 0 | +2.86 (+0) | 3.37 [3.26-3.48] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_speed_std | swimming | fast | 290 | 3.35e-12 | +2.5 (+1.89) | 6.3 [5.41-7.09] | 0.00 [0.00-0.00] | 0.95 | 9.0% | 0.0% |
| ctx_speed_std | swimming | slow | 207 | 1.26e-05 | +4.72 (+4.53) | 13.6 [12.1-15.5] | 0.00 [-0.00-0.00] | 0.61 | 38.5% | 0.0% |
| ctx_speed_std | swimming | still | 22 | 0 | +0.857 (+0) | 1.03 [1-1.05] | 0.00 [0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_straightness | swimming | fast | 290 | 0.999 | -0.00691 (-0.00361) | 0.0737 [0.0635-0.0827] | -0.00 [-0.00-0.00] | 1.00 | 0.0% | 0.0% |
| ctx_straightness | swimming | slow | 207 | 0.989 | -0.299 (-0.311) | 0.741 [0.689-0.777] | -0.00 [-0.01--0.00] | -0.66 | 53.1% | 55.1% |
| ctx_straightness | swimming | still | 22 | - | | | | | | |
| ctx_turn_abs_mean | swimming | fast | 290 | 0.143 | +1.18 (+0.856) | 4.02 [3.55-4.32] | 0.00 [-0.00-0.00] | 0.97 | 4.7% | 0.0% |
| ctx_turn_abs_mean | swimming | slow | 207 | 0.51 | +6.67 (+7.1) | 23.7 [22.2-24.6] | -0.00 [-0.00-0.00] | -1.59 | 52.4% | 32.8% |
| ctx_turn_abs_mean | swimming | still | 22 | - | | | | | | |
| ctx_turn_abs_p90 | swimming | fast | 290 | 0.143 | +2.51 (+1.6) | 7.08 [6.58-8.04] | 0.00 [-0.00-0.00] | 0.97 | 3.6% | 0.0% |
| ctx_turn_abs_p90 | swimming | slow | 207 | 0.655 | +11.5 (+11.7) | 29.4 [28.8-29.8] | -0.00 [-0.00-0.00] | -2.57 | 54.5% | 32.8% |
| ctx_turn_abs_p90 | swimming | still | 22 | - | | | | | | |
| ctx_turn_n_valid | exact keypoints | fast | 290 | 100 | +0 (+0) | 1 [0-2] | 1.00 [0.99-1.00] | 1.00 | 0.0% | 0.0% |
| ctx_turn_n_valid | exact keypoints | slow | 207 | 12 | +0 (+0) | 6 [5-7] | 0.99 [0.98-0.99] | 1.00 | 0.9% | 0.0% |
| ctx_turn_n_valid | exact keypoints | still | 22 | 0 | +0 (+0) | 0 [0-0] | -  | 1.00 | 0.0% | 0.0% |
| ctx_turn_std | swimming | fast | 290 | 0 | +1.61 (+1.14) | 4.83 [4.33-5.26] | 0.00 [-0.00-0.00] | 0.96 | 5.5% | 0.0% |
| ctx_turn_std | swimming | slow | 207 | 0.0946 | +5.35 (+5.28) | 23.3 [22-24.8] | -0.00 [-0.00--0.00] | 0.04 | 46.7% | 32.8% |
| ctx_turn_std | swimming | still | 22 | - | | | | | | |

## Per-frame rates against the swimming

| series | beat | frames | with a value | median abs true | median error | p90 abs | correlation |
|---|---|---|---|---|---|---|---|
| body_speed | fast | 106434 | 0.95 | 33.3 | 0.854 | 5.76 | 0.98 |
| body_speed | slow | 77074 | 0.95 | 9.88 | 0.824 | 5.37 | 0.67 |
| body_speed | still | 8800 | 0.95 | 0 | 4.11 | 7.57 | - |
| body_rotation | fast | 106434 | 0.95 | 0.151 | -0.000432 | 0.696 | 0.38 |
| body_rotation | slow | 77074 | 0.95 | 0.456 | -0.00183 | 1.22 | 0.27 |
| body_rotation | still | 8800 | 0.95 | 0 | 0.00114 | 0.594 | - |
| body_turn | fast | 106434 | 0.77 | 0.151 | -0.00692 | 3.27 | 0.09 |
| body_turn | slow | 77074 | 0.03 | 0.456 | -0.271 | 8.68 | 0.08 |
| body_turn | still | 8800 | 0.00 | 0 | - | - | - |
| speed | fast | 106434 | 0.95 | 33.3 | 1.13 | 9.29 | 0.94 |
| speed | slow | 77074 | 0.95 | 9.88 | 2.59 | 23.3 | 0.07 |
| speed | still | 8800 | 0.95 | 0 | 1.62 | 2.93 | - |
| turn | fast | 106434 | 0.77 | 0.151 | 0.0435 | 5.22 | 0.04 |
| turn | slow | 77074 | 0.25 | 0.456 | 0.149 | 28.9 | -0.00 |
| turn | still | 8800 | 0.00 | 0 | - | - | - |

## Confidence

`inst_freq_hz` within 10% and direction right by `inst_excess` (simulated beating clips), and where real clips fall:

| `inst_excess` | clips | within 10% | direction right | real base-to-tip | real tip-to-base |
|---|---|---|---|---|---|
| below 3 | 671 | 36% | 50% | 8% | 4% |
| 3 to 5 | 477 | 63% | 66% | 34% | 33% |
| 5 to 10 | 692 | 92% | 74% | 26% | 26% |
| 10 to 30 | 2319 | 100% | 89% | 21% | 15% |
| 30 or more | 5821 | 100% | 92% | 2% | 16% |

| gate | beat | clips | within 10% | real clips passing |
|---|---|---|---|---|
| `wave_excess` 8 or more | fast | 3269 | 100% (failing: 85%) | 21% |
| `wave_excess` 8 or more | slow | 1039 | 79% (failing: 36%) | 38% |
| `inst_confident_frac` above 0 | fast | 4727 | 100% (failing: 88%) | 34% |
| `inst_confident_frac` above 0 | slow | 2104 | 100% (failing: 73%) | 17% |
| `inst_uncertain` 0 | fast | 5642 | 100% (failing: 54%) | 58% |
| `inst_uncertain` 0 | slow | 3190 | 98% (failing: 45%) | 49% |

## Off in every run

Share of clips whose error exceeds the real within-behaviour sd, per run:

* real: 490 cells, real noise, 100 fps, 0.325 um/px
* iid: 490 cells, iid noise, 100 fps, 0.325 um/px
* fps50: 171 cells, real noise, 50 fps, 0.325 um/px
* fps200: 200 cells, real noise, 200 fps, 0.325 um/px
* px065: 195 cells, real noise, 100 fps, 0.65 um/px
* fast: 192 cells, real noise, 100 fps, 0.325 um/px, tip-to-base beats of 24 to 40 Hz only
* turn: 195 cells, real noise, 100 fps, 0.325 um/px, tip-to-base cells turning up to 8 rad/s

| feature | beat | real | iid | fps50 | fps200 | px065 | fast | turn |
|---|---|---|---|---|---|---|---|---|
| area_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| area_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| area_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| area_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| area_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| area_std | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| aspect_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| aspect_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| aspect_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| aspect_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 2% |
| aspect_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| aspect_std | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_displacement_per_len | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_displacement_per_len | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_displacement_per_len | still | 1% | 0% | 4% | 2% | 21% | - | 1% |
| body_immotile_frac | fast | 0% | 0% | 0% | 0% | 11% | 0% | 0% |
| body_immotile_frac | slow | 43% | 14% | 52% | 48% | 20% | - | 46% |
| body_immotile_frac | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_len_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_len_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_len_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_len_std | fast | 100% | 98% | 100% | 100% | 100% | 100% | 100% |
| body_len_std | slow | 78% | 0% | 72% | 80% | 100% | - | 79% |
| body_len_std | still | 100% | 87% | 100% | 100% | 100% | - | 100% |
| body_net_displacement | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_net_displacement | slow | 0% | 0% | 0% | 0% | 1% | - | 0% |
| body_net_displacement | still | 1% | 0% | 1% | 1% | 29% | - | 1% |
| body_path_length | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_path_length | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_path_length | still | 11% | 0% | 8% | 7% | 100% | - | 7% |
| body_radius_gyration | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_radius_gyration | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_radius_gyration | still | 52% | 0% | 58% | 49% | 100% | - | 48% |
| body_rotation_speed | fast | 0% | 0% | 0% | 0% | 8% | 0% | 0% |
| body_rotation_speed | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_rotation_speed | still | 1% | 0% | 0% | 3% | 41% | - | 0% |
| body_speed_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_speed_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_speed_mean | still | 11% | 0% | 18% | 7% | 100% | - | 7% |
| body_speed_median | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_speed_median | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_speed_median | still | 56% | 0% | 67% | 50% | 100% | - | 55% |
| body_speed_p90 | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_speed_p90 | slow | 0% | 0% | 0% | 0% | 1% | - | 0% |
| body_speed_p90 | still | 19% | 0% | 23% | 14% | 100% | - | 16% |
| body_straightness | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_straightness | slow | 0% | 0% | 0% | 0% | - | - | 0% |
| body_turn_abs_mean | fast | 0% | 0% | 0% | 0% | 3% | 1% | 0% |
| body_turn_abs_mean | slow | 6% | 0% | 4% | 6% | 100% | - | 9% |
| body_turn_abs_p90 | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_turn_abs_p90 | slow | 39% | 0% | 34% | 45% | 100% | - | 42% |
| body_turn_n_valid | fast | 3% | 1% | 3% | 2% | 10% | 3% | 3% |
| body_turn_n_valid | slow | 6% | 5% | 5% | 5% | 0% | - | 5% |
| body_turn_n_valid | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_turn_std | fast | 0% | 0% | 0% | 1% | 5% | 1% | 0% |
| body_turn_std | slow | 1% | 0% | 0% | 1% | 0% | - | 0% |
| conf_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| conf_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| conf_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| conf_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| conf_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| conf_std | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_area_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_area_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_area_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_area_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_area_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_area_std | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_aspect_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_aspect_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_aspect_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_aspect_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 1% |
| ctx_aspect_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_aspect_std | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_conf_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_conf_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_conf_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_conf_std | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_immotile_frac | fast | 8% | 8% | 11% | 6% | 15% | 6% | 13% |
| ctx_immotile_frac | slow | 73% | 73% | 71% | 70% | 55% | - | 64% |
| ctx_immotile_frac | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_net_displacement | fast | 0% | 0% | 0% | 0% | 0% | 0% | 49% |
| ctx_net_displacement | slow | 9% | 9% | 11% | 9% | 10% | - | 19% |
| ctx_net_displacement | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_path_length | fast | 0% | 0% | 6% | 1% | 1% | 0% | 75% |
| ctx_path_length | slow | 23% | 23% | 28% | 24% | 25% | - | 37% |
| ctx_path_length | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_present_frac | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_present_frac | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_radius_gyration | fast | 1% | 1% | 0% | 0% | 0% | 1% | 73% |
| ctx_radius_gyration | slow | 15% | 15% | 16% | 17% | 19% | - | 26% |
| ctx_radius_gyration | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_speed_max | fast | 3% | 3% | 19% | 3% | 3% | 1% | 78% |
| ctx_speed_max | slow | 23% | 23% | 28% | 25% | 28% | - | 36% |
| ctx_speed_max | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_speed_mean | fast | 0% | 0% | 8% | 1% | 1% | 0% | 75% |
| ctx_speed_mean | slow | 23% | 23% | 28% | 24% | 25% | - | 37% |
| ctx_speed_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_speed_median | fast | 0% | 0% | 2% | 0% | 0% | 0% | 75% |
| ctx_speed_median | slow | 20% | 20% | 23% | 21% | 22% | - | 32% |
| ctx_speed_median | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_speed_p90 | fast | 1% | 1% | 10% | 0% | 1% | 0% | 77% |
| ctx_speed_p90 | slow | 27% | 27% | 31% | 28% | 30% | - | 40% |
| ctx_speed_p90 | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_speed_std | fast | 9% | 9% | 34% | 8% | 11% | 5% | 71% |
| ctx_speed_std | slow | 39% | 39% | 45% | 38% | 42% | - | 46% |
| ctx_speed_std | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_straightness | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_straightness | slow | 53% | 53% | 54% | 56% | 96% | - | 37% |
| ctx_turn_abs_mean | fast | 5% | 5% | 9% | 4% | 5% | 3% | 1% |
| ctx_turn_abs_mean | slow | 52% | 52% | 60% | 56% | 62% | - | 49% |
| ctx_turn_abs_p90 | fast | 4% | 4% | 8% | 3% | 2% | 1% | 4% |
| ctx_turn_abs_p90 | slow | 54% | 54% | 64% | 58% | 59% | - | 55% |
| ctx_turn_n_valid | fast | 0% | 0% | 0% | 0% | 2% | 1% | 0% |
| ctx_turn_n_valid | slow | 1% | 1% | 0% | 0% | 0% | - | 0% |
| ctx_turn_n_valid | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_turn_std | fast | 6% | 6% | 14% | 5% | 4% | 3% | 6% |
| ctx_turn_std | slow | 47% | 47% | 57% | 49% | 47% | - | 45% |
| flagellum_complete_frac | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| flagellum_complete_frac | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| flagellum_len_cv | fast | 6% | 0% | 8% | 7% | 31% | 6% | 8% |
| flagellum_len_cv | slow | 23% | 2% | 21% | 20% | 57% | - | 21% |
| flagellum_len_cv | still | 53% | 10% | 51% | 54% | 82% | - | 53% |
| flagellum_len_mean | fast | 3% | 3% | 7% | 6% | 6% | 6% | 7% |
| flagellum_len_mean | slow | 9% | 9% | 9% | 8% | 8% | - | 9% |
| flagellum_len_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| flagellum_len_std | fast | 8% | 6% | 13% | 12% | 63% | 8% | 13% |
| flagellum_len_std | slow | 67% | 17% | 70% | 69% | 100% | - | 70% |
| flagellum_len_std | still | 82% | 64% | 80% | 83% | 100% | - | 81% |
| immotile_frac | fast | 9% | 9% | 12% | 5% | 15% | 7% | 14% |
| immotile_frac | slow | 64% | 64% | 68% | 64% | 48% | - | 58% |
| immotile_frac | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| inst_amp_asym | fast | 10% | 10% | 15% | 10% | 13% | 9% | 10% |
| inst_amp_asym | fast, resolvable | 3% | 3% | 10% | 4% | 8% | 2% | 4% |
| inst_amp_asym | slow | 15% | 14% | 18% | 16% | 23% | - | 18% |
| inst_amp_asym | slow, resolvable | 4% | 3% | 5% | 7% | 12% | - | 5% |
| inst_amp_asym | still | 41% | 0% | 39% | 38% | 51% | - | 44% |
| inst_amp_mean | fast | 10% | 10% | 51% | 12% | 17% | 12% | 13% |
| inst_amp_mean | fast, resolvable | 1% | 1% | 43% | 0% | 4% | 2% | 1% |
| inst_amp_mean | slow | 25% | 23% | 25% | 25% | 33% | - | 25% |
| inst_amp_mean | slow, resolvable | 4% | 4% | 4% | 8% | 15% | - | 6% |
| inst_amp_mean | still | 52% | 44% | 48% | 49% | 88% | - | 52% |
| inst_amp_para | fast | 27% | 27% | 54% | 27% | 37% | 28% | 28% |
| inst_amp_para | fast, resolvable | 16% | 16% | 47% | 15% | 27% | 18% | 16% |
| inst_amp_para | slow | 16% | 15% | 19% | 17% | 27% | - | 17% |
| inst_amp_para | slow, resolvable | 8% | 6% | 10% | 4% | 19% | - | 7% |
| inst_amp_para | still | 10% | 0% | 8% | 6% | 25% | - | 6% |
| inst_angle_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| inst_angle_mean | fast, resolvable | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| inst_angle_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| inst_angle_mean | slow, resolvable | 0% | 0% | 0% | 0% | 0% | - | 0% |
| inst_angle_mean | still | 0% | 0% | 0% | 0% | 6% | - | 0% |
| inst_angle_sd | fast | 0% | 0% | 0% | 0% | 5% | 0% | 0% |
| inst_angle_sd | fast, resolvable | 0% | 0% | 0% | 0% | 6% | 0% | 0% |
| inst_angle_sd | slow | 1% | 1% | 1% | 1% | 8% | - | 1% |
| inst_angle_sd | slow, resolvable | 0% | 1% | 0% | 0% | 8% | - | 0% |
| inst_angle_sd | still | 34% | 4% | 39% | 38% | 62% | - | 38% |
| inst_curvature_mean | fast | 28% | 33% | 38% | 35% | 51% | 29% | 35% |
| inst_curvature_mean | fast, resolvable | 18% | 24% | 27% | 24% | 43% | 21% | 24% |
| inst_curvature_mean | slow | 34% | 38% | 31% | 32% | 38% | - | 32% |
| inst_curvature_mean | slow, resolvable | 10% | 16% | 5% | 6% | 17% | - | 6% |
| inst_curvature_mean | still | 14% | 19% | 28% | 27% | 44% | - | 26% |
| inst_freq_hz | fast | 2% | 0% | 8% | 1% | 1% | 1% | 1% |
| inst_freq_hz | fast, resolvable | 2% | 0% | 5% | 1% | 1% | 2% | 1% |
| inst_freq_hz | slow | 9% | 18% | 10% | 8% | 16% | - | 9% |
| inst_freq_hz | slow, resolvable | 6% | 10% | 8% | 1% | 12% | - | 7% |
| inst_freq_sd_hz | fast | 0% | 1% | 1% | 1% | 4% | 0% | 0% |
| inst_freq_sd_hz | fast, resolvable | 0% | 1% | 1% | 1% | 4% | 0% | 1% |
| inst_freq_sd_hz | slow | 9% | 16% | 8% | 12% | 18% | - | 10% |
| inst_freq_sd_hz | slow, resolvable | 6% | 9% | 7% | 6% | 14% | - | 6% |
| inst_phase_asym | fast | 11% | 11% | 31% | 11% | 13% | 10% | 12% |
| inst_phase_asym | fast, resolvable | 1% | 1% | 19% | 1% | 2% | 1% | 1% |
| inst_phase_asym | slow | 39% | 38% | 38% | 37% | 44% | - | 38% |
| inst_phase_asym | slow, resolvable | 14% | 11% | 14% | 12% | 23% | - | 16% |
| inst_phase_para | fast | 26% | 27% | 39% | 24% | 24% | 22% | 23% |
| inst_phase_para | fast, resolvable | 27% | 26% | 39% | 24% | 23% | 21% | 22% |
| inst_phase_para | slow | 23% | 21% | 29% | 22% | 27% | - | 24% |
| inst_phase_para | slow, resolvable | 15% | 11% | 17% | 12% | 23% | - | 19% |
| inst_phase_slope | fast | 11% | 11% | 32% | 11% | 13% | 10% | 12% |
| inst_phase_slope | fast, resolvable | 2% | 2% | 21% | 2% | 3% | 1% | 2% |
| inst_phase_slope | slow | 34% | 34% | 32% | 33% | 39% | - | 31% |
| inst_phase_slope | slow, resolvable | 11% | 12% | 11% | 12% | 21% | - | 14% |
| inst_wavelength_px | fast | 2% | 1% | 5% | 2% | 5% | 1% | 3% |
| inst_wavelength_px | fast, resolvable | 2% | 2% | 4% | 2% | 5% | 1% | 4% |
| inst_wavelength_px | slow | 11% | 6% | 8% | 12% | 14% | - | 9% |
| inst_wavelength_px | slow, resolvable | 2% | 1% | 1% | 4% | 5% | - | 3% |
| kpt_conf_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| kpt_conf_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| kpt_conf_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| net_displacement | fast | 2% | 2% | 2% | 2% | 2% | 2% | 70% |
| net_displacement | slow | 18% | 18% | 18% | 19% | 20% | - | 28% |
| net_displacement | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| path_length | fast | 0% | 0% | 3% | 0% | 1% | 0% | 75% |
| path_length | slow | 19% | 19% | 21% | 21% | 21% | - | 30% |
| path_length | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| present_frac | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| present_frac | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| radius_gyration | fast | 12% | 12% | 11% | 12% | 13% | 17% | 76% |
| radius_gyration | slow | 22% | 22% | 23% | 23% | 26% | - | 31% |
| radius_gyration | still | 0% | 0% | 0% | 0% | 91% | - | 0% |
| shape_elongation | fast | 9% | 8% | 14% | 13% | 25% | 9% | 13% |
| shape_elongation | slow | 0% | 0% | 0% | 0% | 1% | - | 0% |
| shape_elongation | still | 11% | 9% | 11% | 16% | 25% | - | 17% |
| shape_extent_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_extent_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_extent_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_extent_std | fast | 0% | 0% | 0% | 0% | 2% | 0% | 0% |
| shape_extent_std | slow | 0% | 0% | 0% | 0% | 5% | - | 0% |
| shape_extent_std | still | 4% | 3% | 6% | 7% | 98% | - | 5% |
| shape_pc1_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_pc1_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_pc1_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_pc2_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_pc2_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_pc2_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_max | fast | 1% | 1% | 12% | 0% | 1% | 0% | 77% |
| speed_max | slow | 25% | 25% | 28% | 25% | 27% | - | 36% |
| speed_max | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_mean | fast | 0% | 0% | 4% | 0% | 0% | 0% | 75% |
| speed_mean | slow | 18% | 18% | 23% | 20% | 20% | - | 29% |
| speed_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_median | fast | 0% | 0% | 3% | 0% | 0% | 0% | 75% |
| speed_median | slow | 20% | 20% | 24% | 21% | 22% | - | 31% |
| speed_median | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_p90 | fast | 0% | 0% | 5% | 0% | 0% | 0% | 76% |
| speed_p90 | slow | 23% | 23% | 26% | 25% | 26% | - | 35% |
| speed_p90 | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_std | fast | 4% | 4% | 21% | 3% | 3% | 1% | 52% |
| speed_std | slow | 36% | 36% | 41% | 36% | 39% | - | 43% |
| speed_std | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| straightness | fast | 0% | 0% | 0% | 0% | 1% | 1% | 1% |
| straightness | slow | 54% | 54% | 58% | 57% | 82% | - | 41% |
| tip_angle_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| tip_angle_std | slow | 1% | 1% | 0% | 1% | 7% | - | 1% |
| tip_angle_std | still | 21% | 0% | 46% | 48% | 50% | - | 48% |
| turn_abs_mean | fast | 4% | 4% | 8% | 3% | 3% | 2% | 1% |
| turn_abs_mean | slow | 52% | 52% | 58% | 54% | 65% | - | 45% |
| turn_abs_p90 | fast | 3% | 3% | 6% | 3% | 2% | 1% | 4% |
| turn_abs_p90 | slow | 56% | 56% | 63% | 57% | 66% | - | 53% |
| turn_n_valid | fast | 0% | 0% | 0% | 0% | 2% | 1% | 0% |
| turn_n_valid | slow | 1% | 1% | 0% | 1% | 0% | - | 0% |
| turn_n_valid | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| turn_std | fast | 5% | 5% | 13% | 4% | 3% | 3% | 5% |
| turn_std | slow | 43% | 43% | 51% | 44% | 49% | - | 41% |
| wave_amp_asym | fast | 15% | 13% | 13% | 13% | 18% | 14% | 15% |
| wave_amp_asym | fast, resolvable | 8% | 6% | 8% | 8% | 14% | 8% | 9% |
| wave_amp_asym | slow | 17% | 17% | 16% | 21% | 24% | - | 17% |
| wave_amp_asym | slow, resolvable | 10% | 6% | 9% | 9% | 15% | - | 9% |
| wave_amp_asym | still | 47% | 8% | 48% | 48% | 57% | - | 51% |
| wave_amp_integral | fast | 25% | 26% | 35% | 25% | 37% | 31% | 29% |
| wave_amp_integral | fast, resolvable | 14% | 15% | 25% | 13% | 26% | 22% | 17% |
| wave_amp_integral | slow | 29% | 31% | 25% | 31% | 32% | - | 31% |
| wave_amp_integral | slow, resolvable | 11% | 11% | 13% | 10% | 17% | - | 15% |
| wave_amp_integral | still | 28% | 0% | 35% | 31% | 68% | - | 31% |
| wave_amp_mean | fast | 22% | 20% | 26% | 19% | 34% | 29% | 26% |
| wave_amp_mean | fast, resolvable | 12% | 10% | 17% | 7% | 22% | 20% | 14% |
| wave_amp_mean | slow | 30% | 29% | 22% | 33% | 34% | - | 29% |
| wave_amp_mean | slow, resolvable | 14% | 9% | 14% | 10% | 24% | - | 16% |
| wave_amp_mean | still | 61% | 24% | 79% | 75% | 86% | - | 68% |
| wave_amp_para | fast | 41% | 38% | 37% | 36% | 56% | 45% | 40% |
| wave_amp_para | fast, resolvable | 32% | 28% | 26% | 26% | 49% | 37% | 30% |
| wave_amp_para | slow | 25% | 16% | 25% | 24% | 38% | - | 24% |
| wave_amp_para | slow, resolvable | 16% | 7% | 14% | 13% | 30% | - | 13% |
| wave_amp_para | still | 35% | 1% | 26% | 21% | 30% | - | 22% |
| wave_angular_amp | fast | 22% | 28% | 31% | 17% | 49% | 21% | 25% |
| wave_angular_amp | fast, resolvable | 15% | 21% | 25% | 10% | 47% | 15% | 18% |
| wave_angular_amp | slow | 28% | 37% | 33% | 23% | 37% | - | 26% |
| wave_angular_amp | slow, resolvable | 22% | 35% | 33% | 22% | 35% | - | 21% |
| wave_angular_amp | still | 75% | 76% | 86% | 70% | 86% | - | 83% |
| wave_disp_amp_max | fast | 0% | 0% | 0% | 0% | 18% | 0% | 0% |
| wave_disp_amp_max | fast, resolvable | 0% | 0% | 0% | 0% | 16% | 0% | 0% |
| wave_disp_amp_max | slow | 0% | 0% | 0% | 0% | 11% | - | 0% |
| wave_disp_amp_max | slow, resolvable | 0% | 0% | 0% | 0% | 6% | - | 0% |
| wave_disp_amp_max | still | 2% | 0% | 2% | 0% | 30% | - | 0% |
| wave_disp_amp_mean | fast | 0% | 0% | 0% | 0% | 20% | 0% | 0% |
| wave_disp_amp_mean | fast, resolvable | 0% | 0% | 0% | 0% | 20% | 0% | 0% |
| wave_disp_amp_mean | slow | 1% | 0% | 0% | 0% | 14% | - | 0% |
| wave_disp_amp_mean | slow, resolvable | 0% | 0% | 0% | 0% | 12% | - | 1% |
| wave_disp_amp_mean | still | 0% | 0% | 2% | 0% | 48% | - | 0% |
| wave_disp_amp_tip | fast | 1% | 0% | 0% | 0% | 25% | 1% | 0% |
| wave_disp_amp_tip | fast, resolvable | 1% | 0% | 0% | 0% | 24% | 1% | 1% |
| wave_disp_amp_tip | slow | 1% | 0% | 0% | 0% | 9% | - | 0% |
| wave_disp_amp_tip | slow, resolvable | 0% | 0% | 0% | 0% | 5% | - | 0% |
| wave_disp_amp_tip | still | 2% | 0% | 2% | 0% | 26% | - | 0% |
| wave_fit_error | fast | 26% | 22% | 69% | 19% | 52% | 43% | 31% |
| wave_fit_error | fast, resolvable | 26% | 23% | 72% | 20% | 54% | 45% | 29% |
| wave_fit_error | slow | 12% | 14% | 15% | 6% | 12% | - | 8% |
| wave_fit_error | slow, resolvable | 13% | 18% | 16% | 2% | 15% | - | 8% |
| wave_fit_error | still | 38% | 43% | 33% | 27% | 44% | - | 31% |
| wave_flow | fast | 7% | 16% | 35% | 22% | 30% | 10% | 8% |
| wave_flow | fast, resolvable | 7% | 19% | 33% | 25% | 33% | 9% | 9% |
| wave_flow | slow | 75% | 82% | 55% | 89% | 91% | - | 74% |
| wave_flow | slow, resolvable | 70% | 82% | 50% | 85% | 94% | - | 71% |
| wave_flow_coherence | fast | 6% | 18% | 36% | 22% | 28% | 10% | 8% |
| wave_flow_coherence | fast, resolvable | 7% | 20% | 33% | 25% | 30% | 9% | 8% |
| wave_flow_coherence | slow | 79% | 86% | 60% | 94% | 94% | - | 80% |
| wave_flow_coherence | slow, resolvable | 76% | 88% | 57% | 93% | 97% | - | 76% |
| wave_freq_central_hz | fast | 2% | 0% | 6% | 1% | 7% | 8% | 3% |
| wave_freq_central_hz | fast, resolvable | 2% | 0% | 5% | 0% | 6% | 7% | 2% |
| wave_freq_central_hz | slow | 15% | 9% | 13% | 36% | 29% | - | 13% |
| wave_freq_central_hz | slow, resolvable | 10% | 4% | 10% | 24% | 23% | - | 10% |
| wave_freq_distal_hz | fast | 5% | 0% | 13% | 4% | 18% | 15% | 5% |
| wave_freq_distal_hz | fast, resolvable | 4% | 1% | 12% | 3% | 16% | 14% | 5% |
| wave_freq_distal_hz | slow | 17% | 11% | 8% | 36% | 28% | - | 16% |
| wave_freq_distal_hz | slow, resolvable | 13% | 5% | 4% | 23% | 22% | - | 14% |
| wave_freq_dominance | fast | 48% | 56% | 95% | 34% | 65% | 70% | 52% |
| wave_freq_dominance | fast, resolvable | 47% | 56% | 96% | 32% | 64% | 68% | 51% |
| wave_freq_dominance | slow | 29% | 17% | 64% | 35% | 41% | - | 25% |
| wave_freq_dominance | slow, resolvable | 32% | 16% | 60% | 28% | 48% | - | 30% |
| wave_freq_dominance | still | 58% | 1% | 30% | 82% | 84% | - | 59% |
| wave_freq_drift_hz | fast | 11% | 7% | 16% | 20% | 25% | 8% | 9% |
| wave_freq_drift_hz | fast, resolvable | 12% | 7% | 17% | 21% | 24% | 9% | 8% |
| wave_freq_drift_hz | slow | 10% | 10% | 12% | 19% | 3% | - | 9% |
| wave_freq_drift_hz | slow, resolvable | 2% | 3% | 0% | 7% | 3% | - | 3% |
| wave_freq_hz | fast | 3% | 1% | 9% | 3% | 13% | 10% | 5% |
| wave_freq_hz | fast, resolvable | 3% | 1% | 8% | 3% | 13% | 9% | 5% |
| wave_freq_hz | slow | 14% | 8% | 11% | 35% | 25% | - | 14% |
| wave_freq_hz | slow, resolvable | 10% | 3% | 6% | 23% | 19% | - | 10% |
| wave_freq_proximal_hz | fast | 7% | 1% | 16% | 5% | 22% | 19% | 9% |
| wave_freq_proximal_hz | fast, resolvable | 8% | 1% | 17% | 5% | 22% | 20% | 9% |
| wave_freq_proximal_hz | slow | 18% | 15% | 16% | 38% | 31% | - | 16% |
| wave_freq_proximal_hz | slow, resolvable | 15% | 10% | 14% | 24% | 26% | - | 12% |
| wave_freq_track_sd_hz | fast | 4% | 2% | 3% | 1% | 12% | 6% | 6% |
| wave_freq_track_sd_hz | fast, resolvable | 4% | 2% | 1% | 0% | 10% | 5% | 6% |
| wave_freq_track_sd_hz | slow | 4% | 13% | 1% | 11% | 10% | - | 6% |
| wave_freq_track_sd_hz | slow, resolvable | 2% | 8% | 1% | 3% | 10% | - | 4% |
| wave_interp_frac | fast | 30% | 11% | 36% | 32% | 79% | 30% | 35% |
| wave_interp_frac | fast, resolvable | 30% | 10% | 35% | 27% | 77% | 29% | 32% |
| wave_interp_frac | slow | 65% | 35% | 72% | 52% | 89% | - | 67% |
| wave_interp_frac | slow, resolvable | 67% | 38% | 70% | 56% | 88% | - | 66% |
| wave_interp_frac | still | 78% | 46% | 82% | 73% | 84% | - | 82% |
| wave_length_px | fast | 0% | 1% | 0% | 1% | 0% | 1% | 1% |
| wave_length_px | fast, resolvable | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| wave_length_px | slow | 6% | 8% | 7% | 4% | 28% | - | 5% |
| wave_length_px | slow, resolvable | 0% | 0% | 0% | 1% | 33% | - | 0% |
| wave_length_px | still | 0% | 0% | 0% | 1% | 26% | - | 0% |
| wave_phase_asym | fast | 12% | 11% | 34% | 11% | 18% | 11% | 12% |
| wave_phase_asym | fast, resolvable | 2% | 1% | 22% | 1% | 8% | 2% | 2% |
| wave_phase_asym | slow | 45% | 38% | 46% | 44% | 55% | - | 43% |
| wave_phase_asym | slow, resolvable | 22% | 12% | 26% | 18% | 35% | - | 24% |
| wave_phase_cycles | fast | 12% | 12% | 16% | 10% | 15% | 10% | 11% |
| wave_phase_cycles | fast, resolvable | 2% | 2% | 6% | 2% | 5% | 1% | 1% |
| wave_phase_cycles | slow | 41% | 37% | 36% | 41% | 47% | - | 38% |
| wave_phase_cycles | slow, resolvable | 15% | 11% | 12% | 16% | 23% | - | 15% |
| wave_phase_para | fast | 29% | 30% | 37% | 24% | 38% | 24% | 25% |
| wave_phase_para | fast, resolvable | 28% | 29% | 38% | 24% | 39% | 24% | 25% |
| wave_phase_para | slow | 26% | 22% | 25% | 28% | 41% | - | 25% |
| wave_phase_para | slow, resolvable | 22% | 14% | 22% | 22% | 40% | - | 19% |
| wave_phase_rsq | fast | 16% | 17% | 33% | 17% | 34% | 18% | 18% |
| wave_phase_rsq | fast, resolvable | 15% | 17% | 34% | 19% | 36% | 18% | 19% |
| wave_phase_rsq | slow | 35% | 29% | 44% | 40% | 45% | - | 35% |
| wave_phase_rsq | slow, resolvable | 25% | 19% | 35% | 28% | 35% | - | 25% |
| wave_phase_slope | fast | 12% | 11% | 34% | 12% | 21% | 12% | 13% |
| wave_phase_slope | fast, resolvable | 3% | 2% | 22% | 3% | 11% | 4% | 3% |
| wave_phase_slope | slow | 43% | 36% | 41% | 43% | 53% | - | 39% |
| wave_phase_slope | slow, resolvable | 22% | 13% | 23% | 19% | 34% | - | 21% |
| wave_resolvable_hz | fast | 7% | 0% | 1% | 24% | 32% | 7% | 9% |
| wave_resolvable_hz | fast, resolvable | 9% | 0% | 0% | 26% | 36% | 8% | 11% |
| wave_resolvable_hz | slow | 41% | 3% | 13% | 64% | 73% | - | 39% |
| wave_resolvable_hz | slow, resolvable | 45% | 1% | 17% | 59% | 72% | - | 45% |
| wave_resolvable_hz | still | 55% | 2% | 34% | 80% | 79% | - | 56% |
| wave_speed_px_s | fast | 21% | 21% | 50% | 22% | 38% | 27% | 26% |
| wave_speed_px_s | fast, resolvable | 13% | 12% | 44% | 15% | 33% | 21% | 18% |
| wave_speed_px_s | slow | 30% | 22% | 30% | 38% | 44% | - | 28% |
| wave_speed_px_s | slow, resolvable | 16% | 5% | 18% | 19% | 32% | - | 18% |
| wave_static_asym | fast | 0% | 0% | 0% | 0% | 3% | 0% | 0% |
| wave_static_asym | fast, resolvable | 0% | 0% | 0% | 0% | 4% | 1% | 0% |
| wave_static_asym | slow | 10% | 3% | 2% | 13% | 22% | - | 8% |
| wave_static_asym | slow, resolvable | 10% | 1% | 1% | 11% | 24% | - | 8% |
| wave_static_asym | still | 30% | 0% | 12% | 23% | 24% | - | 18% |
| wave_static_mean | fast | 0% | 0% | 0% | 0% | 2% | 0% | 0% |
| wave_static_mean | fast, resolvable | 0% | 0% | 0% | 0% | 2% | 0% | 0% |
| wave_static_mean | slow | 1% | 1% | 0% | 1% | 4% | - | 0% |
| wave_static_mean | slow, resolvable | 0% | 0% | 0% | 0% | 5% | - | 0% |
| wave_static_mean | still | 4% | 0% | 12% | 12% | 22% | - | 5% |
| wave_static_para | fast | 2% | 0% | 2% | 3% | 8% | 2% | 2% |
| wave_static_para | fast, resolvable | 2% | 0% | 2% | 3% | 10% | 2% | 2% |
| wave_static_para | slow | 12% | 4% | 6% | 16% | 21% | - | 9% |
| wave_static_para | slow, resolvable | 10% | 2% | 4% | 12% | 20% | - | 6% |
| wave_static_para | still | 15% | 0% | 4% | 33% | 43% | - | 22% |
| wave_wavelength_px | fast | 4% | 3% | 7% | 3% | 8% | 4% | 6% |
| wave_wavelength_px | fast, resolvable | 3% | 3% | 6% | 3% | 8% | 4% | 6% |
| wave_wavelength_px | slow | 20% | 13% | 21% | 21% | 28% | - | 20% |
| wave_wavelength_px | slow, resolvable | 8% | 2% | 9% | 7% | 20% | - | 10% |
| wave_wavelength_ratio | fast | 5% | 4% | 8% | 4% | 10% | 6% | 7% |
| wave_wavelength_ratio | fast, resolvable | 5% | 5% | 8% | 4% | 10% | 6% | 8% |
| wave_wavelength_ratio | slow | 21% | 13% | 22% | 21% | 27% | - | 21% |
| wave_wavelength_ratio | slow, resolvable | 12% | 5% | 12% | 8% | 21% | - | 13% |
| wave_window_frames | fast | 17% | 2% | 21% | 3% | 55% | 15% | 20% |
| wave_window_frames | fast, resolvable | 19% | 2% | 21% | 3% | 59% | 17% | 22% |
| wave_window_frames | slow | 70% | 17% | 58% | 49% | 94% | - | 70% |
| wave_window_frames | slow, resolvable | 69% | 14% | 65% | 48% | 93% | - | 67% |
| wave_window_frames | still | 66% | 12% | 65% | 20% | 84% | - | 72% |
| wave_xy_fit_error | fast | 12% | 13% | 30% | 10% | 37% | 21% | 15% |
| wave_xy_fit_error | fast, resolvable | 13% | 14% | 34% | 9% | 41% | 22% | 16% |
| wave_xy_fit_error | slow | 11% | 8% | 8% | 6% | 17% | - | 7% |
| wave_xy_fit_error | slow, resolvable | 10% | 10% | 9% | 5% | 20% | - | 6% |
| wave_xy_fit_error | still | 29% | 25% | 26% | 40% | 62% | - | 44% |
