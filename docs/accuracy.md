# Accuracy of every clip feature

10568 clips of 0.5 s from 491 cells, real noise, 100 fps, 0.325 um/px. Measured with jitter and dropouts unless marked; clean = noise-free keypoints; line = a centerline track. Bias: median error (rel = measured / true - 1). p90: 90th percentile of the absolute error, with its 5-95% interval over resampled cells. CCC: Lin's concordance with the truth over the clips of that beat type. R: share of the real within-behaviour spread not taken up by the error (1 - (error sd / real sd)^2, both robust, so rare gross errors do not show). Off: share of clips whose error exceeds the real within-behaviour sd. Both put the error in the real clips' units first, and judge a wave_* column by the real spread of its inst_* counterpart where there is one. Resolvable: at least 2.5 beat cycles in the spectral window and a wavelength of at least 2.5 keypoint spacings. Range: the spread of the truth over the spread of the error (robust; log scale for relative errors); below 1 the simulator holds the value too fixed to test it, so the row shows the error size only and no CCC. Sim/real: the spread of the truth over the real within-behaviour spread.

## What has a truth

Per beat type, judged on the fast and slow clips, or on their resolvable waves where marked. Still cells hold every beat value at 0, so their rows show the error size only. Context columns follow their own columns.

- Tested, against a truth independent of the pipeline that the simulator varies at least as much as the error: area_mean, area_std, aspect_mean, aspect_std, body_displacement_per_len, body_net_rotation_speed, body_rotation_speed, flagellum_len_mean, inst_amp_asym, inst_amp_mean, inst_amp_para, inst_angle_mean, inst_angle_sd, inst_curvature_mean, inst_direction, inst_freq_hz, inst_freq_sd_hz, inst_phase_asym, inst_phase_slope, inst_wavelength_px, net_displacement, path_length, radius_gyration, speed_mean, speed_median, speed_p90, straightness (fast), tip_angle_std, wave_amp_asym, wave_amp_integral, wave_amp_mean, wave_angular_amp, wave_disp_amp_max, wave_disp_amp_mean, wave_disp_amp_tip, wave_freq_central_hz, wave_freq_distal_hz, wave_freq_drift_hz, wave_freq_hz, wave_freq_proximal_hz, wave_freq_track_sd_hz, wave_length_px, wave_phase_asym, wave_phase_cycles, wave_phase_slope, wave_speed_px_s, wave_static_asym, wave_static_mean, wave_static_para, wave_wavelength_px, wave_wavelength_ratio.
- Error size only, the truth is independent but the simulator holds it too fixed: straightness (slow), wave_phase_rsq.
- Own analysis, the truth is the same analysis of the exact flagellum or the noise-free keypoints, so the row shows what noise does, not whether the value is right: body_len_mean, inst_flow, shape_elongation, shape_extent_mean, shape_extent_std, shape_pc1_mean, shape_pc2_mean, wave_bad_window, wave_censored, wave_fit_error, wave_resolvable_hz, wave_window_frames, wave_xy_fit_error.
- No truth: inst_confident_frac, inst_excess, inst_uncertain, wave_excess; what was fed in: conf_mean, conf_std, flagellum_complete_frac, kpt_conf_mean, present_frac, wave_interp_frac.

## Measured against true

Each point is a clip of the first run (491 cells, real noise, 100 fps, 0.325 um/px): the value measured with the noise against the truth, coloured by beat. The grey line is equality. Only columns with a tested truth are drawn; directions and flags are scored as a share right in the tables. "no test" names the beats a panel does not test, "outside" the share of clips beyond its axes. Movies of example cells are on the [measurements](measurements.md#against-the-simulator) page.

### beat (inst_*)

![beat (inst_*)](img/accuracy/scatter_beat.png)

### beat (inst_*), resolvable waves

![beat (inst_*), resolvable waves](img/accuracy/scatter_beat_resolvable.png)

### waveform (wave_*)

![waveform (wave_*)](img/accuracy/scatter_waveform.png)

### waveform (wave_*), resolvable waves

![waveform (wave_*), resolvable waves](img/accuracy/scatter_waveform_resolvable.png)

### movement and body

![movement and body](img/accuracy/scatter_movement.png)

## beat

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | range | CCC [5-95%] | sim/real | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inst_amp_asym | exact angle | fast | 291 | 0.109 | -0.0288 (-0.0154) | 0.152 [0.121-0.19] | 2.7 | 0.66 [0.56-0.74] | 0.62 | 0.95 | 9.7% | 0.0% |
| inst_amp_asym | exact angle | fast, resolvable | 250 | 0.0979 | -0.0233 (-0.0107) | 0.0916 [0.0788-0.11] | 3.4 | 0.84 [0.77-0.88] | 0.61 | 0.97 | 3.2% | 0.0% |
| inst_amp_asym | exact angle | slow | 208 | 0.306 | -0.0774 (-0.057) | 0.397 [0.34-0.473] | 2 | 0.55 [0.43-0.66] | 0.77 | 0.84 | 15.9% | 0.0% |
| inst_amp_asym | exact angle | slow, resolvable | 122 | 0.294 | -0.0471 (-0.024) | 0.206 [0.174-0.236] | 3.4 | 0.81 [0.72-0.89] | 0.81 | 0.94 | 4.7% | 0.0% |
| inst_amp_asym | exact angle | still | 22 | 0 | +0.114 (-) | 0.259 [0.222-0.282] | 0 (error only) | - | 0.00 | 0.35 | 37.4% | 0.0% |
| inst_amp_mean | exact angle | fast | 291 | 0.458 | -4.1% (+0.0%) | 39.7% [31.8%-51.1%] | 7.7 | 0.82 [0.77-0.88] | 1.38 | 0.98 | 9.6% | 0.0% |
| inst_amp_mean | exact angle | fast, resolvable | 250 | 0.423 | -2.9% (+0.4%) | 14.8% [12.7%-17.1%] | 11 | 0.98 [0.97-0.99] | 1.27 | 0.99 | 0.4% | 0.0% |
| inst_amp_mean | exact angle | slow | 208 | 0.441 | -11.4% (-10.5%) | 86.4% [80.0%-90.6%] | 3.2 | 0.71 [0.64-0.77] | 1.44 | 0.76 | 25.3% | 0.0% |
| inst_amp_mean | exact angle | slow, resolvable | 122 | 0.434 | -4.9% (-2.9%) | 39.5% [24.7%-225.9%] | 6.8 | 0.93 [0.90-0.96] | 1.44 | 0.96 | 4.5% | 0.0% |
| inst_amp_mean | exact angle | still | 22 | 0 | - (-) | -  | - | - | 0.00 | 0.53 | 52.5% | 0.0% |
| inst_amp_para | exact angle | fast | 291 | -0.362 | +0.0771 (+0.0522) | 0.36 [0.304-0.397] | 2.9 | 0.63 [0.54-0.71] | 1.53 | 0.73 | 28.0% | 0.0% |
| inst_amp_para | exact angle | fast, resolvable | 250 | -0.342 | +0.0641 (+0.0396) | 0.203 [0.177-0.222] | 4 | 0.84 [0.80-0.87] | 1.58 | 0.85 | 16.5% | 0.0% |
| inst_amp_para | exact angle | slow | 208 | -0.0596 | +0.0694 (+0.0366) | 0.278 [0.231-0.369] | 1 | 0.38 [0.08-0.65] | 0.50 | 0.75 | 18.8% | 0.0% |
| inst_amp_para | exact angle | slow, resolvable | 122 | -0.055 | +0.0456 (+0.0147) | 0.188 [0.159-0.238] | 1.3 | 0.86 [0.77-0.90] | 0.55 | 0.81 | 9.2% | 0.0% |
| inst_amp_para | exact angle | still | 22 | 0 | +0.0166 (-) | 0.155 [0.132-0.177] | 0 (error only) | - | 0.00 | 0.80 | 12.6% | 0.0% |
| inst_angle_mean | exact angle | fast | 291 | 0.292 | +0.000705 (+0.000142) | 0.0446 [0.0409-0.0479] | 12 | 0.99 [0.99-1.00] | 0.51 | 1.00 | 0.0% | 0.0% |
| inst_angle_mean | exact angle | fast, resolvable | 250 | 0.273 | +7.12e-05 (+0.000108) | 0.0483 [0.0444-0.053] | 11 | 0.99 [0.99-1.00] | 0.49 | 1.00 | 0.0% | 0.0% |
| inst_angle_mean | exact angle | slow | 208 | 0.966 | -0.00156 (-0.00288) | 0.119 [0.103-0.136] | 15 | 0.98 [0.96-1.00] | 0.87 | 1.00 | 0.3% | 0.0% |
| inst_angle_mean | exact angle | slow, resolvable | 122 | 0.91 | +0.0044 (-0.000619) | 0.0954 [0.0795-0.11] | 17 | 0.99 [0.99-1.00] | 0.84 | 1.00 | 0.0% | 0.0% |
| inst_angle_mean | exact angle | still | 22 | 1.11 | +0.00497 (-0.00203) | 0.135 [0.106-0.154] | 29 | 1.00 [1.00-1.00] | 2.68 | 0.99 | 0.0% | 0.0% |
| inst_angle_sd | exact angle | fast | 291 | 0.0771 | +0.0149 (+0.000346) | 0.0392 [0.0361-0.0424] | 5.9 | 0.98 [0.98-0.99] | 0.52 | 0.99 | 0.0% | 0.0% |
| inst_angle_sd | exact angle | fast, resolvable | 250 | 0.0962 | +0.0125 (+8.64e-05) | 0.0349 [0.0313-0.038] | 8 | 0.99 [0.98-0.99] | 0.64 | 0.99 | 0.0% | 0.0% |
| inst_angle_sd | exact angle | slow | 208 | 0.0558 | +0.0403 (+0.00146) | 0.173 [0.14-0.203] | 1.3 | 0.48 [0.29-0.73] | 0.12 | 0.99 | 1.1% | 0.0% |
| inst_angle_sd | exact angle | slow, resolvable | 122 | 0.0887 | +0.0323 (+0.00127) | 0.174 [0.138-0.214] | 2.2 | 0.76 [0.61-0.84] | 0.18 | 0.99 | 0.0% | 0.0% |
| inst_angle_sd | exact angle | still | 22 | 2.23e-15 | +0.152 (+2.02e-11) | 0.339 [0.261-0.411] | 5.7e-15 (error only) | - | 0.00 | 0.58 | 33.2% | 0.0% |
| inst_confident_frac | no true value | fast | 291 | - | | | | | | | | |
| inst_confident_frac | no true value | fast, resolvable | 250 | - | | | | | | | | |
| inst_confident_frac | no true value | slow | 208 | - | | | | | | | | |
| inst_confident_frac | no true value | slow, resolvable | 122 | - | | | | | | | | |
| inst_confident_frac | no true value | still | 22 | - | | | | | | | | |
| inst_curvature_mean | exact angle | fast | 291 | 0.0503 | +0.2% (-7.2%) | 91.9% [82.0%-114.6%] | 3.2 | 0.51 [0.40-0.61] | 1.72 | 0.71 | 28.0% | 0.0% |
| inst_curvature_mean | exact angle | fast, resolvable | 250 | 0.0419 | +4.6% (-5.9%) | 93.0% [67.8%-129.6%] | 3.6 | 0.73 [0.65-0.80] | 1.33 | 0.85 | 18.0% | 0.0% |
| inst_curvature_mean | exact angle | slow | 208 | 0.139 | -10.6% (-11.1%) | 75.3% [64.4%-79.8%] | 2.3 | 0.51 [0.38-0.63] | 2.07 | 0.53 | 34.7% | 0.0% |
| inst_curvature_mean | exact angle | slow, resolvable | 122 | 0.103 | -1.9% (-4.8%) | 26.0% [23.3%-31.6%] | 4.7 | 0.92 [0.88-0.96] | 1.79 | 0.87 | 10.0% | 0.0% |
| inst_curvature_mean | exact angle | still | 22 | 0.111 | +1.6% (+1.4%) | 14.8% [10.6%-19.2%] | 10 | 0.96 [0.92-0.99] | 2.63 | 0.95 | 14.8% | 0.0% |
| inst_direction | simulator | fast | 291 | | 89.5% right (91.7%) | | | | | | | 0.0% |
| inst_direction | simulator | fast, resolvable | 250 | | 97.7% right (100.0%) | | | | | | | 0.0% |
| inst_direction | simulator | slow | 208 | | 82.8% right (87.6%) | | | | | | | 0.0% |
| inst_direction | simulator | slow, resolvable | 122 | | 93.4% right (100.0%) | | | | | | | 0.0% |
| inst_direction | simulator | still | 22 | - | | | | | | | | |
| inst_excess | no true value | fast | 291 | - | | | | | | | | |
| inst_excess | no true value | fast, resolvable | 250 | - | | | | | | | | |
| inst_excess | no true value | slow | 208 | - | | | | | | | | |
| inst_excess | no true value | slow, resolvable | 122 | - | | | | | | | | |
| inst_excess | no true value | still | 22 | - | | | | | | | | |
| inst_flow | exact keypoints | fast | 291 | -0.682 | +0.105 (+0) | 0.367 [0.332-0.409] | - | 0.81 [0.75-0.86] | 0.62 | 0.73 | 27.1% | 0.0% |
| inst_flow | exact keypoints | fast, resolvable | 250 | -0.701 | +0.132 (+0) | 0.389 [0.345-0.432] | - | 0.44 [0.37-0.50] | 0.52 | 0.69 | 31.3% | 0.0% |
| inst_flow | exact keypoints | slow | 208 | 0.717 | -0.212 (+0) | 0.681 [0.641-0.737] | - | 0.50 [0.40-0.57] | 0.56 | 0.48 | 39.5% | 0.0% |
| inst_flow | exact keypoints | slow, resolvable | 122 | 0.78 | -0.246 (+0) | 0.734 [0.657-0.801] | - | 0.12 [0.06-0.19] | 0.29 | 0.46 | 41.3% | 0.0% |
| inst_flow | exact keypoints | still | 22 | - | | | | | | | | |
| inst_freq_hz | simulator | fast | 291 | 21.2 | -0.0% (+0.0%) | 1.5% [1.3%-1.7%] | 38 | 0.80 [0.68-0.91] | 0.28 | 1.00 | 1.3% | 0.0% |
| inst_freq_hz | simulator | fast, resolvable | 250 | 20.9 | -0.0% (+0.0%) | 1.6% [1.4%-1.9%] | 34 | 0.77 [0.63-0.90] | 0.27 | 1.00 | 1.5% | 0.0% |
| inst_freq_hz | simulator | slow | 208 | 6.28 | +0.1% (+0.0%) | 41.4% [19.7%-88.2%] | 36 | 0.58 [0.45-0.70] | 1.00 | 1.00 | 10.2% | 0.0% |
| inst_freq_hz | simulator | slow, resolvable | 122 | 7.2 | +0.0% (-0.0%) | 5.2% [2.5%-31.9%] | 33 | 0.50 [0.29-0.75] | 0.84 | 1.00 | 6.3% | 0.0% |
| inst_freq_hz | simulator | still | 22 | - | | | | | | | | |
| inst_freq_sd_hz | simulator | fast | 291 | 0.288 | +0.027 (-0.00172) | 0.138 [0.118-0.16] | 5 | 0.73 [0.53-0.94] | 0.06 | 1.00 | 0.1% | 0.0% |
| inst_freq_sd_hz | simulator | fast, resolvable | 250 | 0.304 | +0.0239 (-0.00192) | 0.131 [0.114-0.161] | 5.4 | 0.70 [0.49-0.93] | 0.06 | 1.00 | 0.1% | 0.0% |
| inst_freq_sd_hz | simulator | slow | 208 | 0.0847 | +0.009 (-0.00506) | 1.94 [0.933-2.65] | 1.6 | -0.00 [-0.01-0.01] | 0.06 | 1.00 | 12.3% | 0.0% |
| inst_freq_sd_hz | simulator | slow, resolvable | 122 | 0.101 | +0.00498 (-0.00511) | 0.687 [0.125-2.11] | 2.3 | -0.01 [-0.02-0.02] | 0.07 | 1.00 | 7.5% | 0.0% |
| inst_freq_sd_hz | simulator | still | 22 | - | | | | | | | | |
| inst_phase_asym | exact angle | fast | 291 | 2.98 | -0.0703 (-0.0188) | 5.07 [1.33-15.1] | 7.1 | -0.17 [-0.28--0.04] | 0.87 | 0.99 | 11.1% | 0.0% |
| inst_phase_asym | exact angle | fast, resolvable | 250 | 2.56 | -0.0282 (-0.00156) | 0.548 [0.466-0.631] | 7.5 | 0.95 [0.93-0.97] | 0.71 | 0.99 | 1.1% | 0.0% |
| inst_phase_asym | exact angle | slow | 208 | -4.97 | +0.458 (+0.243) | 17.8 [16.1-18.7] | 5.2 | -0.14 [-0.17--0.11] | 4.41 | 0.27 | 39.8% | 0.0% |
| inst_phase_asym | exact angle | slow, resolvable | 122 | -3.38 | +0.164 (+0.0421) | 1.3 [0.814-1.96] | 7 | 0.82 [0.72-0.91] | 2.38 | 0.88 | 14.0% | 0.0% |
| inst_phase_asym | exact angle | still | 22 | - | | | | | | | | |
| inst_phase_slope | exact angle | fast | 291 | 0.12 | -0.00337 (-0.000791) | 0.303 [0.073-0.418] | 4.6 | 0.03 [-0.11-0.19] | 0.45 | 0.99 | 11.5% | 0.0% |
| inst_phase_slope | exact angle | fast, resolvable | 250 | 0.109 | -0.0019 (+0.000573) | 0.027 [0.022-0.0299] | 4.4 | 0.76 [0.63-0.87] | 0.33 | 0.99 | 2.1% | 0.0% |
| inst_phase_slope | exact angle | slow | 208 | -0.19 | +0.0145 (+0.00399) | 0.792 [0.56-0.94] | 3.3 | -0.16 [-0.21--0.10] | 1.46 | 0.81 | 34.8% | 0.0% |
| inst_phase_slope | exact angle | slow, resolvable | 122 | -0.154 | +0.00487 (+0.000787) | 0.104 [0.0611-0.247] | 3.6 | 0.23 [-0.09-0.57] | 0.71 | 0.96 | 13.0% | 0.0% |
| inst_phase_slope | exact angle | still | 22 | - | | | | | | | | |
| inst_uncertain | no true value | fast | 291 | - | | | | | | | | |
| inst_uncertain | no true value | fast, resolvable | 250 | - | | | | | | | | |
| inst_uncertain | no true value | slow | 208 | - | | | | | | | | |
| inst_uncertain | no true value | slow, resolvable | 122 | - | | | | | | | | |
| inst_uncertain | no true value | still | 22 | - | | | | | | | | |
| inst_wavelength_px | exact angle | fast | 291 | 52.5 | +2.6% (+0.8%) | 64.8% [47.4%-75.9%] | 6 | 0.66 [0.58-0.75] | 0.27 | 1.00 | 1.6% | 0.0% |
| inst_wavelength_px | exact angle | fast, resolvable | 250 | 57.6 | +1.3% (-0.5%) | 25.6% [21.9%-32.4%] | 5.9 | 0.77 [0.67-0.86] | 0.25 | 1.00 | 1.4% | 0.0% |
| inst_wavelength_px | exact angle | slow | 208 | 33 | +7.5% (+2.3%) | 755.2% [432.4%-1286.2%] | 3.7 | -0.10 [-0.18-0.01] | 0.26 | 0.99 | 11.4% | 0.0% |
| inst_wavelength_px | exact angle | slow, resolvable | 122 | 40.9 | +2.9% (+0.4%) | 56.9% [35.0%-95.0%] | 4.1 | 0.53 [0.35-0.69] | 0.20 | 1.00 | 2.7% | 0.0% |
| inst_wavelength_px | exact angle | still | 22 | - | | | | | | | | |

## waveform

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | range | CCC [5-95%] | sim/real | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave_amp_asym | exact angle | fast | 291 | 0.107 | -0.0545 (-0.0256) | 0.194 [0.165-0.216] | 1.8 | 0.50 [0.42-0.58] | 0.60 | 0.89 | 13.6% | 0.0% |
| wave_amp_asym | exact angle | fast, resolvable | 250 | 0.0988 | -0.0463 (-0.0188) | 0.141 [0.126-0.158] | 2.2 | 0.65 [0.58-0.72] | 0.60 | 0.93 | 7.8% | 0.0% |
| wave_amp_asym | exact angle | slow | 208 | 0.308 | -0.0974 (-0.0637) | 0.394 [0.34-0.454] | 1.7 | 0.60 [0.46-0.70] | 0.77 | 0.80 | 14.3% | 0.6% |
| wave_amp_asym | exact angle | slow, resolvable | 122 | 0.294 | -0.0628 (-0.0344) | 0.248 [0.228-0.276] | 2.6 | 0.81 [0.74-0.85] | 0.81 | 0.90 | 5.5% | 0.9% |
| wave_amp_asym | exact angle | still | 22 | 0 | +0.107 (+1.39e-10) | 0.319 [0.284-0.376] | 0 (error only) | - | 0.00 | 0.38 | 37.4% | 1.5% |
| wave_amp_integral | exact angle | fast | 291 | 17.9 | -10.8% (-8.4%) | 54.8% [46.6%-64.8%] | 5 | 0.68 [0.59-0.76] | 2.01 | 0.84 | 22.2% | 0.0% |
| wave_amp_integral | exact angle | fast, resolvable | 250 | 15.4 | -8.0% (-5.7%) | 37.5% [32.1%-41.0%] | 6.2 | 0.94 [0.92-0.95] | 1.71 | 0.92 | 11.0% | 0.0% |
| wave_amp_integral | exact angle | slow | 208 | 19.3 | -7.4% (-12.4%) | 89.2% [84.1%-121.2%] | 2.9 | 0.67 [0.55-0.76] | 1.54 | 0.77 | 24.2% | 0.6% |
| wave_amp_integral | exact angle | slow, resolvable | 122 | 17.6 | +1.9% (-3.8%) | 97.7% [42.0%-391.8%] | 4.8 | 0.96 [0.94-0.97] | 1.26 | 0.95 | 3.8% | 0.9% |
| wave_amp_integral | exact angle | still | 22 | 0 | - (-) | -  | - | - | 0.00 | 0.93 | 10.1% | 1.5% |
| wave_amp_mean | exact angle | fast | 291 | 0.458 | -15.2% (-8.1%) | 52.6% [46.0%-61.3%] | 3.5 | 0.70 [0.63-0.76] | 1.38 | 0.86 | 16.7% | 0.0% |
| wave_amp_mean | exact angle | fast, resolvable | 250 | 0.423 | -12.8% (-5.6%) | 38.6% [34.3%-41.2%] | 5.1 | 0.88 [0.86-0.91] | 1.25 | 0.92 | 6.5% | 0.0% |
| wave_amp_mean | exact angle | slow | 208 | 0.442 | -11.6% (-10.0%) | 86.1% [81.4%-90.1%] | 2.8 | 0.73 [0.65-0.80] | 1.45 | 0.67 | 23.7% | 0.6% |
| wave_amp_mean | exact angle | slow, resolvable | 122 | 0.438 | -3.9% (-3.6%) | 65.7% [31.0%-274.7%] | 5.2 | 0.92 [0.89-0.94] | 1.42 | 0.92 | 4.8% | 0.9% |
| wave_amp_mean | exact angle | still | 22 | 0 | - (-) | -  | - | - | 0.00 | 0.55 | 57.9% | 1.5% |
| wave_angular_amp | exact angle | fast | 291 | 0.976 | +9.6% (-5.3%) | 81.9% [70.7%-111.1%] | 2.4 | 0.62 [0.55-0.68] | 1.70 | 0.75 | 20.8% | 0.0% |
| wave_angular_amp | exact angle | fast, resolvable | 250 | 0.894 | +14.1% (-3.5%) | 98.2% [67.2%-143.0%] | 3 | 0.73 [0.67-0.80] | 1.68 | 0.84 | 13.1% | 0.0% |
| wave_angular_amp | exact angle | slow | 208 | 0.962 | +22.5% (-7.9%) | 172.2% [121.2%-382.2%] | 1.5 | 0.54 [0.50-0.58] | 1.01 | 0.54 | 29.1% | 0.6% |
| wave_angular_amp | exact angle | slow, resolvable | 122 | 0.939 | +31.4% (-3.9%) | 205.5% [108.5%-893.7%] | 2 | 0.63 [0.58-0.68] | 1.00 | 0.75 | 22.5% | 0.9% |
| wave_angular_amp | exact angle | still | 22 | 5.65e-15 | +15002422267131400.0% (+8590097.9%) | 33437304276219268.0% [25133734446413480.0%-39385734807344272.0%] | 0.42 (error only) | - | 0.00 | 0.53 | 74.7% | 1.5% |
| wave_bad_window | same analysis, exact flagellum | fast | 291 | | 70.2% right (99.6%) | | | | | | | 0.0% |
| wave_bad_window | same analysis, exact flagellum | fast, resolvable | 250 | | 70.0% right (100.0%) | | | | | | | 0.0% |
| wave_bad_window | same analysis, exact flagellum | slow | 208 | | 28.5% right (95.8%) | | | | | | | 0.6% |
| wave_bad_window | same analysis, exact flagellum | slow, resolvable | 122 | | 29.1% right (99.3%) | | | | | | | 0.9% |
| wave_bad_window | same analysis, exact flagellum | still | 22 | | 25.6% right (100.0%) | | | | | | | 1.5% |
| wave_censored | same analysis, exact flagellum | fast | 291 | | 87.3% right (100.0%) | | | | | | | 0.0% |
| wave_censored | same analysis, exact flagellum | fast, resolvable | 250 | | 85.8% right (100.0%) | | | | | | | 0.0% |
| wave_censored | same analysis, exact flagellum | slow | 208 | | 31.9% right (97.4%) | | | | | | | 0.6% |
| wave_censored | same analysis, exact flagellum | slow, resolvable | 122 | | 29.1% right (98.8%) | | | | | | | 0.9% |
| wave_censored | same analysis, exact flagellum | still | 22 | | 45.5% right (27.3%) | | | | | | | 1.5% |
| wave_disp_amp_max | exact angle | fast | 291 | 7.07 | +25.1% (-0.3%) | 104.0% [85.0%-125.5%] | 3.5 | 0.87 [0.85-0.89] | 0.64 | 0.98 | 0.1% | 0.0% |
| wave_disp_amp_max | exact angle | fast, resolvable | 250 | 7.76 | +22.4% (-0.1%) | 95.9% [70.1%-132.5%] | 4 | 0.88 [0.86-0.90] | 0.69 | 0.98 | 0.1% | 0.0% |
| wave_disp_amp_max | exact angle | slow | 208 | 4.48 | +44.1% (+0.5%) | 727.1% [386.7%-949.2%] | 2.2 | 0.73 [0.67-0.77] | 0.49 | 0.97 | 0.5% | 0.6% |
| wave_disp_amp_max | exact angle | slow, resolvable | 122 | 5.65 | +31.7% (+0.2%) | 215.2% [101.1%-360.6%] | 3.1 | 0.80 [0.74-0.83] | 0.49 | 0.98 | 0.2% | 0.9% |
| wave_disp_amp_max | exact angle | still | 22 | 1.14e-13 | +3082298077836202.5% (+2069849.9%) | 6777127105254133.0% [5739462317489963.0%-9528555475595078.0%] | 1.3 | 0.00 [0.00-0.00] | 0.00 | 0.96 | 0.5% | 1.5% |
| wave_disp_amp_mean | exact angle | fast | 291 | 4.01 | +34.2% (+0.6%) | 128.7% [98.6%-159.7%] | 3.2 | 0.82 [0.79-0.84] | 0.56 | 0.98 | 0.2% | 0.0% |
| wave_disp_amp_mean | exact angle | fast, resolvable | 250 | 4.25 | +32.0% (+0.7%) | 129.5% [103.6%-160.5%] | 3.7 | 0.83 [0.80-0.85] | 0.66 | 0.98 | 0.2% | 0.0% |
| wave_disp_amp_mean | exact angle | slow | 208 | 2.22 | +50.2% (-0.4%) | 770.1% [433.3%-957.0%] | 2.2 | 0.74 [0.70-0.79] | 0.56 | 0.97 | 0.6% | 0.6% |
| wave_disp_amp_mean | exact angle | slow, resolvable | 122 | 3.07 | +39.9% (+0.0%) | 218.5% [131.3%-386.2%] | 2.7 | 0.78 [0.73-0.82] | 0.51 | 0.98 | 0.4% | 0.9% |
| wave_disp_amp_mean | exact angle | still | 22 | 6.73e-14 | +2914493266707861.5% (+2284077.2%) | 6417990560843960.0% [4494855108133623.5%-8448000929064570.0%] | 1.4 | 0.00 [0.00-0.00] | 0.00 | 0.96 | 0.0% | 1.5% |
| wave_disp_amp_tip | exact angle | fast | 291 | 5.89 | +39.2% (+0.0%) | 210.6% [171.6%-268.8%] | 2.8 | 0.77 [0.73-0.80] | 0.62 | 0.96 | 0.5% | 0.0% |
| wave_disp_amp_tip | exact angle | fast, resolvable | 250 | 6.61 | +34.4% (+0.1%) | 209.9% [169.3%-263.1%] | 3.1 | 0.79 [0.75-0.82] | 0.75 | 0.97 | 0.5% | 0.0% |
| wave_disp_amp_tip | exact angle | slow | 208 | 4.02 | +53.6% (+0.8%) | 884.5% [555.9%-1431.4%] | 1.9 | 0.69 [0.63-0.75] | 0.48 | 0.96 | 0.5% | 0.6% |
| wave_disp_amp_tip | exact angle | slow, resolvable | 122 | 5.22 | +35.5% (+0.3%) | 208.7% [122.9%-347.2%] | 2.7 | 0.78 [0.73-0.83] | 0.42 | 0.97 | 0.0% | 0.9% |
| wave_disp_amp_tip | exact angle | still | 22 | 9.59e-14 | +3830110414673265.0% (+1181690.2%) | 9698956058442510.0% [7908938886413288.0%-17202237558543524.0%] | 1.1 | 0.00 [0.00-0.00] | 0.00 | 0.96 | 0.5% | 1.5% |
| wave_excess | no true value | fast | 291 | - | | | | | | | | |
| wave_excess | no true value | fast, resolvable | 250 | - | | | | | | | | |
| wave_excess | no true value | slow | 208 | - | | | | | | | | |
| wave_excess | no true value | slow, resolvable | 122 | - | | | | | | | | |
| wave_excess | no true value | still | 22 | - | | | | | | | | |
| wave_fit_error | same analysis, exact flagellum | fast | 291 | 0.37 | +0.0501 (-0.000718) | 0.221 [0.189-0.247] | - | 0.73 [0.67-0.78] | 1.08 | 0.83 | 13.1% | 0.0% |
| wave_fit_error | same analysis, exact flagellum | fast, resolvable | 250 | 0.374 | +0.0575 (-0.000367) | 0.222 [0.187-0.26] | - | 0.75 [0.69-0.80] | 1.16 | 0.85 | 12.8% | 0.0% |
| wave_fit_error | same analysis, exact flagellum | slow | 208 | 0.107 | +0.0285 (-0.00226) | 0.163 [0.138-0.203] | - | 0.58 [0.47-0.67] | 0.58 | 0.87 | 8.5% | 0.6% |
| wave_fit_error | same analysis, exact flagellum | slow, resolvable | 122 | 0.12 | +0.0297 (-0.00158) | 0.161 [0.13-0.188] | - | 0.66 [0.59-0.72] | 0.65 | 0.89 | 7.7% | 0.9% |
| wave_fit_error | same analysis, exact flagellum | still | 22 | 0.0222 | +0.115 (+9.08e-06) | 0.564 [0.291-0.696] | - | -0.00 [-0.00--0.00] | 0.00 | 0.69 | 38.3% | 1.5% |
| wave_freq_central_hz | simulator | fast | 291 | 21.3 | -0.1% (+0.0%) | 4.4% [3.8%-5.3%] | 35 | 0.69 [0.57-0.79] | 0.27 | 1.00 | 1.8% | 0.0% |
| wave_freq_central_hz | simulator | fast, resolvable | 250 | 21 | -0.1% (+0.0%) | 4.7% [3.8%-6.1%] | 31 | 0.66 [0.53-0.77] | 0.26 | 1.00 | 1.9% | 0.0% |
| wave_freq_central_hz | simulator | slow | 208 | 6.28 | +0.4% (+0.0%) | 74.7% [53.2%-89.3%] | 9.4 | 0.35 [0.25-0.48] | 1.23 | 0.99 | 13.3% | 0.6% |
| wave_freq_central_hz | simulator | slow, resolvable | 122 | 7.25 | +0.2% (+0.0%) | 42.3% [25.4%-85.1%] | 10 | 0.33 [0.22-0.54] | 1.01 | 0.99 | 9.6% | 0.9% |
| wave_freq_central_hz | simulator | still | 22 | - | | | | | | | | |
| wave_freq_distal_hz | simulator | fast | 291 | 21.3 | -0.1% (+0.0%) | 17.9% [5.7%-55.1%] | 30 | 0.51 [0.43-0.61] | 0.28 | 1.00 | 5.0% | 0.0% |
| wave_freq_distal_hz | simulator | fast, resolvable | 250 | 21 | -0.1% (+0.0%) | 33.6% [6.2%-62.1%] | 26 | 0.48 [0.38-0.61] | 0.27 | 1.00 | 5.2% | 0.0% |
| wave_freq_distal_hz | simulator | slow | 208 | 6.28 | +0.6% (+0.0%) | 115.6% [90.3%-150.7%] | 5.5 | 0.19 [0.10-0.30] | 0.86 | 0.98 | 17.3% | 0.6% |
| wave_freq_distal_hz | simulator | slow, resolvable | 122 | 7.25 | +0.3% (+0.0%) | 68.2% [45.9%-104.4%] | 8.3 | 0.25 [0.09-0.44] | 0.71 | 0.99 | 10.9% | 0.9% |
| wave_freq_distal_hz | simulator | still | 22 | - | | | | | | | | |
| wave_freq_drift_hz | simulator | fast | 291 | 0.721 | +0.0132 (+0.0297) | 0.66 [0.545-0.751] | 4.8 | 0.80 [0.75-0.84] | 2.66 | 0.69 | 29.0% | 10.6% |
| wave_freq_drift_hz | simulator | fast, resolvable | 250 | 0.723 | +0.012 (+0.0293) | 0.705 [0.603-0.799] | 4.3 | 0.78 [0.73-0.83] | 2.70 | 0.62 | 31.0% | 11.2% |
| wave_freq_drift_hz | simulator | slow | 208 | 0.183 | -0.00896 (+0.0155) | 0.44 [0.327-0.63] | 1.9 | 0.29 [0.16-0.47] | 0.46 | 0.92 | 11.9% | 48.7% |
| wave_freq_drift_hz | simulator | slow, resolvable | 122 | 0.199 | -0.012 (+0.0174) | 0.253 [0.165-0.307] | 2.6 | 0.73 [0.57-0.85] | 0.50 | 0.96 | 4.7% | 51.5% |
| wave_freq_drift_hz | simulator | still | 22 | - | | | | | | | | |
| wave_freq_hz | simulator | fast | 291 | 21.3 | -0.1% (+0.0%) | 4.6% [3.7%-5.4%] | 37 | 0.64 [0.52-0.76] | 0.29 | 1.00 | 3.0% | 0.0% |
| wave_freq_hz | simulator | fast, resolvable | 250 | 21 | -0.1% (+0.0%) | 5.1% [4.1%-6.5%] | 32 | 0.59 [0.47-0.71] | 0.27 | 1.00 | 3.5% | 0.0% |
| wave_freq_hz | simulator | slow | 208 | 6.28 | +0.4% (+0.0%) | 80.0% [58.1%-98.5%] | 9.4 | 0.40 [0.28-0.53] | 0.93 | 0.99 | 12.0% | 0.6% |
| wave_freq_hz | simulator | slow, resolvable | 122 | 7.25 | +0.2% (+0.0%) | 43.0% [26.0%-74.4%] | 12 | 0.43 [0.25-0.64] | 0.76 | 1.00 | 7.1% | 0.9% |
| wave_freq_hz | simulator | still | 22 | - | | | | | | | | |
| wave_freq_proximal_hz | simulator | fast | 291 | 21.3 | -0.1% (+0.0%) | 50.0% [9.4%-74.1%] | 30 | 0.43 [0.34-0.51] | 0.32 | 1.00 | 7.5% | 0.0% |
| wave_freq_proximal_hz | simulator | fast, resolvable | 250 | 21 | -0.1% (+0.0%) | 66.7% [38.1%-76.7%] | 25 | 0.37 [0.26-0.46] | 0.30 | 1.00 | 8.6% | 0.0% |
| wave_freq_proximal_hz | simulator | slow | 208 | 6.28 | +0.3% (+0.0%) | 76.3% [62.0%-87.9%] | 6.5 | 0.39 [0.27-0.53] | 0.99 | 0.98 | 13.8% | 0.6% |
| wave_freq_proximal_hz | simulator | slow, resolvable | 122 | 7.25 | +0.2% (+0.0%) | 55.0% [41.7%-78.9%] | 6.8 | 0.26 [0.11-0.47] | 0.81 | 0.99 | 10.5% | 0.9% |
| wave_freq_proximal_hz | simulator | still | 22 | - | | | | | | | | |
| wave_freq_track_sd_hz | simulator | fast | 291 | 0.954 | +0.0563 (+0.0604) | 1.11 [0.895-1.8] | 7.6 | 0.53 [0.42-0.64] | 0.13 | 1.00 | 2.3% | 8.5% |
| wave_freq_track_sd_hz | simulator | fast, resolvable | 250 | 0.954 | +0.0539 (+0.0607) | 1.11 [0.896-1.88] | 7.3 | 0.47 [0.34-0.62] | 0.13 | 1.00 | 2.4% | 8.9% |
| wave_freq_track_sd_hz | simulator | slow | 208 | 0.238 | +0.0318 (+0.0198) | 3.05 [2.1-4.58] | 3.5 | 0.53 [0.37-0.67] | 0.04 | 1.00 | 4.4% | 42.5% |
| wave_freq_track_sd_hz | simulator | slow, resolvable | 122 | 0.276 | +0.027 (+0.0206) | 2.04 [0.178-2.94] | 6.2 | 0.74 [0.60-0.83] | 0.04 | 1.00 | 1.4% | 47.3% |
| wave_freq_track_sd_hz | simulator | still | 22 | - | | | | | | | | |
| wave_interp_frac | input | fast | 291 | 0.0533 | +0.0142 (-) | 0.177 [0.159-0.193] | - | 0.10 [0.08-0.14] | 0.29 | 0.90 | 31.5% | 0.0% |
| wave_interp_frac | input | fast, resolvable | 250 | 0.0533 | +0.0133 (-) | 0.177 [0.159-0.19] | - | 0.10 [0.07-0.13] | 0.29 | 0.91 | 31.3% | 0.0% |
| wave_interp_frac | input | slow | 208 | 0.0533 | +0.0973 (-) | 0.236 [0.218-0.247] | - | 0.04 [0.02-0.05] | 0.35 | -2.36 | 65.8% | 0.6% |
| wave_interp_frac | input | slow, resolvable | 122 | 0.0533 | +0.107 (-) | 0.248 [0.233-0.273] | - | 0.03 [0.01-0.05] | 0.35 | -3.17 | 66.2% | 0.9% |
| wave_interp_frac | input | still | 22 | 0.0533 | +0.133 (-) | 0.256 [0.221-0.273] | - | 0.02 [-0.01-0.05] | 0.49 | -6.63 | 77.4% | 1.5% |
| wave_length_px | simulator | fast | 291 | 54 | +3.2% (-0.0%) | 12.5% [10.2%-13.6%] | 20 | 0.99 [0.99-1.00] | 3.22 | 0.99 | 0.5% | 0.0% |
| wave_length_px | simulator | fast, resolvable | 250 | 48.4 | +3.8% (-0.0%) | 12.8% [10.8%-15.0%] | 22 | 1.00 [1.00-1.00] | 2.80 | 1.00 | 0.0% | 0.0% |
| wave_length_px | simulator | slow | 208 | 53.8 | +4.4% (-0.8%) | 23.0% [18.8%-25.4%] | 9.1 | 0.98 [0.98-0.99] | 4.34 | 0.92 | 5.4% | 0.6% |
| wave_length_px | simulator | slow, resolvable | 122 | 42.6 | +6.8% (-0.3%) | 25.2% [20.8%-29.0%] | 11 | 0.99 [0.99-0.99] | 3.88 | 0.97 | 0.0% | 0.9% |
| wave_length_px | simulator | still | 22 | 31.8 | +8.1% (-0.1%) | 24.9% [19.7%-32.2%] | 8.7 | 0.98 [0.97-0.99] | 1.56 | 0.95 | 0.0% | 1.5% |
| wave_phase_asym | exact angle | fast | 291 | 2.97 | +0.00842 (-0.027) | 5.74 [1.67-15.1] | 6.5 | -0.17 [-0.27--0.01] | 0.86 | 0.98 | 12.2% | 0.0% |
| wave_phase_asym | exact angle | fast, resolvable | 250 | 2.56 | +0.0438 (-0.00106) | 0.599 [0.516-0.689] | 7 | 0.91 [0.88-0.93] | 0.71 | 0.99 | 2.2% | 0.0% |
| wave_phase_asym | exact angle | slow | 208 | -4.97 | +0.43 (+0.141) | 17.9 [15.9-19] | 3.9 | -0.12 [-0.15--0.09] | 4.41 | -0.26 | 42.6% | 0.6% |
| wave_phase_asym | exact angle | slow, resolvable | 122 | -3.38 | +0.0429 (+0.0182) | 1.69 [1.28-2.1] | 5.3 | 0.82 [0.75-0.89] | 2.38 | 0.80 | 19.0% | 0.9% |
| wave_phase_asym | exact angle | still | 22 | - | | | | | | | | |
| wave_phase_cycles | exact angle | fast | 291 | 0.952 | +0.0722 (+0.0536) | 0.925 [0.566-1.22] | 3.2 | 0.50 [0.40-0.63] | 0.98 | 0.91 | 11.4% | 0.0% |
| wave_phase_cycles | exact angle | fast, resolvable | 250 | 0.806 | +0.113 (+0.102) | 0.418 [0.389-0.444] | 2.9 | 0.84 [0.81-0.88] | 0.74 | 0.94 | 2.5% | 0.0% |
| wave_phase_cycles | exact angle | slow | 208 | 1.57 | -0.0974 (-0.0164) | 4.8 [2.84-5.64] | 3.2 | -0.01 [-0.04-0.02] | 3.11 | 0.04 | 37.0% | 0.6% |
| wave_phase_cycles | exact angle | slow, resolvable | 122 | 1.1 | +0.0269 (+0.0522) | 0.409 [0.364-0.485] | 3.8 | 0.87 [0.82-0.91] | 1.68 | 0.82 | 9.7% | 0.9% |
| wave_phase_cycles | exact angle | still | 22 | - | | | | | | | | |
| wave_phase_rsq | exact angle | fast | 291 | 0.99 | -0.0165 (-0.0136) | 0.303 [0.24-0.41] | 0.42 (error only) | - | 0.04 | 0.99 | 11.6% | 0.0% |
| wave_phase_rsq | exact angle | fast, resolvable | 250 | 0.987 | -0.0174 (-0.0127) | 0.288 [0.218-0.356] | 0.42 (error only) | - | 0.04 | 0.99 | 11.1% | 0.0% |
| wave_phase_rsq | exact angle | slow | 208 | 0.998 | -0.0791 (-0.0104) | 0.824 [0.77-0.865] | 0.025 (error only) | - | 0.01 | 0.84 | 33.3% | 0.6% |
| wave_phase_rsq | exact angle | slow, resolvable | 122 | 0.997 | -0.0273 (-0.00723) | 0.727 [0.531-0.819] | 0.085 (error only) | - | 0.01 | 0.98 | 22.8% | 0.9% |
| wave_phase_rsq | exact angle | still | 22 | - | | | | | | | | |
| wave_phase_slope | exact angle | fast | 291 | 0.12 | -0.00395 (-0.00107) | 0.363 [0.138-0.418] | 4.1 | 0.01 [-0.12-0.14] | 0.45 | 0.99 | 13.1% | 0.0% |
| wave_phase_slope | exact angle | fast, resolvable | 250 | 0.109 | -0.00213 (+0.000405) | 0.0368 [0.0288-0.0506] | 4.1 | 0.59 [0.46-0.73] | 0.33 | 0.99 | 3.7% | 0.0% |
| wave_phase_slope | exact angle | slow | 208 | -0.19 | +0.0313 (+0.00391) | 0.788 [0.595-0.916] | 1.9 | -0.17 [-0.21--0.12] | 1.44 | 0.44 | 41.2% | 0.6% |
| wave_phase_slope | exact angle | slow, resolvable | 122 | -0.154 | +0.0101 (-0.00059) | 0.156 [0.101-0.234] | 2.4 | 0.22 [0.04-0.42] | 0.71 | 0.91 | 19.7% | 0.9% |
| wave_phase_slope | exact angle | still | 22 | - | | | | | | | | |
| wave_resolvable_hz | same analysis, exact flagellum | fast | 291 | 3.33 | +0 (+0) | 5.3 [4.01-6.67] | - | 0.00 [-0.00-0.00] | 0.00 | 1.00 | 8.9% | 0.0% |
| wave_resolvable_hz | same analysis, exact flagellum | fast, resolvable | 250 | 3.33 | +0 (+0) | 6.3 [4.86-8.03] | - | -0.00 [-0.00-0.00] | 0.00 | 1.00 | 10.5% | 0.0% |
| wave_resolvable_hz | same analysis, exact flagellum | slow | 208 | 3.33 | +4.73 (+0) | 19.4 [17.5-19.4] | - | -0.00 [-0.00-0.00] | 0.00 | -0.15 | 42.6% | 0.6% |
| wave_resolvable_hz | same analysis, exact flagellum | slow, resolvable | 122 | 3.33 | +4.88 (+0) | 19.4 [16.7-21.7] | - | -0.00 [-0.00-0.00] | 0.00 | -0.22 | 45.3% | 0.9% |
| wave_resolvable_hz | same analysis, exact flagellum | still | 22 | 3.33 | +8.03 (+0) | 24.4 [17.5-24.4] | - | -0.00 [-0.00-0.00] | 0.00 | -2.46 | 54.4% | 1.5% |
| wave_speed_px_s | exact angle | fast | 291 | 1.07e+03 | +2.6% (+0.8%) | 87.5% [70.2%-96.5%] | 5.7 | 0.38 [0.25-0.54] | 1.42 | 0.95 | 15.5% | 0.0% |
| wave_speed_px_s | exact angle | fast, resolvable | 250 | 1.21e+03 | +1.4% (-0.5%) | 40.3% [29.9%-65.0%] | 5.7 | 0.42 [0.25-0.58] | 1.29 | 0.96 | 12.2% | 0.0% |
| wave_speed_px_s | exact angle | slow | 208 | 172 | +26.3% (+2.0%) | 1666.5% [1011.2%-2535.6%] | 2.1 | 0.02 [-0.05-0.10] | 0.35 | 0.96 | 20.2% | 0.6% |
| wave_speed_px_s | exact angle | slow, resolvable | 122 | 273 | +7.0% (-0.3%) | 223.7% [111.1%-466.8%] | 3.1 | 0.21 [0.07-0.40] | 0.31 | 0.99 | 11.2% | 0.9% |
| wave_speed_px_s | exact angle | still | 22 | - | | | | | | | | |
| wave_static_asym | exact angle | fast | 291 | 0.125 | +0.00693 (-1.38e-05) | 0.0747 [0.0647-0.093] | 10 | 0.93 [0.89-0.97] | 0.81 | 0.99 | 1.4% | 0.0% |
| wave_static_asym | exact angle | fast, resolvable | 250 | 0.129 | +0.00692 (-2.62e-05) | 0.0828 [0.0694-0.0996] | 9.7 | 0.93 [0.89-0.96] | 0.78 | 0.99 | 1.3% | 0.0% |
| wave_static_asym | exact angle | slow | 208 | 1.2 | +0.108 (+0.00233) | 0.404 [0.339-0.535] | 5.7 | 0.75 [0.63-0.87] | 1.82 | 0.90 | 10.3% | 0.6% |
| wave_static_asym | exact angle | slow, resolvable | 122 | 1.11 | +0.123 (+0.00135) | 0.421 [0.338-0.558] | 5.8 | 0.71 [0.54-0.86] | 1.75 | 0.91 | 11.5% | 0.9% |
| wave_static_asym | exact angle | still | 22 | 1.87 | +0.135 (-0.0116) | 0.416 [0.331-0.463] | 5.3 | 0.98 [0.96-0.99] | 3.86 | 0.59 | 23.1% | 1.5% |
| wave_static_mean | exact angle | fast | 291 | 0.274 | +0.00344 (-0.00296) | 0.036 [0.0323-0.0401] | 13 | 1.00 [0.99-1.00] | 0.67 | 1.00 | 0.1% | 0.0% |
| wave_static_mean | exact angle | fast, resolvable | 250 | 0.265 | +0.00373 (-0.00301) | 0.0385 [0.034-0.0447] | 13 | 0.99 [0.99-1.00] | 0.66 | 1.00 | 0.1% | 0.0% |
| wave_static_mean | exact angle | slow | 208 | 0.891 | +0.042 (-0.0118) | 0.172 [0.152-0.195] | 8.5 | 0.97 [0.93-0.98] | 1.27 | 0.98 | 1.9% | 0.6% |
| wave_static_mean | exact angle | slow, resolvable | 122 | 0.869 | +0.0476 (-0.011) | 0.178 [0.141-0.216] | 8.3 | 0.97 [0.96-0.98] | 1.14 | 0.98 | 0.8% | 0.9% |
| wave_static_mean | exact angle | still | 22 | 0.993 | +0.074 (-0.0273) | 0.261 [0.189-0.293] | 11 | 0.99 [0.98-0.99] | 4.31 | 0.85 | 6.8% | 1.5% |
| wave_static_para | exact angle | fast | 291 | 0.0171 | +0.000811 (-7.96e-05) | 0.0798 [0.066-0.0933] | 2.1 | 0.72 [0.65-0.78] | 0.28 | 0.98 | 1.9% | 0.0% |
| wave_static_para | exact angle | fast, resolvable | 250 | 0.017 | +0.000524 (-7.85e-05) | 0.0861 [0.0748-0.101] | 2 | 0.69 [0.62-0.75] | 0.27 | 0.98 | 2.1% | 0.0% |
| wave_static_para | exact angle | slow | 208 | 0.305 | +0.0355 (+0.00435) | 0.271 [0.241-0.366] | 3.7 | 0.68 [0.52-0.81] | 1.45 | 0.84 | 12.6% | 0.6% |
| wave_static_para | exact angle | slow, resolvable | 122 | 0.304 | +0.03 (+0.00159) | 0.258 [0.216-0.369] | 3.7 | 0.60 [0.35-0.85] | 1.33 | 0.87 | 11.5% | 0.9% |
| wave_static_para | exact angle | still | 22 | 0.519 | +0.00291 (-0.00966) | 0.228 [0.196-0.264] | 8.1 | 0.97 [0.95-0.98] | 3.87 | 0.73 | 17.8% | 1.5% |
| wave_wavelength_px | exact angle | fast | 291 | 52.6 | +3.0% (+1.0%) | 73.0% [57.7%-91.4%] | 5.5 | 0.60 [0.49-0.71] | 0.28 | 1.00 | 2.7% | 0.0% |
| wave_wavelength_px | exact angle | fast, resolvable | 250 | 57.5 | +1.7% (-0.3%) | 34.5% [27.3%-42.9%] | 5.3 | 0.70 [0.58-0.81] | 0.25 | 1.00 | 2.3% | 0.0% |
| wave_wavelength_px | exact angle | slow | 208 | 33.1 | +16.4% (+2.1%) | 1469.6% [966.0%-2419.2%] | 2.1 | -0.13 [-0.19--0.07] | 0.26 | 0.98 | 18.4% | 0.6% |
| wave_wavelength_px | exact angle | slow, resolvable | 122 | 40.9 | +5.9% (-0.3%) | 152.0% [90.5%-286.1%] | 2.7 | 0.16 [-0.01-0.33] | 0.20 | 1.00 | 8.2% | 0.9% |
| wave_wavelength_px | exact angle | still | 22 | - | | | | | | | | |
| wave_wavelength_ratio | exact angle | fast | 291 | 0.952 | -0.8% (+1.2%) | 77.9% [57.3%-90.3%] | 6.7 | 0.77 [0.71-0.82] | 0.22 | 1.00 | 3.7% | 0.0% |
| wave_wavelength_ratio | exact angle | fast, resolvable | 250 | 1.11 | -2.1% (-0.1%) | 36.2% [27.7%-44.6%] | 7.7 | 0.82 [0.75-0.88] | 0.21 | 1.00 | 4.3% | 0.0% |
| wave_wavelength_ratio | exact angle | slow | 208 | 0.569 | +9.5% (+3.5%) | 1435.9% [964.2%-2237.6%] | 2.8 | 0.11 [0.02-0.21] | 0.16 | 0.99 | 12.3% | 0.6% |
| wave_wavelength_ratio | exact angle | slow, resolvable | 122 | 0.835 | +0.8% (+1.0%) | 111.8% [60.7%-206.9%] | 5.4 | 0.60 [0.48-0.72] | 0.17 | 1.00 | 8.5% | 0.9% |
| wave_wavelength_ratio | exact angle | still | 22 | - | | | | | | | | |
| wave_window_frames | same analysis, exact flagellum | fast | 291 | 75 | +0 (+0) | 46 [41-50] | - | 0.00 [0.00-0.00] | 0.00 | 1.00 | 17.9% | 0.0% |
| wave_window_frames | same analysis, exact flagellum | fast, resolvable | 250 | 75 | +0 (+0) | 49 [45-53] | - | 0.00 [0.00-0.00] | 0.00 | 1.00 | 20.7% | 0.0% |
| wave_window_frames | same analysis, exact flagellum | slow | 208 | 75 | -44 (+0) | 64 [63-64] | - | 0.00 [0.00-0.00] | 0.00 | -0.16 | 69.8% | 0.6% |
| wave_window_frames | same analysis, exact flagellum | slow, resolvable | 122 | 75 | -44.5 (+0) | 64 [62.5-65] | - | 0.00 [0.00-0.00] | 0.00 | -0.16 | 68.8% | 0.9% |
| wave_window_frames | same analysis, exact flagellum | still | 22 | 75 | -53 (+0) | 66 [64-66] | - | 0.00 [0.00-0.00] | 0.00 | 0.60 | 65.3% | 1.5% |
| wave_xy_fit_error | same analysis, exact flagellum | fast | 291 | 0.0472 | +0.00723 (-0.000443) | 0.0411 [0.0358-0.0461] | - | 0.78 [0.73-0.82] | 0.83 | 0.93 | 9.0% | 0.0% |
| wave_xy_fit_error | same analysis, exact flagellum | fast, resolvable | 250 | 0.049 | +0.00826 (-0.000309) | 0.0428 [0.0365-0.0494] | - | 0.78 [0.74-0.83] | 0.88 | 0.94 | 9.7% | 0.0% |
| wave_xy_fit_error | same analysis, exact flagellum | slow | 208 | 0.0366 | +0.0147 (-0.000124) | 0.0826 [0.07-0.0939] | - | 0.37 [0.26-0.52] | 0.43 | 0.92 | 11.4% | 0.6% |
| wave_xy_fit_error | same analysis, exact flagellum | slow, resolvable | 122 | 0.0464 | +0.0124 (-0.000192) | 0.0775 [0.0689-0.0904] | - | 0.47 [0.36-0.57] | 0.50 | 0.89 | 10.3% | 0.9% |
| wave_xy_fit_error | same analysis, exact flagellum | still | 22 | 0.00939 | +0.0357 (-5.88e-12) | 0.124 [0.0764-0.198] | - | 0.16 [0.12-0.17] | 0.25 | 0.69 | 31.3% | 1.5% |

## kinematic

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | range | CCC [5-95%] | sim/real | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| area_mean | exact outline | fast | 291 | 2.66e+03 | +0.0% (+0.0%) | 1.2% [1.2%-1.3%] | 1.6e+02 | 1.00 [1.00-1.00] | 1.37 | 1.00 | 0.0% | 0.0% |
| area_mean | exact outline | slow | 208 | 1.96e+03 | +0.0% (+0.0%) | 0.9% [0.8%-0.9%] | 2.6e+02 | 1.00 [1.00-1.00] | 1.15 | 1.00 | 0.0% | 0.0% |
| area_mean | exact outline | still | 22 | 1.5e+03 | +0.0% (+0.0%) | 1.3% [0.9%-1.5%] | 1.9e+02 | 1.00 [1.00-1.00] | 0.49 | 1.00 | 0.0% | 0.0% |
| area_std | exact outline | fast | 291 | 585 | +0 (+0) | 18.5 [16.7-20.1] | 1.1e+02 | 1.00 [1.00-1.00] | 2.36 | 1.00 | 0.0% | 0.0% |
| area_std | exact outline | slow | 208 | 322 | +0 (+0) | 9.75 [8.6-11.2] | 1.3e+02 | 1.00 [1.00-1.00] | 1.55 | 1.00 | 0.0% | 0.0% |
| area_std | exact outline | still | 22 | 346 | +2.49e-13 (+0) | 12.7 [7.81-31.7] | 1.4e+02 | 1.00 [1.00-1.00] | 3.16 | 1.00 | 0.0% | 0.0% |
| aspect_mean | exact outline | fast | 291 | 1.33 | +0 (+0) | 0.0452 [0.0423-0.0485] | 1.3e+02 | 1.00 [1.00-1.00] | 1.48 | 1.00 | 0.0% | 0.0% |
| aspect_mean | exact outline | slow | 208 | 1.23 | +0 (+0) | 0.0273 [0.025-0.0307] | 1.4e+02 | 1.00 [1.00-1.00] | 1.39 | 1.00 | 0.0% | 0.0% |
| aspect_mean | exact outline | still | 22 | 1.29 | +0 (+0) | 0.0536 [0.033-0.0755] | 1.2e+02 | 1.00 [1.00-1.00] | 2.37 | 1.00 | 0.0% | 0.0% |
| aspect_std | exact outline | fast | 291 | 0.66 | +6.38e-16 (+0) | 0.0275 [0.0244-0.0301] | 1.6e+02 | 1.00 [1.00-1.00] | 6.98 | 1.00 | 1.1% | 0.0% |
| aspect_std | exact outline | slow | 208 | 0.425 | +0 (+0) | 0.0157 [0.0134-0.0183] | 1.3e+02 | 1.00 [1.00-1.00] | 3.35 | 1.00 | 0.1% | 0.0% |
| aspect_std | exact outline | still | 22 | 0.563 | +0.000192 (+0) | 0.0382 [0.0205-0.0583] | 1.7e+02 | 1.00 [1.00-1.00] | 10.21 | 1.00 | 5.2% | 0.0% |
| conf_mean | input | fast | 291 | 0.7 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.53 | 1.00 | 0.0% | 0.0% |
| conf_mean | input | slow | 208 | 0.701 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.60 | 1.00 | 0.0% | 0.0% |
| conf_mean | input | still | 22 | 0.7 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.64 | 1.00 | 0.0% | 0.0% |
| conf_std | input | fast | 291 | 0.17 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.28 | 1.00 | 0.0% | 0.0% |
| conf_std | input | slow | 208 | 0.171 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.21 | 1.00 | 0.0% | 0.0% |
| conf_std | input | still | 22 | 0.17 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.24 | 1.00 | 0.0% | 0.0% |
| net_displacement | swimming | fast | 291 | 14.7 | +0.147 (+0.000583) | 1.23 [1.2-1.27] | 11 | 1.00 [1.00-1.00] | 1.00 | 0.99 | 0.0% | 0.0% |
| net_displacement | swimming | slow | 208 | 4.49 | +0.0693 (+0.000434) | 1.16 [1.14-1.18] | 2.6 | 0.92 [0.91-0.92] | 0.50 | 0.96 | 0.0% | 0.0% |
| net_displacement | swimming | still | 22 | 0 | +0.9 (+0.0435) | 2.14 [1.45-2.91] | 0 (error only) | - | 0.00 | 0.93 | 10.8% | 0.0% |
| path_length | swimming | fast | 291 | 15.8 | +0.109 (-0.0371) | 1.98 [1.69-2.18] | 19 | 0.99 [0.99-0.99] | 0.97 | 1.00 | 0.0% | 0.0% |
| path_length | swimming | slow | 208 | 4.76 | +0.398 (-0.0116) | 0.963 [0.913-1.01] | 4.9 | 0.94 [0.93-0.94] | 0.35 | 0.99 | 0.0% | 0.0% |
| path_length | swimming | still | 22 | 0 | +2.21 (+0.045) | 3.16 [2.85-3.53] | 0 (error only) | - | 0.00 | 0.96 | 22.1% | 0.0% |
| present_frac | input | fast | 291 | 0.98 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 2.00 | 1.00 | 0.0% | 0.0% |
| present_frac | input | slow | 208 | 0.98 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 2.00 | 1.00 | 0.0% | 0.0% |
| present_frac | input | still | 22 | 0.98 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | - | - | - | 0.0% |
| radius_gyration | swimming | fast | 291 | 4.51 | +0.0753 (+0.000142) | 0.624 [0.584-0.65] | 16 | 0.99 [0.99-0.99] | 1.02 | 1.00 | 0.0% | 0.0% |
| radius_gyration | swimming | slow | 208 | 1.36 | +0.158 (+0.000145) | 0.317 [0.305-0.328] | 4.7 | 0.92 [0.90-0.93] | 0.35 | 0.99 | 0.0% | 0.0% |
| radius_gyration | swimming | still | 22 | 8.06e-13 | +0.655 (+0.0131) | 0.895 [0.739-1.07] | 8.6e-12 (error only) | - | 0.00 | 0.98 | 59.1% | 0.0% |
| speed_mean | swimming | fast | 291 | 32.3 | +0.253 (-0.0732) | 4.05 [3.46-4.35] | 20 | 0.99 [0.99-0.99] | 0.96 | 1.00 | 0.0% | 0.0% |
| speed_mean | swimming | slow | 208 | 9.72 | +0.821 (-0.0246) | 1.98 [1.86-2.06] | 5 | 0.93 [0.93-0.94] | 0.36 | 0.99 | 0.0% | 0.0% |
| speed_mean | swimming | still | 22 | 0 | +4.53 (+0.0919) | 6.44 [5.81-7.28] | 0 (error only) | - | 0.00 | 0.96 | 22.1% | 0.0% |
| speed_median | swimming | fast | 291 | 31.8 | +0.387 (-0.0647) | 4.12 [3.75-4.45] | 11 | 0.99 [0.99-0.99] | 0.95 | 0.99 | 0.0% | 0.0% |
| speed_median | swimming | slow | 208 | 9.59 | +0.809 (-0.0246) | 2.31 [2.2-2.44] | 3.6 | 0.92 [0.91-0.93] | 0.36 | 0.99 | 0.0% | 0.0% |
| speed_median | swimming | still | 22 | 0 | +4.31 (+0.092) | 6.43 [5.66-7.12] | 0 (error only) | - | 0.00 | 0.92 | 56.9% | 0.0% |
| speed_p90 | swimming | fast | 291 | 38.2 | +1.83 (-0.29) | 7.26 [6.61-7.71] | 6.7 | 0.98 [0.98-0.98] | 0.85 | 0.98 | 0.0% | 0.0% |
| speed_p90 | swimming | slow | 208 | 11.4 | +3.49 (-0.0984) | 5.79 [5.61-5.96] | 2.5 | 0.65 [0.61-0.68] | 0.22 | 0.99 | 0.0% | 0.0% |
| speed_p90 | swimming | still | 22 | 0 | +7.68 (+0.121) | 10.9 [9.46-12.5] | 0 (error only) | - | 0.00 | 0.95 | 29.3% | 0.0% |
| straightness | swimming | fast | 291 | 0.956 | -0.000782 (+0.00368) | 0.0619 [0.0592-0.0648] | 1.8 | 0.79 [0.76-0.81] | 0.20 | 0.99 | 0.0% | 1.2% |
| straightness | swimming | slow | 208 | 0.956 | -0.0101 (+0.00664) | 0.134 [0.116-0.151] | 0.87 (error only) | - | 0.17 | 0.98 | 0.0% | 88.0% |
| straightness | swimming | still | 22 | - | | | | | | | | |

## pose

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | range | CCC [5-95%] | sim/real | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| body_displacement_per_len | swimming | fast | 291 | 0.376 | +0.00355 (+1.61e-05) | 0.0345 [0.0329-0.0367] | 12 | 1.00 [1.00-1.00] | 0.71 | 1.00 | 0.0% | 0.0% |
| body_displacement_per_len | swimming | slow | 208 | 0.114 | +0.00179 (+1.19e-05) | 0.0327 [0.0312-0.0348] | 3.1 | 0.95 [0.94-0.95] | 0.39 | 0.98 | 0.0% | 0.0% |
| body_displacement_per_len | swimming | still | 22 | 0 | +0.0219 (+0.00102) | 0.0536 [0.0394-0.0755] | 0 (error only) | - | 0.00 | 0.93 | 8.9% | 0.0% |
| body_len_mean | exact keypoints | fast | 291 | 40.8 | +0.0% (+0.0%) | 1.0% [1.0%-1.1%] | - | 1.00 [1.00-1.00] | 1.34 | 1.00 | 0.0% | 0.0% |
| body_len_mean | exact keypoints | slow | 208 | 38.8 | +0.0% (+0.0%) | 1.0% [1.0%-1.1%] | - | 1.00 [1.00-1.00] | 1.67 | 1.00 | 0.0% | 0.0% |
| body_len_mean | exact keypoints | still | 22 | 42.5 | +0.1% (+0.0%) | 1.0% [0.8%-1.1%] | - | 1.00 [1.00-1.00] | 0.85 | 1.00 | 0.0% | 0.0% |
| body_net_rotation_speed | swimming | fast | 291 | 2.12 | +0.00526 (+0.00221) | 0.194 [0.18-0.214] | 19 | 1.00 [0.99-1.00] | 3.56 | 0.96 | 0.0% | 0.0% |
| body_net_rotation_speed | swimming | slow | 208 | 2.19 | +0.00939 (+0.00759) | 0.199 [0.184-0.218] | 19 | 1.00 [1.00-1.00] | 3.53 | 0.96 | 0.0% | 0.0% |
| body_net_rotation_speed | swimming | still | 22 | 2.89 | -0.000687 (+0.000672) | 0.17 [0.0943-0.25] | 21 | 1.00 [0.99-1.00] | 4.87 | 0.95 | 4.4% | 0.0% |
| body_rotation_speed | swimming | fast | 291 | 2.11 | +0.012 (+0.000198) | 0.125 [0.112-0.138] | 26 | 1.00 [1.00-1.00] | 1.52 | 1.00 | 0.0% | 0.0% |
| body_rotation_speed | swimming | slow | 208 | 2.12 | +0.0271 (+0.00452) | 0.266 [0.22-0.334] | 18 | 0.99 [0.99-0.99] | 0.93 | 1.00 | 0.0% | 0.0% |
| body_rotation_speed | swimming | still | 22 | 2.85 | +0.0127 (+4.4e-06) | 0.126 [0.0842-0.193] | 27 | 1.00 [1.00-1.00] | 2.53 | 0.99 | 0.0% | 0.0% |
| flagellum_complete_frac | input | fast | 291 | 0.94 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 2.00 | 1.00 | 0.0% | 0.0% |
| flagellum_complete_frac | input | slow | 208 | 0.94 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 2.00 | 1.00 | 0.0% | 0.0% |
| flagellum_complete_frac | input | still | 22 | 0.94 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | - | - | - | 0.0% |
| flagellum_len_mean | simulator | fast | 291 | 54 | +0.0% (-0.3%) | 7.8% [6.7%-9.0%] | 31 | 0.99 [0.99-1.00] | 3.58 | 0.99 | 3.4% | 0.0% |
| flagellum_len_mean | simulator | slow | 208 | 53.8 | -1.0% (-1.6%) | 13.4% [11.2%-15.8%] | 15 | 0.98 [0.97-0.99] | 3.64 | 0.96 | 8.4% | 0.0% |
| flagellum_len_mean | simulator | still | 22 | 31.8 | +1.0% (-0.1%) | 9.8% [5.8%-11.8%] | 21 | 1.00 [1.00-1.00] | 1.31 | 0.99 | 0.0% | 0.0% |
| kpt_conf_mean | input | fast | 291 | 0.65 | +0 (-) | 1.11e-16 [1.11e-16-1.11e-16] | - | 1.00 [1.00-1.00] | 0.17 | 1.00 | 0.0% | 0.0% |
| kpt_conf_mean | input | slow | 208 | 0.65 | +0 (-) | 1.11e-16 [1.11e-16-1.11e-16] | - | 1.00 [1.00-1.00] | 0.30 | 1.00 | 0.0% | 0.0% |
| kpt_conf_mean | input | still | 22 | 0.649 | +0 (-) | 1.11e-16 [1.11e-16-1.11e-16] | - | 1.00 [1.00-1.00] | 0.17 | 1.00 | 0.0% | 0.0% |
| shape_elongation | exact keypoints | fast | 291 | 9.47 | -0.0652 (+0) | 1.49 [1.2-1.99] | - | 0.89 [0.85-0.94] | 1.35 | 0.99 | 5.0% | 0.0% |
| shape_elongation | exact keypoints | slow | 208 | 4.12 | -0.00598 (+0) | 0.37 [0.306-0.463] | - | 0.99 [0.99-0.99] | 0.59 | 1.00 | 0.1% | 0.0% |
| shape_elongation | exact keypoints | still | 22 | 7.21 | -0.0417 (+0) | 5.27 [1.1-9.46] | - | 0.97 [0.94-0.98] | 1.05 | 0.99 | 10.6% | 0.0% |
| shape_extent_mean | exact keypoints | fast | 291 | 85.5 | -0.0% (+0.0%) | 0.9% [0.8%-0.9%] | - | 1.00 [1.00-1.00] | 2.24 | 1.00 | 0.0% | 0.0% |
| shape_extent_mean | exact keypoints | slow | 208 | 65.7 | +0.2% (+0.0%) | 1.1% [1.1%-1.2%] | - | 1.00 [1.00-1.00] | 1.76 | 1.00 | 0.0% | 0.0% |
| shape_extent_mean | exact keypoints | still | 22 | 57.5 | +0.1% (+0.0%) | 1.2% [1.0%-1.4%] | - | 1.00 [1.00-1.00] | 1.26 | 1.00 | 0.0% | 0.0% |
| shape_extent_std | exact keypoints | fast | 291 | 1.69 | +0.666 (+0) | 1.31 [1.25-1.37] | - | 0.80 [0.76-0.84] | 0.39 | 0.98 | 0.0% | 0.0% |
| shape_extent_std | exact keypoints | slow | 208 | 1.51 | +0.49 (+0) | 1.06 [0.998-1.12] | - | 0.88 [0.85-0.90] | 0.53 | 0.97 | 0.0% | 0.0% |
| shape_extent_std | exact keypoints | still | 22 | 9.15e-14 | +1.23 (+0) | 1.57 [1.48-1.64] | - | 0.00 [-0.00-0.00] | 0.00 | 0.98 | 3.5% | 0.0% |
| shape_pc1_mean | exact keypoints | fast | 291 | 85.5 | -0.0% (+0.0%) | 0.9% [0.8%-0.9%] | - | 1.00 [1.00-1.00] | 2.23 | 1.00 | 0.0% | 0.0% |
| shape_pc1_mean | exact keypoints | slow | 208 | 65.7 | +0.2% (+0.0%) | 1.1% [1.0%-1.2%] | - | 1.00 [1.00-1.00] | 1.69 | 1.00 | 0.0% | 0.0% |
| shape_pc1_mean | exact keypoints | still | 22 | 57.4 | +0.1% (+0.0%) | 1.2% [1.0%-1.4%] | - | 1.00 [1.00-1.00] | 1.26 | 1.00 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | fast | 291 | 10 | +1.7% (+0.0%) | 9.2% [8.2%-10.5%] | - | 1.00 [1.00-1.00] | 1.52 | 0.99 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | slow | 208 | 17.3 | +0.8% (+0.0%) | 6.3% [5.2%-7.4%] | - | 1.00 [1.00-1.00] | 1.67 | 1.00 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | still | 22 | 7.65 | +3.0% (+0.0%) | 23.3% [13.7%-50.2%] | - | 1.00 [0.99-1.00] | 1.09 | 0.99 | 0.0% | 0.0% |
| tip_angle_std | exact angle | fast | 291 | 0.0598 | +0.0168 (-2.41e-07) | 0.0363 [0.0335-0.0393] | 5.7 | 0.98 [0.97-0.98] | 0.41 | 0.99 | 0.0% | 0.0% |
| tip_angle_std | exact angle | slow | 208 | 0.0823 | +0.0256 (+5.72e-06) | 0.115 [0.0838-0.15] | 3.9 | 0.81 [0.58-0.96] | 0.30 | 0.99 | 1.6% | 0.0% |
| tip_angle_std | exact angle | still | 22 | 2.23e-15 | +0.0889 (+4.96e-16) | 0.28 [0.159-0.323] | 1.3e-14 (error only) | - | 0.00 | 0.91 | 20.5% | 0.0% |

## context

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | range | CCC [5-95%] | sim/real | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_area_mean | exact outline | fast | 291 | 2.65e+03 | +0.0% (+0.0%) | 0.9% [0.9%-0.9%] | 1.5e+02 | 1.00 [1.00-1.00] | 1.40 | 1.00 | 0.0% | 0.0% |
| ctx_area_mean | exact outline | slow | 208 | 1.96e+03 | +0.0% (+0.0%) | 0.6% [0.6%-0.7%] | 2.4e+02 | 1.00 [1.00-1.00] | 1.10 | 1.00 | 0.0% | 0.0% |
| ctx_area_mean | exact outline | still | 22 | 1.54e+03 | +0.0% (+0.0%) | 0.9% [0.7%-1.2%] | 1.7e+02 | 1.00 [1.00-1.00] | 0.54 | 1.00 | 0.0% | 0.0% |
| ctx_area_std | exact outline | fast | 291 | 747 | +0.104 (+0) | 14.7 [13.3-16.1] | 1.2e+02 | 1.00 [1.00-1.00] | 2.07 | 1.00 | 0.0% | 0.0% |
| ctx_area_std | exact outline | slow | 208 | 361 | +0.115 (+0) | 7.79 [6.7-8.65] | 1.2e+02 | 1.00 [1.00-1.00] | 1.29 | 1.00 | 0.0% | 0.0% |
| ctx_area_std | exact outline | still | 22 | 367 | +0.204 (+0) | 11 [5.9-21.7] | 1.4e+02 | 1.00 [1.00-1.00] | 2.09 | 1.00 | 0.0% | 0.0% |
| ctx_aspect_mean | exact outline | fast | 291 | 1.55 | +0.00071 (+0) | 0.0424 [0.0399-0.0463] | 44 | 1.00 [1.00-1.00] | 1.01 | 1.00 | 0.0% | 0.0% |
| ctx_aspect_mean | exact outline | slow | 208 | 1.3 | +0.000104 (+0) | 0.0252 [0.0224-0.0274] | 45 | 1.00 [1.00-1.00] | 0.74 | 1.00 | 0.0% | 0.0% |
| ctx_aspect_mean | exact outline | still | 22 | 1.48 | +0 (+0) | 0.0462 [0.033-0.0746] | 48 | 1.00 [1.00-1.00] | 1.40 | 1.00 | 0.0% | 0.0% |
| ctx_aspect_std | exact outline | fast | 291 | 1.27 | +0.00196 (+0) | 0.0303 [0.0274-0.0334] | 88 | 1.00 [1.00-1.00] | 4.69 | 1.00 | 0.7% | 0.0% |
| ctx_aspect_std | exact outline | slow | 208 | 0.755 | +0.000915 (+0) | 0.0165 [0.0147-0.0193] | 95 | 1.00 [1.00-1.00] | 2.76 | 1.00 | 0.0% | 0.0% |
| ctx_aspect_std | exact outline | still | 22 | 1.04 | +0.00111 (+0) | 0.0442 [0.027-0.0888] | 1.2e+02 | 1.00 [1.00-1.00] | 7.59 | 1.00 | 4.4% | 0.0% |
| ctx_conf_mean | input | fast | 291 | 0.7 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.33 | 1.00 | 0.0% | 0.0% |
| ctx_conf_mean | input | slow | 208 | 0.701 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.33 | 1.00 | 0.0% | 0.0% |
| ctx_conf_mean | input | still | 22 | 0.7 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.48 | 1.00 | 0.0% | 0.0% |
| ctx_conf_std | input | fast | 291 | 0.172 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.15 | 1.00 | 0.0% | 0.0% |
| ctx_conf_std | input | slow | 208 | 0.172 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.12 | 1.00 | 0.0% | 0.0% |
| ctx_conf_std | input | still | 22 | 0.171 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 0.18 | 1.00 | 0.0% | 0.0% |
| ctx_net_displacement | swimming | fast | 291 | 23.9 | +0.189 (+0.00108) | 1.24 [1.19-1.29] | 19 | 1.00 [1.00-1.00] | 0.93 | 1.00 | 0.0% | 0.0% |
| ctx_net_displacement | swimming | slow | 208 | 7.32 | +0.0859 (+0.000549) | 1.14 [1.11-1.17] | 5.5 | 0.98 [0.98-0.98] | 0.59 | 0.99 | 0.0% | 0.0% |
| ctx_net_displacement | swimming | still | 22 | 0 | +0.902 (+0.0697) | 3.06 [1.5-4.59] | 0 (error only) | - | 0.00 | 0.97 | 7.9% | 0.0% |
| ctx_path_length | swimming | fast | 291 | 32.3 | +0.184 (-0.0878) | 4.19 [3.48-4.52] | 31 | 0.99 [0.99-0.99] | 1.07 | 1.00 | 0.0% | 0.0% |
| ctx_path_length | swimming | slow | 208 | 9.81 | +0.805 (-0.0257) | 1.61 [1.51-1.72] | 7.3 | 0.94 [0.93-0.95] | 0.39 | 1.00 | 0.0% | 0.0% |
| ctx_path_length | swimming | still | 22 | 0 | +4.5 (+0.0935) | 6.25 [5.33-7.23] | 0 (error only) | - | 0.00 | 0.97 | 52.9% | 0.0% |
| ctx_present_frac | input | fast | 291 | 0.97 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 2.00 | 1.00 | 0.0% | 0.0% |
| ctx_present_frac | input | slow | 208 | 0.97 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 2.00 | 1.00 | 0.0% | 0.0% |
| ctx_present_frac | input | still | 22 | 0.97 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | - | - | - | 0.0% |
| ctx_radius_gyration | swimming | fast | 291 | 8.42 | +0.0565 (+0.000235) | 0.65 [0.609-0.675] | 32 | 1.00 [1.00-1.00] | 1.03 | 1.00 | 0.0% | 0.0% |
| ctx_radius_gyration | swimming | slow | 208 | 2.61 | +0.0977 (+0.000172) | 0.23 [0.217-0.245] | 11 | 0.99 [0.98-0.99] | 0.55 | 1.00 | 0.0% | 0.0% |
| ctx_radius_gyration | swimming | still | 22 | 1.83e-12 | +0.669 (+0.0261) | 1.36 [0.742-1.71] | 1.4e-11 (error only) | - | 0.00 | 1.00 | 12.5% | 0.0% |
| ctx_speed_mean | swimming | fast | 291 | 32.6 | +0.199 (-0.0844) | 4.24 [3.74-4.52] | 33 | 0.99 [0.99-0.99] | 1.07 | 1.00 | 0.0% | 0.0% |
| ctx_speed_mean | swimming | slow | 208 | 9.91 | +0.825 (-0.024) | 1.63 [1.54-1.73] | 7.3 | 0.94 [0.93-0.95] | 0.39 | 1.00 | 0.0% | 0.0% |
| ctx_speed_mean | swimming | still | 22 | 0 | +4.55 (+0.0945) | 6.31 [5.37-7.44] | 0 (error only) | - | 0.00 | 0.97 | 53.5% | 0.0% |
| ctx_speed_median | swimming | fast | 291 | 32.4 | +0.298 (-0.0732) | 4.03 [3.64-4.32] | 13 | 0.99 [0.99-0.99] | 0.99 | 0.99 | 0.0% | 0.0% |
| ctx_speed_median | swimming | slow | 208 | 9.91 | +0.827 (-0.0256) | 1.9 [1.81-2.06] | 5 | 0.93 [0.92-0.94] | 0.41 | 0.99 | 0.0% | 0.0% |
| ctx_speed_median | swimming | still | 22 | 0 | +4.27 (+0.0925) | 5.87 [5.24-7.2] | 0 (error only) | - | 0.00 | 0.97 | 36.5% | 0.0% |
| ctx_speed_p90 | swimming | fast | 291 | 40.5 | +1.36 (-0.335) | 7.47 [6.86-7.91] | 8.3 | 0.98 [0.98-0.98] | 0.74 | 0.99 | 0.0% | 0.0% |
| ctx_speed_p90 | swimming | slow | 208 | 11.9 | +3.29 (-0.116) | 5.02 [4.83-5.23] | 3.1 | 0.70 [0.66-0.73] | 0.27 | 0.99 | 0.0% | 0.0% |
| ctx_speed_p90 | swimming | still | 22 | 0 | +7.87 (+0.136) | 10.7 [9.32-11.8] | 0 (error only) | - | 0.00 | 0.97 | 21.2% | 0.0% |
| ctx_straightness | swimming | fast | 291 | 0.826 | -0.00102 (+0.00324) | 0.0367 [0.0348-0.0388] | 11 | 0.99 [0.99-0.99] | 0.48 | 1.00 | 0.0% | 0.5% |
| ctx_straightness | swimming | slow | 208 | 0.821 | -0.0248 (+0.00381) | 0.084 [0.0746-0.089] | 3.2 | 0.97 [0.95-0.98] | 0.73 | 0.98 | 0.0% | 90.2% |
| ctx_straightness | swimming | still | 22 | - | | | | | | | | |

## Per-frame rates against the swimming

| series | beat | frames | with a value | median abs true | median error | p90 abs | correlation |
|---|---|---|---|---|---|---|---|
| speed | fast | 106411 | 0.95 | 31.7 | 0.754 | 6.14 | 0.98 |
| speed | slow | 77076 | 0.95 | 9.46 | 0.848 | 5.43 | 0.73 |
| speed | still | 8800 | 0.95 | 0 | 4.31 | 8.32 | - |
| body_rotation | fast | 106411 | 0.95 | 2.07 | -0.00131 | 0.695 | 0.99 |
| body_rotation | slow | 77076 | 0.95 | 2.12 | 0.000307 | 1.23 | 0.96 |
| body_rotation | still | 8800 | 0.95 | 2.81 | 0.00108 | 0.594 | 0.99 |

## Confidence

`inst_freq_hz` within 10% and direction right by `inst_excess` (simulated beating clips), and where real clips fall:

| `inst_excess` | clips | within 10% | direction right | real base-to-tip | real tip-to-base |
|---|---|---|---|---|---|
| below 3 | 619 | 25% | 50% | 8% | 4% |
| 3 to 5 | 482 | 62% | 65% | 34% | 33% |
| 5 to 10 | 761 | 91% | 81% | 26% | 26% |
| 10 to 30 | 2306 | 100% | 92% | 21% | 15% |
| 30 or more | 5806 | 100% | 91% | 2% | 16% |

| gate | beat | clips | within 10% | real clips passing |
|---|---|---|---|---|
| `wave_excess` 8 or more | fast | 2663 | 100% (failing: 90%) | 21% |
| `wave_excess` 8 or more | slow | 1003 | 94% (failing: 57%) | 38% |
| `inst_confident_frac` above 0 | fast | 4713 | 100% (failing: 88%) | 34% |
| `inst_confident_frac` above 0 | slow | 2071 | 100% (failing: 70%) | 17% |
| `inst_uncertain` 0 | fast | 5658 | 100% (failing: 49%) | 58% |
| `inst_uncertain` 0 | slow | 3215 | 98% (failing: 38%) | 49% |

## Off in every run

Share of clips whose error exceeds the real within-behaviour sd, per run:

* real: 491 cells, real noise, 100 fps, 0.325 um/px
* iid: 491 cells, iid noise, 100 fps, 0.325 um/px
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
| area_std | still | 0% | 0% | 1% | 0% | 0% | - | 0% |
| aspect_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| aspect_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| aspect_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| aspect_std | fast | 1% | 1% | 1% | 0% | 0% | 1% | 2% |
| aspect_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| aspect_std | still | 5% | 5% | 3% | 3% | 2% | - | 2% |
| body_displacement_per_len | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_displacement_per_len | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_displacement_per_len | still | 9% | 6% | 11% | 10% | 31% | - | 12% |
| body_len_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_len_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_len_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_net_rotation_speed | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_net_rotation_speed | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_net_rotation_speed | still | 4% | 4% | 0% | 0% | 0% | - | 0% |
| body_rotation_speed | fast | 0% | 0% | 0% | 0% | 1% | 0% | 0% |
| body_rotation_speed | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_rotation_speed | still | 0% | 0% | 0% | 0% | 4% | - | 0% |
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
| ctx_aspect_std | fast | 1% | 1% | 1% | 0% | 0% | 0% | 0% |
| ctx_aspect_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_aspect_std | still | 4% | 4% | 1% | 0% | 0% | - | 0% |
| ctx_conf_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_conf_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_conf_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_conf_std | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_net_displacement | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_net_displacement | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_net_displacement | still | 8% | 9% | 12% | 12% | 12% | - | 12% |
| ctx_path_length | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_path_length | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_path_length | still | 53% | 11% | 60% | 43% | 100% | - | 52% |
| ctx_present_frac | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_present_frac | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_radius_gyration | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_radius_gyration | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_radius_gyration | still | 12% | 12% | 12% | 12% | 100% | - | 12% |
| ctx_speed_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_speed_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_speed_mean | still | 54% | 11% | 64% | 42% | 100% | - | 52% |
| ctx_speed_median | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_speed_median | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_speed_median | still | 37% | 10% | 48% | 25% | 100% | - | 36% |
| ctx_speed_p90 | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_speed_p90 | slow | 0% | 0% | 0% | 0% | 1% | - | 0% |
| ctx_speed_p90 | still | 21% | 4% | 24% | 24% | 100% | - | 19% |
| ctx_straightness | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_straightness | slow | 0% | 0% | 0% | 0% | - | - | 0% |
| flagellum_complete_frac | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| flagellum_complete_frac | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| flagellum_len_mean | fast | 3% | 3% | 7% | 6% | 6% | 5% | 6% |
| flagellum_len_mean | slow | 8% | 9% | 9% | 8% | 8% | - | 9% |
| flagellum_len_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| inst_amp_asym | fast | 10% | 9% | 13% | 8% | 12% | 9% | 8% |
| inst_amp_asym | fast, resolvable | 3% | 3% | 9% | 3% | 7% | 3% | 3% |
| inst_amp_asym | slow | 16% | 14% | 18% | 17% | 24% | - | 18% |
| inst_amp_asym | slow, resolvable | 5% | 4% | 6% | 5% | 12% | - | 5% |
| inst_amp_asym | still | 37% | 0% | 27% | 25% | 55% | - | 34% |
| inst_amp_mean | fast | 10% | 10% | 48% | 12% | 16% | 14% | 12% |
| inst_amp_mean | fast, resolvable | 0% | 0% | 39% | 0% | 4% | 4% | 1% |
| inst_amp_mean | slow | 25% | 24% | 27% | 26% | 33% | - | 26% |
| inst_amp_mean | slow, resolvable | 5% | 3% | 6% | 7% | 16% | - | 6% |
| inst_amp_mean | still | 53% | 45% | 48% | 50% | 88% | - | 53% |
| inst_amp_para | fast | 28% | 28% | 54% | 30% | 39% | 30% | 31% |
| inst_amp_para | fast, resolvable | 16% | 16% | 46% | 17% | 28% | 19% | 18% |
| inst_amp_para | slow | 19% | 17% | 21% | 20% | 30% | - | 22% |
| inst_amp_para | slow, resolvable | 9% | 8% | 11% | 7% | 21% | - | 9% |
| inst_amp_para | still | 13% | 0% | 8% | 10% | 22% | - | 12% |
| inst_angle_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| inst_angle_mean | fast, resolvable | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| inst_angle_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| inst_angle_mean | slow, resolvable | 0% | 0% | 0% | 0% | 0% | - | 0% |
| inst_angle_mean | still | 0% | 0% | 0% | 0% | 6% | - | 0% |
| inst_angle_sd | fast | 0% | 0% | 0% | 0% | 5% | 0% | 0% |
| inst_angle_sd | fast, resolvable | 0% | 0% | 0% | 0% | 7% | 0% | 0% |
| inst_angle_sd | slow | 1% | 1% | 0% | 0% | 8% | - | 0% |
| inst_angle_sd | slow, resolvable | 0% | 0% | 0% | 0% | 9% | - | 0% |
| inst_angle_sd | still | 33% | 2% | 39% | 38% | 62% | - | 38% |
| inst_curvature_mean | fast | 28% | 32% | 37% | 34% | 50% | 29% | 34% |
| inst_curvature_mean | fast, resolvable | 18% | 22% | 27% | 24% | 42% | 20% | 24% |
| inst_curvature_mean | slow | 35% | 37% | 31% | 32% | 38% | - | 32% |
| inst_curvature_mean | slow, resolvable | 10% | 15% | 5% | 6% | 17% | - | 7% |
| inst_curvature_mean | still | 15% | 18% | 29% | 27% | 44% | - | 28% |
| inst_flow | fast | 27% | 39% | 53% | 29% | 55% | 39% | 30% |
| inst_flow | fast, resolvable | 31% | 44% | 57% | 34% | 61% | 43% | 35% |
| inst_flow | slow | 39% | 40% | 30% | 45% | 62% | - | 36% |
| inst_flow | slow, resolvable | 41% | 43% | 37% | 38% | 70% | - | 40% |
| inst_freq_hz | fast | 1% | 0% | 4% | 1% | 1% | 1% | 1% |
| inst_freq_hz | fast, resolvable | 2% | 0% | 2% | 1% | 1% | 1% | 1% |
| inst_freq_hz | slow | 10% | 17% | 8% | 8% | 16% | - | 10% |
| inst_freq_hz | slow, resolvable | 6% | 10% | 8% | 1% | 12% | - | 7% |
| inst_freq_sd_hz | fast | 0% | 0% | 2% | 1% | 1% | 1% | 0% |
| inst_freq_sd_hz | fast, resolvable | 0% | 0% | 2% | 1% | 1% | 1% | 0% |
| inst_freq_sd_hz | slow | 12% | 18% | 8% | 15% | 19% | - | 12% |
| inst_freq_sd_hz | slow, resolvable | 8% | 10% | 7% | 5% | 13% | - | 7% |
| inst_phase_asym | fast | 11% | 11% | 32% | 11% | 13% | 11% | 11% |
| inst_phase_asym | fast, resolvable | 1% | 1% | 20% | 1% | 2% | 1% | 2% |
| inst_phase_asym | slow | 40% | 38% | 39% | 36% | 43% | - | 38% |
| inst_phase_asym | slow, resolvable | 14% | 11% | 13% | 11% | 19% | - | 14% |
| inst_phase_slope | fast | 12% | 11% | 31% | 11% | 13% | 10% | 12% |
| inst_phase_slope | fast, resolvable | 2% | 2% | 20% | 2% | 3% | 1% | 2% |
| inst_phase_slope | slow | 35% | 34% | 33% | 33% | 39% | - | 32% |
| inst_phase_slope | slow, resolvable | 13% | 11% | 12% | 11% | 20% | - | 14% |
| inst_wavelength_px | fast | 2% | 2% | 5% | 2% | 3% | 2% | 2% |
| inst_wavelength_px | fast, resolvable | 1% | 2% | 4% | 2% | 3% | 1% | 2% |
| inst_wavelength_px | slow | 11% | 6% | 7% | 10% | 14% | - | 11% |
| inst_wavelength_px | slow, resolvable | 3% | 1% | 2% | 4% | 6% | - | 4% |
| kpt_conf_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| kpt_conf_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| kpt_conf_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| net_displacement | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| net_displacement | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| net_displacement | still | 11% | 9% | 10% | 11% | 36% | - | 13% |
| path_length | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| path_length | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| path_length | still | 22% | 6% | 19% | 20% | 99% | - | 22% |
| present_frac | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| present_frac | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| radius_gyration | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| radius_gyration | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| radius_gyration | still | 59% | 11% | 57% | 54% | 100% | - | 58% |
| shape_elongation | fast | 5% | 4% | 3% | 3% | 8% | 3% | 4% |
| shape_elongation | slow | 0% | 0% | 0% | 0% | 1% | - | 0% |
| shape_elongation | still | 11% | 9% | 11% | 16% | 25% | - | 17% |
| shape_extent_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_extent_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_extent_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_extent_std | fast | 0% | 0% | 0% | 0% | 2% | 0% | 0% |
| shape_extent_std | slow | 0% | 0% | 0% | 0% | 6% | - | 0% |
| shape_extent_std | still | 4% | 3% | 6% | 7% | 99% | - | 5% |
| shape_pc1_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_pc1_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_pc1_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_pc2_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_pc2_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_pc2_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| speed_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_mean | still | 22% | 6% | 27% | 20% | 99% | - | 22% |
| speed_median | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| speed_median | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_median | still | 57% | 11% | 70% | 51% | 100% | - | 53% |
| speed_p90 | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| speed_p90 | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_p90 | still | 29% | 4% | 33% | 22% | 99% | - | 25% |
| straightness | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| straightness | slow | 0% | 0% | 0% | 0% | - | - | 0% |
| tip_angle_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| tip_angle_std | slow | 2% | 0% | 1% | 2% | 8% | - | 1% |
| tip_angle_std | still | 21% | 0% | 42% | 40% | 50% | - | 44% |
| wave_amp_asym | fast | 14% | 11% | 15% | 11% | 16% | 13% | 13% |
| wave_amp_asym | fast, resolvable | 8% | 6% | 11% | 7% | 11% | 8% | 8% |
| wave_amp_asym | slow | 14% | 13% | 19% | 19% | 23% | - | 16% |
| wave_amp_asym | slow, resolvable | 5% | 4% | 7% | 7% | 16% | - | 6% |
| wave_amp_asym | still | 37% | 1% | 30% | 26% | 58% | - | 35% |
| wave_amp_integral | fast | 22% | 22% | 43% | 18% | 29% | 31% | 24% |
| wave_amp_integral | fast, resolvable | 11% | 11% | 33% | 5% | 18% | 22% | 13% |
| wave_amp_integral | slow | 24% | 26% | 28% | 30% | 28% | - | 24% |
| wave_amp_integral | slow, resolvable | 4% | 6% | 8% | 10% | 14% | - | 5% |
| wave_amp_integral | still | 10% | 0% | 5% | 9% | 46% | - | 16% |
| wave_amp_mean | fast | 17% | 15% | 42% | 13% | 27% | 27% | 20% |
| wave_amp_mean | fast, resolvable | 6% | 5% | 34% | 2% | 16% | 18% | 9% |
| wave_amp_mean | slow | 24% | 23% | 29% | 30% | 29% | - | 22% |
| wave_amp_mean | slow, resolvable | 5% | 4% | 11% | 6% | 19% | - | 7% |
| wave_amp_mean | still | 58% | 18% | 54% | 67% | 86% | - | 65% |
| wave_angular_amp | fast | 21% | 28% | 31% | 18% | 46% | 21% | 21% |
| wave_angular_amp | fast, resolvable | 13% | 21% | 25% | 10% | 45% | 16% | 14% |
| wave_angular_amp | slow | 29% | 37% | 33% | 25% | 36% | - | 32% |
| wave_angular_amp | slow, resolvable | 23% | 33% | 31% | 19% | 37% | - | 27% |
| wave_angular_amp | still | 75% | 77% | 83% | 70% | 86% | - | 83% |
| wave_disp_amp_max | fast | 0% | 0% | 0% | 0% | 19% | 0% | 0% |
| wave_disp_amp_max | fast, resolvable | 0% | 0% | 0% | 0% | 16% | 0% | 0% |
| wave_disp_amp_max | slow | 1% | 0% | 1% | 0% | 10% | - | 0% |
| wave_disp_amp_max | slow, resolvable | 0% | 0% | 0% | 0% | 7% | - | 0% |
| wave_disp_amp_max | still | 1% | 0% | 2% | 0% | 36% | - | 0% |
| wave_disp_amp_mean | fast | 0% | 0% | 0% | 0% | 21% | 0% | 0% |
| wave_disp_amp_mean | fast, resolvable | 0% | 0% | 0% | 0% | 22% | 0% | 0% |
| wave_disp_amp_mean | slow | 1% | 0% | 0% | 0% | 13% | - | 1% |
| wave_disp_amp_mean | slow, resolvable | 0% | 0% | 1% | 0% | 10% | - | 1% |
| wave_disp_amp_mean | still | 0% | 0% | 2% | 0% | 43% | - | 0% |
| wave_disp_amp_tip | fast | 1% | 0% | 0% | 0% | 27% | 1% | 0% |
| wave_disp_amp_tip | fast, resolvable | 1% | 0% | 0% | 0% | 24% | 1% | 0% |
| wave_disp_amp_tip | slow | 1% | 0% | 1% | 0% | 9% | - | 0% |
| wave_disp_amp_tip | slow, resolvable | 0% | 0% | 0% | 0% | 5% | - | 0% |
| wave_disp_amp_tip | still | 1% | 0% | 2% | 0% | 30% | - | 0% |
| wave_fit_error | fast | 13% | 14% | 37% | 15% | 32% | 21% | 16% |
| wave_fit_error | fast, resolvable | 13% | 15% | 38% | 13% | 34% | 22% | 13% |
| wave_fit_error | slow | 8% | 12% | 13% | 9% | 13% | - | 8% |
| wave_fit_error | slow, resolvable | 8% | 14% | 13% | 3% | 13% | - | 7% |
| wave_fit_error | still | 38% | 42% | 33% | 27% | 43% | - | 31% |
| wave_freq_central_hz | fast | 2% | 0% | 8% | 1% | 8% | 7% | 2% |
| wave_freq_central_hz | fast, resolvable | 2% | 0% | 7% | 1% | 7% | 6% | 2% |
| wave_freq_central_hz | slow | 13% | 9% | 12% | 33% | 24% | - | 12% |
| wave_freq_central_hz | slow, resolvable | 10% | 5% | 9% | 22% | 18% | - | 8% |
| wave_freq_distal_hz | fast | 5% | 1% | 14% | 4% | 18% | 16% | 5% |
| wave_freq_distal_hz | fast, resolvable | 5% | 0% | 11% | 3% | 15% | 16% | 5% |
| wave_freq_distal_hz | slow | 17% | 15% | 10% | 33% | 27% | - | 15% |
| wave_freq_distal_hz | slow, resolvable | 11% | 9% | 6% | 24% | 21% | - | 10% |
| wave_freq_drift_hz | fast | 29% | 22% | 48% | 17% | 49% | 39% | 28% |
| wave_freq_drift_hz | fast, resolvable | 31% | 22% | 48% | 17% | 49% | 39% | 32% |
| wave_freq_drift_hz | slow | 12% | 11% | 15% | 12% | 18% | - | 11% |
| wave_freq_drift_hz | slow, resolvable | 5% | 5% | 3% | 4% | 13% | - | 2% |
| wave_freq_hz | fast | 3% | 1% | 11% | 2% | 12% | 10% | 4% |
| wave_freq_hz | fast, resolvable | 4% | 1% | 10% | 3% | 11% | 10% | 4% |
| wave_freq_hz | slow | 12% | 8% | 9% | 28% | 21% | - | 12% |
| wave_freq_hz | slow, resolvable | 7% | 4% | 5% | 18% | 13% | - | 7% |
| wave_freq_proximal_hz | fast | 7% | 1% | 18% | 4% | 21% | 20% | 7% |
| wave_freq_proximal_hz | fast, resolvable | 9% | 1% | 19% | 5% | 22% | 22% | 8% |
| wave_freq_proximal_hz | slow | 14% | 14% | 15% | 32% | 24% | - | 13% |
| wave_freq_proximal_hz | slow, resolvable | 11% | 10% | 13% | 23% | 20% | - | 10% |
| wave_freq_track_sd_hz | fast | 2% | 2% | 4% | 1% | 9% | 4% | 3% |
| wave_freq_track_sd_hz | fast, resolvable | 2% | 2% | 3% | 1% | 9% | 3% | 4% |
| wave_freq_track_sd_hz | slow | 4% | 10% | 0% | 11% | 7% | - | 2% |
| wave_freq_track_sd_hz | slow, resolvable | 1% | 4% | 0% | 5% | 7% | - | 1% |
| wave_interp_frac | fast | 31% | 12% | 38% | 31% | 82% | 34% | 37% |
| wave_interp_frac | fast, resolvable | 31% | 12% | 34% | 25% | 80% | 33% | 33% |
| wave_interp_frac | slow | 66% | 35% | 73% | 51% | 88% | - | 68% |
| wave_interp_frac | slow, resolvable | 66% | 38% | 74% | 49% | 89% | - | 67% |
| wave_interp_frac | still | 77% | 45% | 82% | 76% | 84% | - | 82% |
| wave_length_px | fast | 1% | 1% | 0% | 1% | 0% | 0% | 1% |
| wave_length_px | fast, resolvable | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| wave_length_px | slow | 5% | 7% | 8% | 4% | 29% | - | 5% |
| wave_length_px | slow, resolvable | 0% | 0% | 0% | 1% | 33% | - | 0% |
| wave_length_px | still | 0% | 0% | 0% | 2% | 30% | - | 0% |
| wave_phase_asym | fast | 12% | 12% | 32% | 12% | 19% | 13% | 12% |
| wave_phase_asym | fast, resolvable | 2% | 2% | 20% | 2% | 9% | 3% | 3% |
| wave_phase_asym | slow | 43% | 38% | 42% | 47% | 53% | - | 38% |
| wave_phase_asym | slow, resolvable | 19% | 12% | 20% | 21% | 34% | - | 17% |
| wave_phase_cycles | fast | 11% | 12% | 12% | 10% | 14% | 10% | 10% |
| wave_phase_cycles | fast, resolvable | 3% | 3% | 2% | 2% | 4% | 2% | 2% |
| wave_phase_cycles | slow | 37% | 36% | 33% | 39% | 43% | - | 34% |
| wave_phase_cycles | slow, resolvable | 10% | 8% | 7% | 11% | 19% | - | 11% |
| wave_phase_rsq | fast | 12% | 15% | 24% | 15% | 26% | 15% | 14% |
| wave_phase_rsq | fast, resolvable | 11% | 15% | 25% | 17% | 27% | 14% | 15% |
| wave_phase_rsq | slow | 33% | 26% | 34% | 38% | 42% | - | 34% |
| wave_phase_rsq | slow, resolvable | 23% | 15% | 21% | 24% | 32% | - | 24% |
| wave_phase_slope | fast | 13% | 12% | 34% | 13% | 21% | 13% | 14% |
| wave_phase_slope | fast, resolvable | 4% | 3% | 23% | 4% | 12% | 5% | 5% |
| wave_phase_slope | slow | 41% | 35% | 37% | 43% | 51% | - | 35% |
| wave_phase_slope | slow, resolvable | 20% | 11% | 19% | 22% | 31% | - | 17% |
| wave_resolvable_hz | fast | 9% | 1% | 4% | 24% | 32% | 8% | 12% |
| wave_resolvable_hz | fast, resolvable | 10% | 1% | 2% | 27% | 37% | 9% | 14% |
| wave_resolvable_hz | slow | 43% | 3% | 13% | 62% | 75% | - | 39% |
| wave_resolvable_hz | slow, resolvable | 45% | 1% | 18% | 62% | 71% | - | 44% |
| wave_resolvable_hz | still | 54% | 1% | 27% | 80% | 77% | - | 56% |
| wave_speed_px_s | fast | 16% | 17% | 27% | 19% | 30% | 26% | 20% |
| wave_speed_px_s | fast, resolvable | 12% | 13% | 26% | 15% | 29% | 22% | 16% |
| wave_speed_px_s | slow | 20% | 13% | 17% | 29% | 30% | - | 19% |
| wave_speed_px_s | slow, resolvable | 11% | 3% | 9% | 16% | 19% | - | 11% |
| wave_static_asym | fast | 1% | 1% | 4% | 3% | 7% | 3% | 3% |
| wave_static_asym | fast, resolvable | 1% | 1% | 3% | 3% | 7% | 2% | 2% |
| wave_static_asym | slow | 10% | 4% | 4% | 15% | 20% | - | 9% |
| wave_static_asym | slow, resolvable | 12% | 3% | 3% | 14% | 20% | - | 9% |
| wave_static_asym | still | 23% | 0% | 12% | 17% | 24% | - | 8% |
| wave_static_mean | fast | 0% | 0% | 0% | 0% | 1% | 0% | 0% |
| wave_static_mean | fast, resolvable | 0% | 0% | 0% | 0% | 2% | 0% | 0% |
| wave_static_mean | slow | 2% | 1% | 0% | 0% | 4% | - | 0% |
| wave_static_mean | slow, resolvable | 1% | 0% | 0% | 0% | 5% | - | 0% |
| wave_static_mean | still | 7% | 0% | 12% | 12% | 27% | - | 8% |
| wave_static_para | fast | 2% | 1% | 4% | 4% | 12% | 4% | 3% |
| wave_static_para | fast, resolvable | 2% | 1% | 4% | 4% | 14% | 4% | 3% |
| wave_static_para | slow | 13% | 5% | 6% | 19% | 23% | - | 11% |
| wave_static_para | slow, resolvable | 12% | 3% | 4% | 16% | 23% | - | 10% |
| wave_static_para | still | 18% | 1% | 9% | 31% | 41% | - | 24% |
| wave_wavelength_px | fast | 3% | 3% | 7% | 3% | 6% | 4% | 3% |
| wave_wavelength_px | fast, resolvable | 2% | 3% | 7% | 3% | 6% | 3% | 4% |
| wave_wavelength_px | slow | 18% | 10% | 18% | 20% | 22% | - | 16% |
| wave_wavelength_px | slow, resolvable | 8% | 2% | 9% | 8% | 13% | - | 8% |
| wave_wavelength_ratio | fast | 4% | 3% | 7% | 4% | 7% | 6% | 4% |
| wave_wavelength_ratio | fast, resolvable | 4% | 4% | 8% | 4% | 7% | 6% | 5% |
| wave_wavelength_ratio | slow | 12% | 5% | 13% | 14% | 15% | - | 12% |
| wave_wavelength_ratio | slow, resolvable | 9% | 3% | 10% | 9% | 11% | - | 8% |
| wave_window_frames | fast | 18% | 2% | 27% | 4% | 55% | 17% | 20% |
| wave_window_frames | fast, resolvable | 21% | 3% | 23% | 5% | 60% | 19% | 23% |
| wave_window_frames | slow | 70% | 18% | 62% | 49% | 95% | - | 69% |
| wave_window_frames | slow, resolvable | 69% | 15% | 63% | 50% | 93% | - | 67% |
| wave_window_frames | still | 65% | 11% | 66% | 23% | 84% | - | 72% |
| wave_xy_fit_error | fast | 9% | 11% | 22% | 6% | 32% | 11% | 9% |
| wave_xy_fit_error | fast, resolvable | 10% | 13% | 25% | 6% | 35% | 12% | 9% |
| wave_xy_fit_error | slow | 11% | 9% | 8% | 6% | 17% | - | 9% |
| wave_xy_fit_error | slow, resolvable | 10% | 10% | 9% | 5% | 20% | - | 11% |
| wave_xy_fit_error | still | 31% | 26% | 28% | 34% | 62% | - | 46% |
