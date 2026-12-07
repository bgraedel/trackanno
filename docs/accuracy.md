# Accuracy of every clip feature

10568 clips of 0.5 s from 491 cells, real noise, 100 fps, 0.325 um/px. Measured with jitter and dropouts unless marked; clean = noise-free keypoints; line = a centerline track. Bias: median error (rel = measured / true - 1). p90: 90th percentile of the absolute error, with its 5-95% interval over resampled cells. CCC: Lin's concordance with the truth over the clips of that beat type. R: share of the real within-behaviour spread not taken up by the error (1 - (error sd / real sd)^2, both robust, so rare gross errors do not show). Off: share of clips whose error exceeds the real within-behaviour sd. Both put the error in the real clips' units first, and judge a wave_* column by the real spread of its inst_* counterpart where there is one. Resolvable: at least 2.5 beat cycles in the spectral window and a wavelength of at least 2.5 keypoint spacings. Range: the spread of the truth over the spread of the error (robust; log scale for relative errors); below 1 the simulator holds the value too fixed to test it, so the row shows the error size only and no CCC. Sim/real: the spread of the truth over the real within-behaviour spread.

## What has a truth

Per beat type, judged on the fast and slow clips, or on their resolvable waves where marked. Still cells hold every beat value at 0, so their rows show the error size only. Context columns follow their own columns.

- Tested, against a truth independent of the pipeline that the simulator varies at least as much as the error: area_mean, area_std, aspect_mean, aspect_std, body_displacement_per_len, body_net_rotation_speed, body_rotation_speed, flagellum_len_mean, inst_amp_asym, inst_amp_mean, inst_amp_para, inst_angle_mean, inst_angle_sd, inst_curvature_mean, inst_direction, inst_freq_hz, inst_freq_sd_hz, inst_phase_asym, inst_phase_slope, inst_wavelength_px, net_displacement, path_length, radius_gyration, speed_mean, speed_median, speed_p90, straightness (fast), tip_angle_std, wave_amp_asym, wave_amp_integral, wave_amp_mean, wave_angular_amp, wave_direction, wave_disp_amp_max, wave_disp_amp_mean, wave_disp_amp_tip, wave_flow_direction, wave_freq_central_hz, wave_freq_distal_hz, wave_freq_drift_hz, wave_freq_hz, wave_freq_proximal_hz, wave_freq_track_sd_hz, wave_length_px, wave_phase_asym, wave_phase_cycles, wave_phase_slope, wave_speed_px_s, wave_static_asym, wave_static_mean, wave_static_para, wave_wavelength_px, wave_wavelength_ratio.
- Error size only, the truth is independent but the simulator holds it too fixed: straightness (slow), wave_phase_rsq.
- Own analysis, the truth is the same analysis of the exact flagellum or the noise-free keypoints, so the row shows what noise does, not whether the value is right: body_len_mean, shape_elongation, shape_extent_mean, shape_extent_std, shape_pc1_mean, shape_pc2_mean, wave_bad_window, wave_censored, wave_fit_error, wave_flow, wave_flow_coherence, wave_resolvable_hz, wave_window_frames, wave_xy_fit_error.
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
| inst_angle_sd | exact angle | still | 22 | 2.21e-15 | +0.152 (+4.47e-12) | 0.339 [0.261-0.411] | 5.8e-15 (error only) | - | 0.00 | 0.58 | 33.2% | 0.0% |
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
| inst_direction | simulator | fast | 291 | | 89.8% right (91.1%) | | | | | | | 0.0% |
| inst_direction | simulator | fast, resolvable | 250 | | 98.1% right (99.8%) | | | | | | | 0.0% |
| inst_direction | simulator | slow | 208 | | 79.9% right (83.9%) | | | | | | | 0.0% |
| inst_direction | simulator | slow, resolvable | 122 | | 93.3% right (99.9%) | | | | | | | 0.0% |
| inst_direction | simulator | still | 22 | - | | | | | | | | |
| inst_excess | no true value | fast | 291 | - | | | | | | | | |
| inst_excess | no true value | fast, resolvable | 250 | - | | | | | | | | |
| inst_excess | no true value | slow | 208 | - | | | | | | | | |
| inst_excess | no true value | slow, resolvable | 122 | - | | | | | | | | |
| inst_excess | no true value | still | 22 | - | | | | | | | | |
| inst_freq_hz | simulator | fast | 291 | 21.2 | -0.0% (+0.0%) | 1.5% [1.3%-1.6%] | 38 | 0.80 [0.70-0.92] | 0.28 | 1.00 | 1.3% | 0.0% |
| inst_freq_hz | simulator | fast, resolvable | 250 | 20.9 | -0.0% (+0.0%) | 1.6% [1.4%-1.9%] | 34 | 0.77 [0.62-0.90] | 0.27 | 1.00 | 1.5% | 0.0% |
| inst_freq_hz | simulator | slow | 208 | 6.28 | +0.1% (+0.0%) | 41.4% [17.3%-86.3%] | 36 | 0.58 [0.46-0.69] | 1.00 | 1.00 | 10.2% | 0.0% |
| inst_freq_hz | simulator | slow, resolvable | 122 | 7.2 | +0.0% (-0.0%) | 5.2% [2.7%-33.0%] | 33 | 0.50 [0.33-0.81] | 0.84 | 1.00 | 6.3% | 0.0% |
| inst_freq_hz | simulator | still | 22 | - | | | | | | | | |
| inst_freq_sd_hz | simulator | fast | 291 | 0.288 | +0.027 (-0.00172) | 0.138 [0.12-0.16] | 5 | 0.73 [0.54-0.97] | 0.06 | 1.00 | 0.1% | 0.0% |
| inst_freq_sd_hz | simulator | fast, resolvable | 250 | 0.304 | +0.0239 (-0.00192) | 0.131 [0.112-0.153] | 5.4 | 0.70 [0.52-0.95] | 0.06 | 1.00 | 0.1% | 0.0% |
| inst_freq_sd_hz | simulator | slow | 208 | 0.0847 | +0.009 (-0.00506) | 1.94 [1.08-2.57] | 1.6 | -0.00 [-0.01-0.01] | 0.06 | 1.00 | 12.3% | 0.0% |
| inst_freq_sd_hz | simulator | slow, resolvable | 122 | 0.101 | +0.00498 (-0.00511) | 0.687 [0.125-1.93] | 2.3 | -0.01 [-0.02-0.01] | 0.07 | 1.00 | 7.5% | 0.0% |
| inst_freq_sd_hz | simulator | still | 22 | - | | | | | | | | |
| inst_phase_asym | exact angle | fast | 291 | 2.98 | -0.0703 (-0.0188) | 5.07 [1.29-15.2] | 7.1 | -0.17 [-0.29--0.03] | 0.87 | 0.99 | 11.1% | 0.0% |
| inst_phase_asym | exact angle | fast, resolvable | 250 | 2.56 | -0.0282 (-0.00156) | 0.548 [0.483-0.65] | 7.5 | 0.95 [0.93-0.97] | 0.71 | 0.99 | 1.1% | 0.0% |
| inst_phase_asym | exact angle | slow | 208 | -4.97 | +0.458 (+0.243) | 17.8 [16-18.3] | 5.2 | -0.14 [-0.17--0.10] | 4.41 | 0.27 | 39.8% | 0.0% |
| inst_phase_asym | exact angle | slow, resolvable | 122 | -3.38 | +0.164 (+0.0421) | 1.3 [0.889-1.99] | 7 | 0.82 [0.69-0.91] | 2.38 | 0.88 | 14.0% | 0.0% |
| inst_phase_asym | exact angle | still | 22 | - | | | | | | | | |
| inst_phase_slope | exact angle | fast | 291 | 0.12 | -0.00337 (-0.000791) | 0.303 [0.0736-0.418] | 4.6 | 0.03 [-0.12-0.18] | 0.45 | 0.99 | 11.5% | 0.0% |
| inst_phase_slope | exact angle | fast, resolvable | 250 | 0.109 | -0.0019 (+0.000573) | 0.027 [0.0224-0.0323] | 4.4 | 0.76 [0.64-0.88] | 0.33 | 0.99 | 2.1% | 0.0% |
| inst_phase_slope | exact angle | slow | 208 | -0.19 | +0.0145 (+0.00399) | 0.792 [0.558-0.951] | 3.3 | -0.16 [-0.21--0.09] | 1.46 | 0.81 | 34.8% | 0.0% |
| inst_phase_slope | exact angle | slow, resolvable | 122 | -0.154 | +0.00487 (+0.000787) | 0.104 [0.0609-0.236] | 3.6 | 0.23 [-0.06-0.59] | 0.71 | 0.96 | 13.0% | 0.0% |
| inst_phase_slope | exact angle | still | 22 | - | | | | | | | | |
| inst_uncertain | no true value | fast | 291 | - | | | | | | | | |
| inst_uncertain | no true value | fast, resolvable | 250 | - | | | | | | | | |
| inst_uncertain | no true value | slow | 208 | - | | | | | | | | |
| inst_uncertain | no true value | slow, resolvable | 122 | - | | | | | | | | |
| inst_uncertain | no true value | still | 22 | - | | | | | | | | |
| inst_wavelength_px | exact angle | fast | 291 | 52.5 | +2.6% (+0.8%) | 64.8% [47.4%-76.0%] | 6 | 0.66 [0.57-0.76] | 0.27 | 1.00 | 1.6% | 0.0% |
| inst_wavelength_px | exact angle | fast, resolvable | 250 | 57.6 | +1.3% (-0.5%) | 25.6% [21.3%-32.3%] | 5.9 | 0.77 [0.66-0.87] | 0.25 | 1.00 | 1.4% | 0.0% |
| inst_wavelength_px | exact angle | slow | 208 | 33 | +7.5% (+2.3%) | 755.2% [457.0%-1316.6%] | 3.7 | -0.10 [-0.18--0.00] | 0.26 | 0.99 | 11.4% | 0.0% |
| inst_wavelength_px | exact angle | slow, resolvable | 122 | 40.9 | +2.9% (+0.4%) | 56.9% [35.5%-101.9%] | 4.1 | 0.53 [0.36-0.70] | 0.20 | 1.00 | 2.7% | 0.0% |
| inst_wavelength_px | exact angle | still | 22 | - | | | | | | | | |

## waveform

| feature | truth | beat | cells | median true | bias (clean) | p90 [5-95%] | range | CCC [5-95%] | sim/real | R | off | missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave_amp_asym | exact angle | fast | 291 | 0.107 | -0.0545 (-0.0256) | 0.194 [0.164-0.213] | 1.8 | 0.50 [0.42-0.58] | 0.60 | 0.89 | 13.6% | 0.0% |
| wave_amp_asym | exact angle | fast, resolvable | 250 | 0.0988 | -0.0463 (-0.0188) | 0.141 [0.127-0.165] | 2.2 | 0.65 [0.58-0.70] | 0.60 | 0.93 | 7.8% | 0.0% |
| wave_amp_asym | exact angle | slow | 208 | 0.308 | -0.0974 (-0.0637) | 0.394 [0.319-0.449] | 1.7 | 0.60 [0.49-0.71] | 0.77 | 0.80 | 14.3% | 0.6% |
| wave_amp_asym | exact angle | slow, resolvable | 122 | 0.294 | -0.0628 (-0.0344) | 0.248 [0.227-0.274] | 2.6 | 0.81 [0.75-0.85] | 0.81 | 0.90 | 5.5% | 0.9% |
| wave_amp_asym | exact angle | still | 22 | 0 | +0.107 (+1.27e-10) | 0.319 [0.284-0.381] | 0 (error only) | - | 0.00 | 0.38 | 37.4% | 1.5% |
| wave_amp_integral | exact angle | fast | 291 | 17.9 | -10.8% (-8.4%) | 54.8% [46.4%-64.7%] | 5 | 0.68 [0.57-0.76] | 2.11 | 0.82 | 22.8% | 0.0% |
| wave_amp_integral | exact angle | fast, resolvable | 250 | 15.4 | -8.0% (-5.7%) | 37.5% [32.0%-40.6%] | 6.2 | 0.94 [0.92-0.95] | 1.79 | 0.91 | 11.5% | 0.0% |
| wave_amp_integral | exact angle | slow | 208 | 19.3 | -7.4% (-12.4%) | 89.2% [84.5%-116.5%] | 2.9 | 0.67 [0.55-0.77] | 1.64 | 0.74 | 25.1% | 0.6% |
| wave_amp_integral | exact angle | slow, resolvable | 122 | 17.6 | +1.9% (-3.8%) | 97.7% [41.5%-327.8%] | 4.8 | 0.96 [0.95-0.97] | 1.34 | 0.94 | 4.2% | 0.9% |
| wave_amp_integral | exact angle | still | 22 | 0 | - (-) | -  | - | - | 0.00 | 0.90 | 13.8% | 1.5% |
| wave_amp_mean | exact angle | fast | 291 | 0.458 | -15.2% (-8.1%) | 52.6% [46.4%-63.2%] | 3.5 | 0.70 [0.62-0.76] | 1.38 | 0.86 | 16.7% | 0.0% |
| wave_amp_mean | exact angle | fast, resolvable | 250 | 0.423 | -12.8% (-5.6%) | 38.6% [34.3%-41.9%] | 5.1 | 0.88 [0.86-0.90] | 1.25 | 0.92 | 6.5% | 0.0% |
| wave_amp_mean | exact angle | slow | 208 | 0.442 | -11.6% (-10.0%) | 86.1% [81.3%-91.3%] | 2.8 | 0.73 [0.65-0.79] | 1.45 | 0.67 | 23.7% | 0.6% |
| wave_amp_mean | exact angle | slow, resolvable | 122 | 0.438 | -3.9% (-3.6%) | 65.7% [30.9%-283.5%] | 5.2 | 0.92 [0.89-0.94] | 1.42 | 0.92 | 4.8% | 0.9% |
| wave_amp_mean | exact angle | still | 22 | 0 | - (-) | -  | - | - | 0.00 | 0.55 | 57.9% | 1.5% |
| wave_angular_amp | exact angle | fast | 291 | 0.976 | +9.6% (-5.3%) | 81.9% [70.8%-110.8%] | 2.4 | 0.62 [0.55-0.68] | 1.70 | 0.75 | 20.8% | 0.0% |
| wave_angular_amp | exact angle | fast, resolvable | 250 | 0.894 | +14.1% (-3.5%) | 98.2% [68.5%-137.3%] | 3 | 0.73 [0.68-0.79] | 1.68 | 0.84 | 13.1% | 0.0% |
| wave_angular_amp | exact angle | slow | 208 | 0.962 | +22.5% (-7.9%) | 172.2% [129.7%-326.2%] | 1.5 | 0.54 [0.49-0.58] | 1.01 | 0.54 | 29.1% | 0.6% |
| wave_angular_amp | exact angle | slow, resolvable | 122 | 0.939 | +31.4% (-3.9%) | 205.5% [103.2%-887.6%] | 2 | 0.63 [0.58-0.68] | 1.00 | 0.75 | 22.5% | 0.9% |
| wave_angular_amp | exact angle | still | 22 | 5.62e-15 | +15132871071203076.0% (+8805436.1%) | 34043444074145664.0% [25975259620898008.0%-39853489078539128.0%] | 0.43 (error only) | - | 0.00 | 0.53 | 74.7% | 1.5% |
| wave_bad_window | same analysis, exact flagellum | fast | 291 | | 70.2% right (99.6%) | | | | | | | 0.0% |
| wave_bad_window | same analysis, exact flagellum | fast, resolvable | 250 | | 70.0% right (100.0%) | | | | | | | 0.0% |
| wave_bad_window | same analysis, exact flagellum | slow | 208 | | 28.5% right (95.8%) | | | | | | | 0.6% |
| wave_bad_window | same analysis, exact flagellum | slow, resolvable | 122 | | 29.1% right (99.3%) | | | | | | | 0.9% |
| wave_bad_window | same analysis, exact flagellum | still | 22 | | 25.6% right (100.0%) | | | | | | | 1.5% |
| wave_censored | same analysis, exact flagellum | fast | 291 | | 87.3% right (100.0%) | | | | | | | 0.0% |
| wave_censored | same analysis, exact flagellum | fast, resolvable | 250 | | 85.8% right (100.0%) | | | | | | | 0.0% |
| wave_censored | same analysis, exact flagellum | slow | 208 | | 31.9% right (97.4%) | | | | | | | 0.6% |
| wave_censored | same analysis, exact flagellum | slow, resolvable | 122 | | 29.1% right (98.8%) | | | | | | | 0.9% |
| wave_censored | same analysis, exact flagellum | still | 22 | | 45.5% right (32.3%) | | | | | | | 1.5% |
| wave_direction | simulator | fast | 291 | | 89.0% right (91.5%) | | | | | | | 0.0% |
| wave_direction | simulator | fast, resolvable | 250 | | 97.1% right (100.0%) | | | | | | | 0.0% |
| wave_direction | simulator | slow | 208 | | 79.3% right (85.9%) | | | | | | | 0.6% |
| wave_direction | simulator | slow, resolvable | 122 | | 93.2% right (100.0%) | | | | | | | 0.9% |
| wave_direction | simulator | still | 22 | - | | | | | | | | |
| wave_disp_amp_max | exact angle | fast | 291 | 7.07 | +25.1% (-0.3%) | 104.0% [85.0%-128.7%] | 3.5 | 0.87 [0.85-0.89] | 0.64 | 0.98 | 0.1% | 0.0% |
| wave_disp_amp_max | exact angle | fast, resolvable | 250 | 7.76 | +22.4% (-0.1%) | 95.9% [72.7%-125.5%] | 4 | 0.88 [0.86-0.90] | 0.69 | 0.98 | 0.1% | 0.0% |
| wave_disp_amp_max | exact angle | slow | 208 | 4.48 | +44.1% (+0.5%) | 727.1% [472.6%-888.8%] | 2.2 | 0.73 [0.66-0.77] | 0.49 | 0.97 | 0.5% | 0.6% |
| wave_disp_amp_max | exact angle | slow, resolvable | 122 | 5.65 | +31.7% (+0.2%) | 215.2% [104.2%-306.5%] | 3.1 | 0.80 [0.75-0.83] | 0.49 | 0.98 | 0.2% | 0.9% |
| wave_disp_amp_max | exact angle | still | 22 | 1.14e-13 | +3120750908908515.0% (+582738.8%) | 6774531217990549.0% [5650561946132843.0%-11033369017483144.0%] | 1.2 | 0.00 [0.00-0.00] | 0.00 | 0.96 | 0.5% | 1.5% |
| wave_disp_amp_mean | exact angle | fast | 291 | 4.01 | +34.2% (+0.6%) | 128.7% [104.7%-155.2%] | 3.2 | 0.82 [0.79-0.84] | 0.56 | 0.98 | 0.2% | 0.0% |
| wave_disp_amp_mean | exact angle | fast, resolvable | 250 | 4.25 | +32.0% (+0.7%) | 129.5% [103.1%-159.7%] | 3.7 | 0.83 [0.79-0.85] | 0.66 | 0.98 | 0.2% | 0.0% |
| wave_disp_amp_mean | exact angle | slow | 208 | 2.22 | +50.2% (-0.4%) | 770.1% [447.3%-971.8%] | 2.2 | 0.74 [0.70-0.79] | 0.56 | 0.97 | 0.6% | 0.6% |
| wave_disp_amp_mean | exact angle | slow, resolvable | 122 | 3.07 | +39.9% (+0.0%) | 218.5% [111.9%-386.2%] | 2.7 | 0.78 [0.72-0.82] | 0.51 | 0.98 | 0.4% | 0.9% |
| wave_disp_amp_mean | exact angle | still | 22 | 6.73e-14 | +2932357243603768.5% (+397683.1%) | 6413972109853536.0% [4354040197024967.0%-8319508268816034.0%] | 1.5 | 0.00 [0.00-0.00] | 0.00 | 0.96 | 0.0% | 1.5% |
| wave_disp_amp_tip | exact angle | fast | 291 | 5.89 | +39.2% (+0.0%) | 210.6% [172.1%-275.5%] | 2.8 | 0.77 [0.74-0.80] | 0.62 | 0.96 | 0.5% | 0.0% |
| wave_disp_amp_tip | exact angle | fast, resolvable | 250 | 6.61 | +34.4% (+0.1%) | 209.9% [170.5%-243.5%] | 3.1 | 0.79 [0.75-0.82] | 0.75 | 0.97 | 0.5% | 0.0% |
| wave_disp_amp_tip | exact angle | slow | 208 | 4.02 | +53.6% (+0.8%) | 884.5% [547.0%-1314.1%] | 1.9 | 0.69 [0.64-0.75] | 0.48 | 0.96 | 0.5% | 0.6% |
| wave_disp_amp_tip | exact angle | slow, resolvable | 122 | 5.22 | +35.5% (+0.3%) | 208.7% [123.4%-352.1%] | 2.7 | 0.78 [0.73-0.83] | 0.42 | 0.97 | 0.0% | 0.9% |
| wave_disp_amp_tip | exact angle | still | 22 | 9.46e-14 | +3864647883792701.0% (+430607.8%) | 9830867990886500.0% [7882956694081714.0%-17086006224334160.0%] | 1.1 | 0.00 [0.00-0.00] | 0.00 | 0.96 | 0.5% | 1.5% |
| wave_excess | no true value | fast | 291 | - | | | | | | | | |
| wave_excess | no true value | fast, resolvable | 250 | - | | | | | | | | |
| wave_excess | no true value | slow | 208 | - | | | | | | | | |
| wave_excess | no true value | slow, resolvable | 122 | - | | | | | | | | |
| wave_excess | no true value | still | 22 | - | | | | | | | | |
| wave_fit_error | same analysis, exact flagellum | fast | 291 | 0.37 | +0.0501 (-0.000718) | 0.221 [0.193-0.243] | - | 0.73 [0.67-0.77] | 1.08 | 0.83 | 13.1% | 0.0% |
| wave_fit_error | same analysis, exact flagellum | fast, resolvable | 250 | 0.374 | +0.0575 (-0.000367) | 0.222 [0.187-0.256] | - | 0.75 [0.70-0.79] | 1.16 | 0.85 | 12.8% | 0.0% |
| wave_fit_error | same analysis, exact flagellum | slow | 208 | 0.107 | +0.0285 (-0.00226) | 0.163 [0.142-0.188] | - | 0.58 [0.48-0.67] | 0.58 | 0.87 | 8.5% | 0.6% |
| wave_fit_error | same analysis, exact flagellum | slow, resolvable | 122 | 0.12 | +0.0297 (-0.00158) | 0.161 [0.135-0.18] | - | 0.66 [0.58-0.72] | 0.65 | 0.89 | 7.7% | 0.9% |
| wave_fit_error | same analysis, exact flagellum | still | 22 | 0.0222 | +0.115 (+3.22e-06) | 0.564 [0.292-0.696] | - | -0.00 [-0.00-0.00] | 0.00 | 0.69 | 38.3% | 1.5% |
| wave_flow | exact keypoints | fast | 291 | -0.703 | +0.0515 (+0) | 0.243 [0.216-0.268] | - | 0.92 [0.89-0.95] | 0.50 | 0.95 | 5.5% | 0.0% |
| wave_flow | exact keypoints | fast, resolvable | 250 | -0.724 | +0.06 (+0) | 0.26 [0.232-0.283] | - | 0.70 [0.63-0.75] | 0.39 | 0.95 | 6.4% | 0.0% |
| wave_flow | exact keypoints | slow | 208 | 0.674 | -0.318 (+0) | 0.767 [0.717-0.803] | - | 0.43 [0.37-0.50] | 1.32 | -2.07 | 73.4% | 0.0% |
| wave_flow | exact keypoints | slow, resolvable | 122 | 0.761 | -0.374 (+0) | 0.688 [0.65-0.733] | - | 0.20 [0.15-0.26] | 0.87 | -1.01 | 69.0% | 0.0% |
| wave_flow | exact keypoints | still | 22 | - | | | | | | | | |
| wave_flow_coherence | exact keypoints | fast | 291 | 0.714 | -0.0564 (+0) | 0.228 [0.204-0.254] | - | 0.78 [0.73-0.82] | 0.47 | 0.95 | 5.8% | 0.0% |
| wave_flow_coherence | exact keypoints | fast, resolvable | 250 | 0.724 | -0.0595 (+0) | 0.245 [0.212-0.271] | - | 0.71 [0.65-0.77] | 0.42 | 0.95 | 6.8% | 0.0% |
| wave_flow_coherence | exact keypoints | slow | 208 | 0.715 | -0.373 (+0) | 0.663 [0.627-0.704] | - | 0.19 [0.14-0.24] | 1.26 | -1.76 | 76.2% | 0.0% |
| wave_flow_coherence | exact keypoints | slow, resolvable | 122 | 0.762 | -0.342 (+0) | 0.614 [0.577-0.654] | - | 0.22 [0.16-0.28] | 1.11 | -1.29 | 75.3% | 0.0% |
| wave_flow_coherence | exact keypoints | still | 22 | - | | | | | | | | |
| wave_flow_direction | simulator | fast | 291 | | 90.6% right (91.8%) | | | | | | | 0.0% |
| wave_flow_direction | simulator | fast, resolvable | 250 | | 98.7% right (100.0%) | | | | | | | 0.0% |
| wave_flow_direction | simulator | slow | 208 | | 74.5% right (80.2%) | | | | | | | 0.0% |
| wave_flow_direction | simulator | slow, resolvable | 122 | | 90.9% right (99.9%) | | | | | | | 0.0% |
| wave_flow_direction | simulator | still | 22 | - | | | | | | | | |
| wave_freq_central_hz | simulator | fast | 291 | 21.3 | -0.1% (+0.0%) | 4.4% [3.7%-5.2%] | 35 | 0.69 [0.59-0.80] | 0.27 | 1.00 | 1.8% | 0.0% |
| wave_freq_central_hz | simulator | fast, resolvable | 250 | 21 | -0.1% (+0.0%) | 4.7% [3.8%-5.8%] | 31 | 0.66 [0.53-0.80] | 0.26 | 1.00 | 1.9% | 0.0% |
| wave_freq_central_hz | simulator | slow | 208 | 6.28 | +0.4% (+0.0%) | 74.7% [54.7%-87.7%] | 9.4 | 0.35 [0.27-0.46] | 0.95 | 0.99 | 11.1% | 0.6% |
| wave_freq_central_hz | simulator | slow, resolvable | 122 | 7.25 | +0.2% (+0.0%) | 42.3% [25.4%-85.8%] | 10 | 0.33 [0.21-0.57] | 0.78 | 1.00 | 8.0% | 0.9% |
| wave_freq_central_hz | simulator | still | 22 | - | | | | | | | | |
| wave_freq_distal_hz | simulator | fast | 291 | 21.3 | -0.1% (+0.0%) | 17.9% [5.5%-60.7%] | 30 | 0.51 [0.41-0.61] | 0.28 | 1.00 | 4.8% | 0.0% |
| wave_freq_distal_hz | simulator | fast, resolvable | 250 | 21 | -0.1% (+0.0%) | 33.6% [6.3%-64.9%] | 26 | 0.48 [0.37-0.61] | 0.27 | 1.00 | 5.0% | 0.0% |
| wave_freq_distal_hz | simulator | slow | 208 | 6.28 | +0.6% (+0.0%) | 115.6% [91.2%-157.1%] | 5.5 | 0.19 [0.11-0.27] | 0.72 | 0.99 | 14.4% | 0.6% |
| wave_freq_distal_hz | simulator | slow, resolvable | 122 | 7.25 | +0.3% (+0.0%) | 68.2% [46.3%-103.1%] | 8.3 | 0.25 [0.12-0.45] | 0.59 | 1.00 | 8.5% | 0.9% |
| wave_freq_distal_hz | simulator | still | 22 | - | | | | | | | | |
| wave_freq_drift_hz | simulator | fast | 291 | 0.721 | +0.0132 (+0.0297) | 0.66 [0.553-0.756] | 4.8 | 0.80 [0.76-0.84] | 1.24 | 0.93 | 13.8% | 10.6% |
| wave_freq_drift_hz | simulator | fast, resolvable | 250 | 0.723 | +0.012 (+0.0293) | 0.705 [0.589-0.804] | 4.3 | 0.78 [0.73-0.82] | 1.26 | 0.92 | 15.3% | 11.2% |
| wave_freq_drift_hz | simulator | slow | 208 | 0.183 | -0.00896 (+0.0155) | 0.44 [0.338-0.627] | 1.9 | 0.29 [0.13-0.45] | 0.18 | 0.99 | 3.5% | 48.7% |
| wave_freq_drift_hz | simulator | slow, resolvable | 122 | 0.199 | -0.012 (+0.0174) | 0.253 [0.185-0.309] | 2.6 | 0.73 [0.60-0.84] | 0.20 | 0.99 | 0.0% | 51.5% |
| wave_freq_drift_hz | simulator | still | 22 | - | | | | | | | | |
| wave_freq_hz | simulator | fast | 291 | 21.3 | -0.1% (+0.0%) | 4.6% [3.8%-5.6%] | 37 | 0.64 [0.53-0.73] | 0.29 | 1.00 | 3.2% | 0.0% |
| wave_freq_hz | simulator | fast, resolvable | 250 | 21 | -0.1% (+0.0%) | 5.1% [4.1%-6.9%] | 32 | 0.59 [0.45-0.72] | 0.28 | 1.00 | 3.7% | 0.0% |
| wave_freq_hz | simulator | slow | 208 | 6.28 | +0.4% (+0.0%) | 80.0% [60.2%-98.5%] | 9.4 | 0.40 [0.29-0.51] | 0.83 | 0.99 | 10.4% | 0.6% |
| wave_freq_hz | simulator | slow, resolvable | 122 | 7.25 | +0.2% (+0.0%) | 43.0% [27.1%-78.7%] | 12 | 0.43 [0.26-0.65] | 0.68 | 1.00 | 6.2% | 0.9% |
| wave_freq_hz | simulator | still | 22 | - | | | | | | | | |
| wave_freq_proximal_hz | simulator | fast | 291 | 21.3 | -0.1% (+0.0%) | 50.0% [9.6%-73.2%] | 30 | 0.43 [0.34-0.51] | 0.33 | 1.00 | 7.9% | 0.0% |
| wave_freq_proximal_hz | simulator | fast, resolvable | 250 | 21 | -0.1% (+0.0%) | 66.7% [35.9%-75.8%] | 25 | 0.37 [0.28-0.47] | 0.31 | 1.00 | 9.1% | 0.0% |
| wave_freq_proximal_hz | simulator | slow | 208 | 6.28 | +0.3% (+0.0%) | 76.3% [63.4%-89.3%] | 6.5 | 0.39 [0.28-0.53] | 1.01 | 0.98 | 14.0% | 0.6% |
| wave_freq_proximal_hz | simulator | slow, resolvable | 122 | 7.25 | +0.2% (+0.0%) | 55.0% [42.0%-80.2%] | 6.8 | 0.26 [0.12-0.51] | 0.82 | 0.99 | 10.7% | 0.9% |
| wave_freq_proximal_hz | simulator | still | 22 | - | | | | | | | | |
| wave_freq_track_sd_hz | simulator | fast | 291 | 0.954 | +0.0563 (+0.0604) | 1.11 [0.896-1.88] | 7.6 | 0.53 [0.42-0.64] | 0.13 | 1.00 | 2.8% | 8.5% |
| wave_freq_track_sd_hz | simulator | fast, resolvable | 250 | 0.954 | +0.0539 (+0.0607) | 1.11 [0.896-1.88] | 7.3 | 0.47 [0.35-0.60] | 0.13 | 1.00 | 2.9% | 8.9% |
| wave_freq_track_sd_hz | simulator | slow | 208 | 0.238 | +0.0318 (+0.0198) | 3.05 [2.04-4.97] | 3.5 | 0.53 [0.38-0.69] | 0.04 | 1.00 | 5.1% | 42.5% |
| wave_freq_track_sd_hz | simulator | slow, resolvable | 122 | 0.276 | +0.027 (+0.0206) | 2.04 [0.178-3.05] | 6.2 | 0.74 [0.61-0.84] | 0.04 | 1.00 | 2.6% | 47.3% |
| wave_freq_track_sd_hz | simulator | still | 22 | - | | | | | | | | |
| wave_interp_frac | input | fast | 291 | 0.0533 | +0.0142 (-) | 0.177 [0.161-0.192] | - | 0.10 [0.08-0.14] | 0.29 | 0.90 | 31.5% | 0.0% |
| wave_interp_frac | input | fast, resolvable | 250 | 0.0533 | +0.0133 (-) | 0.177 [0.156-0.19] | - | 0.10 [0.07-0.14] | 0.29 | 0.91 | 31.3% | 0.0% |
| wave_interp_frac | input | slow | 208 | 0.0533 | +0.0973 (-) | 0.236 [0.222-0.247] | - | 0.04 [0.02-0.05] | 0.35 | -2.36 | 65.8% | 0.6% |
| wave_interp_frac | input | slow, resolvable | 122 | 0.0533 | +0.107 (-) | 0.248 [0.23-0.273] | - | 0.03 [0.02-0.06] | 0.35 | -3.17 | 66.2% | 0.9% |
| wave_interp_frac | input | still | 22 | 0.0533 | +0.133 (-) | 0.256 [0.227-0.276] | - | 0.02 [-0.01-0.05] | 0.49 | -6.63 | 77.4% | 1.5% |
| wave_length_px | simulator | fast | 291 | 54 | +3.2% (-0.0%) | 12.5% [10.3%-13.5%] | 20 | 0.99 [0.99-1.00] | 3.22 | 0.99 | 0.5% | 0.0% |
| wave_length_px | simulator | fast, resolvable | 250 | 48.4 | +3.8% (-0.0%) | 12.8% [10.5%-14.6%] | 22 | 1.00 [1.00-1.00] | 2.80 | 1.00 | 0.0% | 0.0% |
| wave_length_px | simulator | slow | 208 | 53.8 | +4.4% (-0.8%) | 23.0% [18.5%-25.9%] | 9.1 | 0.98 [0.98-0.99] | 4.34 | 0.92 | 5.4% | 0.6% |
| wave_length_px | simulator | slow, resolvable | 122 | 42.6 | +6.8% (-0.3%) | 25.2% [20.7%-29.4%] | 11 | 0.99 [0.99-0.99] | 3.88 | 0.97 | 0.0% | 0.9% |
| wave_length_px | simulator | still | 22 | 31.8 | +8.1% (-0.1%) | 24.9% [19.4%-34.3%] | 8.7 | 0.98 [0.97-0.99] | 1.56 | 0.95 | 0.0% | 1.5% |
| wave_phase_asym | exact angle | fast | 291 | 2.97 | +0.00842 (-0.027) | 5.74 [1.69-15.1] | 6.5 | -0.17 [-0.28--0.04] | 0.86 | 0.98 | 12.2% | 0.0% |
| wave_phase_asym | exact angle | fast, resolvable | 250 | 2.56 | +0.0438 (-0.00106) | 0.599 [0.515-0.674] | 7 | 0.91 [0.88-0.94] | 0.71 | 0.99 | 2.2% | 0.0% |
| wave_phase_asym | exact angle | slow | 208 | -4.97 | +0.43 (+0.141) | 17.9 [15.8-20] | 3.9 | -0.12 [-0.15--0.09] | 4.41 | -0.26 | 42.6% | 0.6% |
| wave_phase_asym | exact angle | slow, resolvable | 122 | -3.38 | +0.0429 (+0.0182) | 1.69 [1.28-2.29] | 5.3 | 0.82 [0.74-0.88] | 2.38 | 0.80 | 19.0% | 0.9% |
| wave_phase_asym | exact angle | still | 22 | - | | | | | | | | |
| wave_phase_cycles | exact angle | fast | 291 | 0.952 | +0.0722 (+0.0536) | 0.925 [0.568-1.3] | 3.2 | 0.50 [0.39-0.62] | 0.98 | 0.91 | 11.4% | 0.0% |
| wave_phase_cycles | exact angle | fast, resolvable | 250 | 0.806 | +0.113 (+0.102) | 0.418 [0.386-0.443] | 2.9 | 0.84 [0.81-0.88] | 0.75 | 0.94 | 2.5% | 0.0% |
| wave_phase_cycles | exact angle | slow | 208 | 1.57 | -0.0974 (-0.0164) | 4.8 [2.8-5.69] | 3.2 | -0.01 [-0.03-0.03] | 3.56 | -0.25 | 39.5% | 0.6% |
| wave_phase_cycles | exact angle | slow, resolvable | 122 | 1.1 | +0.0269 (+0.0522) | 0.409 [0.355-0.489] | 3.8 | 0.87 [0.81-0.91] | 1.93 | 0.76 | 13.6% | 0.9% |
| wave_phase_cycles | exact angle | still | 22 | - | | | | | | | | |
| wave_phase_rsq | exact angle | fast | 291 | 0.99 | -0.0165 (-0.0136) | 0.303 [0.226-0.406] | 0.42 (error only) | - | 0.05 | 0.99 | 15.5% | 0.0% |
| wave_phase_rsq | exact angle | fast, resolvable | 250 | 0.987 | -0.0174 (-0.0127) | 0.288 [0.218-0.356] | 0.42 (error only) | - | 0.06 | 0.98 | 14.7% | 0.0% |
| wave_phase_rsq | exact angle | slow | 208 | 0.998 | -0.0791 (-0.0104) | 0.824 [0.758-0.864] | 0.025 (error only) | - | 0.01 | 0.77 | 36.1% | 0.6% |
| wave_phase_rsq | exact angle | slow, resolvable | 122 | 0.997 | -0.0273 (-0.00723) | 0.727 [0.545-0.822] | 0.085 (error only) | - | 0.01 | 0.97 | 25.2% | 0.9% |
| wave_phase_rsq | exact angle | still | 22 | - | | | | | | | | |
| wave_phase_slope | exact angle | fast | 291 | 0.12 | -0.00395 (-0.00107) | 0.363 [0.124-0.418] | 4.1 | 0.01 [-0.10-0.19] | 0.45 | 0.99 | 13.1% | 0.0% |
| wave_phase_slope | exact angle | fast, resolvable | 250 | 0.109 | -0.00213 (+0.000405) | 0.0368 [0.0297-0.0495] | 4.1 | 0.59 [0.46-0.72] | 0.33 | 0.99 | 3.7% | 0.0% |
| wave_phase_slope | exact angle | slow | 208 | -0.19 | +0.0313 (+0.00391) | 0.788 [0.553-0.907] | 1.9 | -0.17 [-0.21--0.13] | 1.44 | 0.44 | 41.2% | 0.6% |
| wave_phase_slope | exact angle | slow, resolvable | 122 | -0.154 | +0.0101 (-0.00059) | 0.156 [0.0877-0.234] | 2.4 | 0.22 [0.04-0.46] | 0.71 | 0.91 | 19.7% | 0.9% |
| wave_phase_slope | exact angle | still | 22 | - | | | | | | | | |
| wave_resolvable_hz | same analysis, exact flagellum | fast | 291 | 3.33 | +0 (+0) | 5.3 [4.16-6.96] | - | 0.00 [-0.00-0.00] | 0.00 | 1.00 | 8.9% | 0.0% |
| wave_resolvable_hz | same analysis, exact flagellum | fast, resolvable | 250 | 3.33 | +0 (+0) | 6.3 [4.86-8.03] | - | -0.00 [-0.00-0.00] | 0.00 | 1.00 | 10.5% | 0.0% |
| wave_resolvable_hz | same analysis, exact flagellum | slow | 208 | 3.33 | +4.73 (+0) | 19.4 [17.5-19.4] | - | -0.00 [-0.00-0.00] | 0.00 | -0.15 | 42.6% | 0.6% |
| wave_resolvable_hz | same analysis, exact flagellum | slow, resolvable | 122 | 3.33 | +4.88 (+0) | 19.4 [15.9-21.7] | - | -0.00 [-0.00-0.00] | 0.00 | -0.22 | 45.3% | 0.9% |
| wave_resolvable_hz | same analysis, exact flagellum | still | 22 | 3.33 | +8.03 (+0) | 24.4 [19.4-24.4] | - | -0.00 [-0.00-0.00] | 0.00 | -2.46 | 54.4% | 1.5% |
| wave_speed_px_s | exact angle | fast | 291 | -1.07e+03 | +1.0% (-0.8%) | 222.6% [102.4%-264.2%] | 5.9 | 0.38 [0.26-0.55] | 1.39 | 0.94 | 20.9% | 0.0% |
| wave_speed_px_s | exact angle | fast, resolvable | 250 | -1.21e+03 | +1.4% (-0.5%) | 41.7% [30.8%-73.2%] | 5.9 | 0.42 [0.24-0.57] | 1.26 | 0.96 | 12.5% | 0.0% |
| wave_speed_px_s | exact angle | slow | 208 | 172 | +5.1% (-0.4%) | 1792.1% [1055.0%-2594.0%] | 3.9 | 0.02 [-0.04-0.09] | 0.40 | 0.95 | 27.6% | 0.6% |
| wave_speed_px_s | exact angle | slow, resolvable | 122 | 273 | +4.8% (-0.3%) | 290.6% [202.1%-599.3%] | 3.6 | 0.21 [0.06-0.38] | 0.36 | 0.99 | 14.7% | 0.9% |
| wave_speed_px_s | exact angle | still | 22 | - | | | | | | | | |
| wave_static_asym | exact angle | fast | 291 | 0.125 | +0.00693 (-1.38e-05) | 0.0747 [0.0649-0.0921] | 10 | 0.93 [0.89-0.96] | 0.81 | 0.99 | 1.4% | 0.0% |
| wave_static_asym | exact angle | fast, resolvable | 250 | 0.129 | +0.00692 (-2.62e-05) | 0.0828 [0.0694-0.101] | 9.7 | 0.93 [0.89-0.97] | 0.78 | 0.99 | 1.3% | 0.0% |
| wave_static_asym | exact angle | slow | 208 | 1.2 | +0.108 (+0.00233) | 0.404 [0.35-0.532] | 5.7 | 0.75 [0.63-0.87] | 1.82 | 0.90 | 10.3% | 0.6% |
| wave_static_asym | exact angle | slow, resolvable | 122 | 1.11 | +0.123 (+0.00135) | 0.421 [0.333-0.558] | 5.8 | 0.71 [0.55-0.87] | 1.75 | 0.91 | 11.5% | 0.9% |
| wave_static_asym | exact angle | still | 22 | 1.87 | +0.135 (-0.0116) | 0.416 [0.343-0.47] | 5.3 | 0.98 [0.96-0.99] | 3.86 | 0.59 | 23.1% | 1.5% |
| wave_static_mean | exact angle | fast | 291 | 0.274 | +0.00344 (-0.00296) | 0.036 [0.0323-0.0399] | 13 | 1.00 [0.99-1.00] | 0.67 | 1.00 | 0.1% | 0.0% |
| wave_static_mean | exact angle | fast, resolvable | 250 | 0.265 | +0.00373 (-0.00301) | 0.0385 [0.0343-0.0453] | 13 | 0.99 [0.99-1.00] | 0.66 | 1.00 | 0.1% | 0.0% |
| wave_static_mean | exact angle | slow | 208 | 0.891 | +0.042 (-0.0118) | 0.172 [0.147-0.195] | 8.5 | 0.97 [0.94-0.98] | 1.27 | 0.98 | 1.9% | 0.6% |
| wave_static_mean | exact angle | slow, resolvable | 122 | 0.869 | +0.0476 (-0.011) | 0.178 [0.146-0.21] | 8.3 | 0.97 [0.96-0.98] | 1.14 | 0.98 | 0.8% | 0.9% |
| wave_static_mean | exact angle | still | 22 | 0.993 | +0.074 (-0.0273) | 0.261 [0.185-0.293] | 11 | 0.99 [0.98-0.99] | 4.31 | 0.85 | 6.8% | 1.5% |
| wave_static_para | exact angle | fast | 291 | 0.0171 | +0.000811 (-7.96e-05) | 0.0798 [0.0659-0.0926] | 2.1 | 0.72 [0.64-0.79] | 0.28 | 0.98 | 1.9% | 0.0% |
| wave_static_para | exact angle | fast, resolvable | 250 | 0.017 | +0.000524 (-7.85e-05) | 0.0861 [0.0744-0.103] | 2 | 0.69 [0.62-0.76] | 0.27 | 0.98 | 2.1% | 0.0% |
| wave_static_para | exact angle | slow | 208 | 0.305 | +0.0355 (+0.00435) | 0.271 [0.241-0.368] | 3.7 | 0.68 [0.52-0.84] | 1.45 | 0.84 | 12.6% | 0.6% |
| wave_static_para | exact angle | slow, resolvable | 122 | 0.304 | +0.03 (+0.00159) | 0.258 [0.212-0.393] | 3.7 | 0.60 [0.36-0.86] | 1.33 | 0.87 | 11.5% | 0.9% |
| wave_static_para | exact angle | still | 22 | 0.519 | +0.00291 (-0.00966) | 0.228 [0.202-0.258] | 8.1 | 0.97 [0.95-0.98] | 3.87 | 0.73 | 17.8% | 1.5% |
| wave_wavelength_px | exact angle | fast | 291 | 52.6 | +3.0% (+1.0%) | 73.0% [59.0%-90.7%] | 5.5 | 0.60 [0.50-0.70] | 0.28 | 1.00 | 2.7% | 0.0% |
| wave_wavelength_px | exact angle | fast, resolvable | 250 | 57.5 | +1.7% (-0.3%) | 34.5% [28.1%-43.1%] | 5.3 | 0.70 [0.58-0.79] | 0.25 | 1.00 | 2.3% | 0.0% |
| wave_wavelength_px | exact angle | slow | 208 | 33.1 | +16.4% (+2.1%) | 1469.6% [966.4%-2423.7%] | 2.1 | -0.13 [-0.18--0.06] | 0.26 | 0.98 | 18.4% | 0.6% |
| wave_wavelength_px | exact angle | slow, resolvable | 122 | 40.9 | +5.9% (-0.3%) | 152.0% [77.6%-286.2%] | 2.7 | 0.16 [-0.01-0.34] | 0.20 | 1.00 | 8.2% | 0.9% |
| wave_wavelength_px | exact angle | still | 22 | - | | | | | | | | |
| wave_wavelength_ratio | exact angle | fast | 291 | 0.952 | -0.8% (+1.2%) | 77.9% [55.9%-89.6%] | 6.7 | 0.77 [0.72-0.83] | 0.25 | 1.00 | 4.2% | 0.0% |
| wave_wavelength_ratio | exact angle | fast, resolvable | 250 | 1.11 | -2.1% (-0.1%) | 36.2% [27.3%-44.8%] | 7.7 | 0.82 [0.75-0.88] | 0.24 | 1.00 | 4.8% | 0.0% |
| wave_wavelength_ratio | exact angle | slow | 208 | 0.569 | +9.5% (+3.5%) | 1435.9% [964.6%-2234.1%] | 2.8 | 0.11 [0.02-0.20] | 0.24 | 0.99 | 17.0% | 0.6% |
| wave_wavelength_ratio | exact angle | slow, resolvable | 122 | 0.835 | +0.8% (+1.0%) | 111.8% [60.7%-208.5%] | 5.4 | 0.60 [0.49-0.74] | 0.26 | 1.00 | 12.0% | 0.9% |
| wave_wavelength_ratio | exact angle | still | 22 | - | | | | | | | | |
| wave_window_frames | same analysis, exact flagellum | fast | 291 | 75 | +0 (+0) | 46 [39.5-50] | - | 0.00 [0.00-0.00] | 0.00 | 1.00 | 17.9% | 0.0% |
| wave_window_frames | same analysis, exact flagellum | fast, resolvable | 250 | 75 | +0 (+0) | 49 [45-53] | - | 0.00 [0.00-0.00] | 0.00 | 1.00 | 20.7% | 0.0% |
| wave_window_frames | same analysis, exact flagellum | slow | 208 | 75 | -44 (+0) | 64 [63-64] | - | 0.00 [0.00-0.00] | 0.00 | -0.16 | 69.8% | 0.6% |
| wave_window_frames | same analysis, exact flagellum | slow, resolvable | 122 | 75 | -44.5 (+0) | 64 [62.5-65] | - | 0.00 [0.00-0.00] | 0.00 | -0.16 | 68.8% | 0.9% |
| wave_window_frames | same analysis, exact flagellum | still | 22 | 75 | -53 (+0) | 66 [63-66] | - | 0.00 [0.00-0.00] | 0.00 | 0.60 | 65.3% | 1.5% |
| wave_xy_fit_error | same analysis, exact flagellum | fast | 291 | 0.0472 | +0.00723 (-0.000443) | 0.0411 [0.0359-0.0466] | - | 0.78 [0.74-0.82] | 0.83 | 0.93 | 9.0% | 0.0% |
| wave_xy_fit_error | same analysis, exact flagellum | fast, resolvable | 250 | 0.049 | +0.00826 (-0.000309) | 0.0428 [0.0364-0.0485] | - | 0.78 [0.74-0.83] | 0.88 | 0.94 | 9.7% | 0.0% |
| wave_xy_fit_error | same analysis, exact flagellum | slow | 208 | 0.0366 | +0.0147 (-0.000124) | 0.0826 [0.0709-0.0949] | - | 0.37 [0.26-0.53] | 0.43 | 0.92 | 11.4% | 0.6% |
| wave_xy_fit_error | same analysis, exact flagellum | slow, resolvable | 122 | 0.0464 | +0.0124 (-0.000192) | 0.0775 [0.0688-0.0901] | - | 0.47 [0.36-0.56] | 0.50 | 0.89 | 10.3% | 0.9% |
| wave_xy_fit_error | same analysis, exact flagellum | still | 22 | 0.00939 | +0.0357 (-6.93e-12) | 0.124 [0.0758-0.221] | - | 0.16 [0.12-0.18] | 0.25 | 0.69 | 31.3% | 1.5% |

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
| net_displacement | swimming | fast | 291 | 14.7 | +0.147 (+0.000583) | 1.23 [1.2-1.27] | 11 | 1.00 [0.99-1.00] | 1.09 | 0.99 | 0.0% | 0.0% |
| net_displacement | swimming | slow | 208 | 4.49 | +0.0693 (+0.000434) | 1.16 [1.14-1.18] | 2.6 | 0.92 [0.91-0.92] | 0.49 | 0.97 | 0.0% | 0.0% |
| net_displacement | swimming | still | 22 | 0 | +0.9 (+0.0435) | 2.14 [1.43-2.95] | 0 (error only) | - | 0.00 | 0.97 | 3.7% | 0.0% |
| path_length | swimming | fast | 291 | 15.8 | +0.109 (-0.0371) | 1.98 [1.69-2.16] | 19 | 0.99 [0.99-0.99] | 1.28 | 1.00 | 0.0% | 0.0% |
| path_length | swimming | slow | 208 | 4.76 | +0.398 (-0.0116) | 0.963 [0.911-1.01] | 4.9 | 0.94 [0.93-0.94] | 0.29 | 1.00 | 0.0% | 0.0% |
| path_length | swimming | still | 22 | 0 | +2.21 (+0.045) | 3.16 [2.87-3.53] | 0 (error only) | - | 0.00 | 0.97 | 13.8% | 0.0% |
| present_frac | input | fast | 291 | 0.98 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 2.00 | 1.00 | 0.0% | 0.0% |
| present_frac | input | slow | 208 | 0.98 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 2.00 | 1.00 | 0.0% | 0.0% |
| present_frac | input | still | 22 | 0.98 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | - | - | - | 0.0% |
| radius_gyration | swimming | fast | 291 | 4.51 | +0.0753 (+0.000142) | 0.624 [0.582-0.651] | 16 | 0.99 [0.99-0.99] | 1.24 | 0.99 | 0.0% | 0.0% |
| radius_gyration | swimming | slow | 208 | 1.36 | +0.158 (+0.000145) | 0.317 [0.305-0.328] | 4.7 | 0.92 [0.91-0.93] | 0.33 | 0.99 | 0.0% | 0.0% |
| radius_gyration | swimming | still | 22 | 8.06e-13 | +0.655 (+0.0131) | 0.895 [0.729-1.05] | 8.6e-12 (error only) | - | 0.00 | 0.99 | 14.6% | 0.0% |
| speed_mean | swimming | fast | 291 | 32.3 | +0.253 (-0.0732) | 4.05 [3.46-4.43] | 20 | 0.99 [0.99-0.99] | 1.23 | 1.00 | 0.0% | 0.0% |
| speed_mean | swimming | slow | 208 | 9.72 | +0.821 (-0.0246) | 1.98 [1.87-2.07] | 5 | 0.93 [0.93-0.94] | 0.29 | 1.00 | 0.0% | 0.0% |
| speed_mean | swimming | still | 22 | 0 | +4.53 (+0.0919) | 6.44 [5.8-7.14] | 0 (error only) | - | 0.00 | 0.98 | 4.4% | 0.0% |
| speed_median | swimming | fast | 291 | 31.8 | +0.387 (-0.0647) | 4.12 [3.79-4.44] | 11 | 0.99 [0.99-0.99] | 1.24 | 0.99 | 0.0% | 0.0% |
| speed_median | swimming | slow | 208 | 9.59 | +0.809 (-0.0246) | 2.31 [2.2-2.43] | 3.6 | 0.92 [0.91-0.93] | 0.32 | 0.99 | 0.0% | 0.0% |
| speed_median | swimming | still | 22 | 0 | +4.31 (+0.092) | 6.43 [5.65-7.16] | 0 (error only) | - | 0.00 | 0.97 | 12.6% | 0.0% |
| speed_p90 | swimming | fast | 291 | 38.2 | +1.83 (-0.29) | 7.26 [6.62-7.7] | 6.7 | 0.98 [0.97-0.98] | 0.80 | 0.99 | 0.0% | 0.0% |
| speed_p90 | swimming | slow | 208 | 11.4 | +3.49 (-0.0984) | 5.79 [5.61-5.96] | 2.5 | 0.65 [0.62-0.67] | 0.20 | 0.99 | 0.0% | 0.0% |
| speed_p90 | swimming | still | 22 | 0 | +7.68 (+0.121) | 10.9 [9.78-12.5] | 0 (error only) | - | 0.00 | 0.98 | 0.0% | 0.0% |
| straightness | swimming | fast | 291 | 0.956 | -0.000782 (+0.00368) | 0.0619 [0.0592-0.0647] | 1.8 | 0.79 [0.75-0.81] | 0.14 | 0.99 | 0.0% | 1.2% |
| straightness | swimming | slow | 208 | 0.956 | -0.0101 (+0.00664) | 0.134 [0.116-0.149] | 0.87 (error only) | - | 0.25 | 0.96 | 0.4% | 88.0% |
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
| body_net_rotation_speed | swimming | fast | 291 | 2.12 | +0.00526 (+0.00221) | 0.194 [0.18-0.214] | 19 | 1.00 [0.99-1.00] | - | - | - | 0.0% |
| body_net_rotation_speed | swimming | slow | 208 | 2.19 | +0.00939 (+0.00759) | 0.199 [0.184-0.218] | 19 | 1.00 [1.00-1.00] | - | - | - | 0.0% |
| body_net_rotation_speed | swimming | still | 22 | 2.89 | -0.000687 (+0.000672) | 0.17 [0.0943-0.25] | 21 | 1.00 [0.99-1.00] | - | - | - | 0.0% |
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
| shape_elongation | exact keypoints | fast | 291 | 9.47 | -0.0652 (+0) | 1.49 [1.19-1.98] | - | 0.89 [0.86-0.94] | 1.35 | 0.99 | 5.0% | 0.0% |
| shape_elongation | exact keypoints | slow | 208 | 4.12 | -0.00598 (+0) | 0.37 [0.31-0.447] | - | 0.99 [0.99-0.99] | 0.59 | 1.00 | 0.1% | 0.0% |
| shape_elongation | exact keypoints | still | 22 | 7.21 | -0.0417 (+0) | 5.27 [0.962-8.71] | - | 0.97 [0.95-0.99] | 1.05 | 0.99 | 10.6% | 0.0% |
| shape_extent_mean | exact keypoints | fast | 291 | 85.5 | -0.0% (+0.0%) | 0.9% [0.8%-0.9%] | - | 1.00 [1.00-1.00] | 2.24 | 1.00 | 0.0% | 0.0% |
| shape_extent_mean | exact keypoints | slow | 208 | 65.7 | +0.2% (+0.0%) | 1.1% [1.0%-1.3%] | - | 1.00 [1.00-1.00] | 1.76 | 1.00 | 0.0% | 0.0% |
| shape_extent_mean | exact keypoints | still | 22 | 57.5 | +0.1% (+0.0%) | 1.2% [1.0%-1.4%] | - | 1.00 [1.00-1.00] | 1.26 | 1.00 | 0.0% | 0.0% |
| shape_extent_std | exact keypoints | fast | 291 | 1.69 | +0.666 (+0) | 1.31 [1.25-1.36] | - | 0.80 [0.75-0.84] | 0.39 | 0.98 | 0.0% | 0.0% |
| shape_extent_std | exact keypoints | slow | 208 | 1.51 | +0.49 (+0) | 1.06 [0.984-1.13] | - | 0.88 [0.85-0.90] | 0.53 | 0.97 | 0.0% | 0.0% |
| shape_extent_std | exact keypoints | still | 22 | 9.1e-14 | +1.23 (+0) | 1.57 [1.49-1.66] | - | 0.00 [-0.00-0.00] | 0.00 | 0.98 | 3.5% | 0.0% |
| shape_pc1_mean | exact keypoints | fast | 291 | 85.5 | -0.0% (+0.0%) | 0.9% [0.8%-0.9%] | - | 1.00 [1.00-1.00] | 2.23 | 1.00 | 0.0% | 0.0% |
| shape_pc1_mean | exact keypoints | slow | 208 | 65.7 | +0.2% (+0.0%) | 1.1% [1.0%-1.2%] | - | 1.00 [1.00-1.00] | 1.69 | 1.00 | 0.0% | 0.0% |
| shape_pc1_mean | exact keypoints | still | 22 | 57.4 | +0.1% (+0.0%) | 1.2% [1.0%-1.4%] | - | 1.00 [1.00-1.00] | 1.26 | 1.00 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | fast | 291 | 10 | +1.7% (+0.0%) | 9.2% [8.2%-10.5%] | - | 1.00 [1.00-1.00] | 1.52 | 0.99 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | slow | 208 | 17.3 | +0.8% (+0.0%) | 6.3% [5.2%-7.5%] | - | 1.00 [1.00-1.00] | 1.67 | 1.00 | 0.0% | 0.0% |
| shape_pc2_mean | exact keypoints | still | 22 | 7.65 | +3.0% (+0.0%) | 23.3% [15.1%-49.9%] | - | 1.00 [0.99-1.00] | 1.09 | 0.99 | 0.0% | 0.0% |
| tip_angle_std | exact angle | fast | 291 | 0.0598 | +0.0168 (-2.41e-07) | 0.0363 [0.0338-0.0394] | 5.7 | 0.98 [0.97-0.98] | 0.41 | 0.99 | 0.0% | 0.0% |
| tip_angle_std | exact angle | slow | 208 | 0.0823 | +0.0256 (+5.72e-06) | 0.115 [0.0792-0.143] | 3.9 | 0.81 [0.57-0.96] | 0.30 | 0.99 | 1.6% | 0.0% |
| tip_angle_std | exact angle | still | 22 | 2.23e-15 | +0.0889 (+4.91e-16) | 0.28 [0.149-0.324] | 1.3e-14 (error only) | - | 0.00 | 0.91 | 20.5% | 0.0% |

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
| ctx_net_displacement | swimming | fast | 291 | 23.9 | +0.189 (+0.00108) | 1.24 [1.19-1.29] | 19 | 1.00 [1.00-1.00] | 0.95 | 1.00 | 0.0% | 0.0% |
| ctx_net_displacement | swimming | slow | 208 | 7.32 | +0.0859 (+0.000549) | 1.14 [1.11-1.17] | 5.5 | 0.98 [0.98-0.98] | 0.38 | 1.00 | 0.0% | 0.0% |
| ctx_net_displacement | swimming | still | 22 | 0 | +0.902 (+0.0697) | 3.06 [1.5-4.59] | 0 (error only) | - | 0.00 | 0.99 | 2.5% | 0.0% |
| ctx_path_length | swimming | fast | 291 | 32.3 | +0.184 (-0.0878) | 4.19 [3.48-4.52] | 31 | 0.99 [0.99-0.99] | 1.40 | 1.00 | 0.0% | 0.0% |
| ctx_path_length | swimming | slow | 208 | 9.81 | +0.805 (-0.0257) | 1.61 [1.51-1.72] | 7.3 | 0.94 [0.93-0.95] | 0.37 | 1.00 | 0.0% | 0.0% |
| ctx_path_length | swimming | still | 22 | 0 | +4.5 (+0.0935) | 6.25 [5.33-7.23] | 0 (error only) | - | 0.00 | 0.97 | 27.9% | 0.0% |
| ctx_present_frac | input | fast | 291 | 0.97 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 2.00 | 1.00 | 0.0% | 0.0% |
| ctx_present_frac | input | slow | 208 | 0.97 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | 2.00 | 1.00 | 0.0% | 0.0% |
| ctx_present_frac | input | still | 22 | 0.97 | +0 (-) | 0 [0-0] | - | 1.00 [1.00-1.00] | - | - | - | 0.0% |
| ctx_radius_gyration | swimming | fast | 291 | 8.42 | +0.0565 (+0.000235) | 0.65 [0.609-0.675] | 32 | 1.00 [1.00-1.00] | 1.12 | 1.00 | 0.0% | 0.0% |
| ctx_radius_gyration | swimming | slow | 208 | 2.61 | +0.0977 (+0.000172) | 0.23 [0.217-0.245] | 11 | 0.99 [0.98-0.99] | 0.41 | 1.00 | 0.0% | 0.0% |
| ctx_radius_gyration | swimming | still | 22 | 1.83e-12 | +0.669 (+0.0261) | 1.36 [0.742-1.71] | 1.4e-11 (error only) | - | 0.00 | 1.00 | 7.1% | 0.0% |
| ctx_speed_mean | swimming | fast | 291 | 32.6 | +0.199 (-0.0844) | 4.24 [3.74-4.52] | 33 | 0.99 [0.99-0.99] | 1.44 | 1.00 | 0.0% | 0.0% |
| ctx_speed_mean | swimming | slow | 208 | 9.91 | +0.825 (-0.024) | 1.63 [1.54-1.73] | 7.3 | 0.94 [0.93-0.95] | 0.37 | 1.00 | 0.0% | 0.0% |
| ctx_speed_mean | swimming | still | 22 | 0 | +4.55 (+0.0945) | 6.31 [5.37-7.44] | 0 (error only) | - | 0.00 | 0.98 | 11.1% | 0.0% |
| ctx_speed_median | swimming | fast | 291 | 32.4 | +0.298 (-0.0732) | 4.03 [3.64-4.32] | 13 | 0.99 [0.99-0.99] | 1.21 | 0.99 | 0.0% | 0.0% |
| ctx_speed_median | swimming | slow | 208 | 9.91 | +0.827 (-0.0256) | 1.9 [1.81-2.06] | 5 | 0.93 [0.92-0.94] | 0.34 | 1.00 | 0.0% | 0.0% |
| ctx_speed_median | swimming | still | 22 | 0 | +4.27 (+0.0925) | 5.87 [5.24-7.2] | 0 (error only) | - | 0.00 | 0.97 | 21.5% | 0.0% |
| ctx_speed_p90 | swimming | fast | 291 | 40.5 | +1.36 (-0.335) | 7.47 [6.86-7.91] | 8.3 | 0.98 [0.98-0.98] | 0.93 | 0.99 | 0.0% | 0.0% |
| ctx_speed_p90 | swimming | slow | 208 | 11.9 | +3.29 (-0.116) | 5.02 [4.83-5.23] | 3.1 | 0.70 [0.66-0.73] | 0.22 | 0.99 | 0.0% | 0.0% |
| ctx_speed_p90 | swimming | still | 22 | 0 | +7.87 (+0.136) | 10.7 [9.32-11.8] | 0 (error only) | - | 0.00 | 0.99 | 0.8% | 0.0% |
| ctx_straightness | swimming | fast | 291 | 0.826 | -0.00102 (+0.00324) | 0.0367 [0.0348-0.0388] | 11 | 0.99 [0.99-0.99] | 0.51 | 1.00 | 0.0% | 0.5% |
| ctx_straightness | swimming | slow | 208 | 0.821 | -0.0248 (+0.00381) | 0.084 [0.0746-0.089] | 3.2 | 0.97 [0.95-0.98] | 0.82 | 0.97 | 0.0% | 90.2% |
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
| below 3 | 619 | 25% | 47% | 8% | 4% |
| 3 to 5 | 482 | 62% | 68% | 34% | 33% |
| 5 to 10 | 761 | 91% | 76% | 26% | 26% |
| 10 to 30 | 2306 | 100% | 89% | 21% | 15% |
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
* iid: 195 cells, iid noise, 100 fps, 0.325 um/px
* fps50: 87 cells, real noise, 50 fps, 0.325 um/px
* fps200: 100 cells, real noise, 200 fps, 0.325 um/px
* px065: 96 cells, real noise, 100 fps, 0.65 um/px
* fast: 96 cells, real noise, 100 fps, 0.325 um/px, tip-to-base beats of 24 to 40 Hz only
* turn: 96 cells, real noise, 100 fps, 0.325 um/px, tip-to-base cells turning up to 8 rad/s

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
| aspect_std | fast | 1% | 0% | 1% | 0% | 0% | 1% | 3% |
| aspect_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| aspect_std | still | 5% | 2% | 4% | 2% | 2% | - | 2% |
| body_displacement_per_len | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_displacement_per_len | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_displacement_per_len | still | 9% | 10% | 5% | 0% | 29% | - | 2% |
| body_len_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_len_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_len_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_rotation_speed | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| body_rotation_speed | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| body_rotation_speed | still | 0% | 0% | 0% | 0% | 7% | - | 0% |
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
| ctx_aspect_std | fast | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_aspect_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_aspect_std | still | 4% | 0% | 2% | 0% | 0% | - | 0% |
| ctx_conf_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_conf_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_conf_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_conf_std | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_conf_std | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_net_displacement | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_net_displacement | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_net_displacement | still | 3% | 9% | 0% | 0% | 0% | - | 0% |
| ctx_path_length | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_path_length | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_path_length | still | 28% | 12% | 31% | 15% | 100% | - | 20% |
| ctx_present_frac | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_present_frac | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_radius_gyration | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_radius_gyration | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_radius_gyration | still | 7% | 8% | 0% | 0% | 6% | - | 0% |
| ctx_speed_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_speed_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_speed_mean | still | 11% | 7% | 1% | 0% | 100% | - | 0% |
| ctx_speed_median | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_speed_median | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_speed_median | still | 22% | 12% | 21% | 2% | 100% | - | 18% |
| ctx_speed_p90 | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_speed_p90 | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| ctx_speed_p90 | still | 1% | 0% | 0% | 0% | 74% | - | 0% |
| ctx_straightness | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| ctx_straightness | slow | 0% | 0% | 0% | 0% | - | - | 0% |
| flagellum_complete_frac | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| flagellum_complete_frac | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| flagellum_len_mean | fast | 3% | 6% | 5% | 6% | 4% | 6% | 5% |
| flagellum_len_mean | slow | 8% | 9% | 10% | 9% | 8% | - | 10% |
| flagellum_len_mean | still | 0% | 0% | 0% | 0% | 1% | - | 0% |
| inst_amp_asym | fast | 10% | 7% | 14% | 8% | 13% | 10% | 8% |
| inst_amp_asym | fast, resolvable | 3% | 3% | 13% | 6% | 10% | 2% | 6% |
| inst_amp_asym | slow | 16% | 16% | 19% | 18% | 22% | - | 19% |
| inst_amp_asym | slow, resolvable | 5% | 4% | 6% | 2% | 4% | - | 4% |
| inst_amp_asym | still | 37% | 0% | 43% | 44% | 75% | - | 60% |
| inst_amp_mean | fast | 10% | 12% | 46% | 11% | 18% | 16% | 12% |
| inst_amp_mean | fast, resolvable | 0% | 1% | 35% | 0% | 6% | 5% | 1% |
| inst_amp_mean | slow | 25% | 24% | 28% | 27% | 31% | - | 27% |
| inst_amp_mean | slow, resolvable | 5% | 4% | 5% | 2% | 7% | - | 3% |
| inst_amp_mean | still | 53% | 54% | 71% | 73% | 100% | - | 79% |
| inst_amp_para | fast | 28% | 31% | 54% | 29% | 40% | 31% | 30% |
| inst_amp_para | fast, resolvable | 16% | 18% | 44% | 16% | 28% | 17% | 16% |
| inst_amp_para | slow | 19% | 21% | 20% | 19% | 29% | - | 22% |
| inst_amp_para | slow, resolvable | 9% | 10% | 5% | 7% | 16% | - | 7% |
| inst_amp_para | still | 13% | 0% | 10% | 10% | 34% | - | 12% |
| inst_angle_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| inst_angle_mean | fast, resolvable | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| inst_angle_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| inst_angle_mean | slow, resolvable | 0% | 0% | 0% | 0% | 0% | - | 0% |
| inst_angle_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| inst_angle_sd | fast | 0% | 0% | 0% | 0% | 5% | 1% | 0% |
| inst_angle_sd | fast, resolvable | 0% | 0% | 0% | 0% | 6% | 1% | 0% |
| inst_angle_sd | slow | 1% | 0% | 0% | 0% | 7% | - | 0% |
| inst_angle_sd | slow, resolvable | 0% | 0% | 0% | 0% | 6% | - | 0% |
| inst_angle_sd | still | 33% | 6% | 52% | 50% | 75% | - | 50% |
| inst_curvature_mean | fast | 28% | 41% | 39% | 38% | 49% | 36% | 37% |
| inst_curvature_mean | fast, resolvable | 18% | 32% | 29% | 28% | 40% | 25% | 27% |
| inst_curvature_mean | slow | 35% | 36% | 35% | 34% | 36% | - | 34% |
| inst_curvature_mean | slow, resolvable | 10% | 12% | 8% | 8% | 12% | - | 9% |
| inst_curvature_mean | still | 15% | 25% | 27% | 28% | 48% | - | 30% |
| inst_freq_hz | fast | 1% | 0% | 2% | 2% | 2% | 2% | 1% |
| inst_freq_hz | fast, resolvable | 2% | 0% | 2% | 2% | 2% | 2% | 2% |
| inst_freq_hz | slow | 10% | 14% | 5% | 6% | 15% | - | 8% |
| inst_freq_hz | slow, resolvable | 6% | 11% | 4% | 0% | 6% | - | 1% |
| inst_freq_sd_hz | fast | 0% | 1% | 3% | 0% | 0% | 0% | 0% |
| inst_freq_sd_hz | fast, resolvable | 0% | 1% | 2% | 0% | 0% | 0% | 0% |
| inst_freq_sd_hz | slow | 12% | 15% | 6% | 10% | 17% | - | 7% |
| inst_freq_sd_hz | slow, resolvable | 8% | 10% | 0% | 0% | 7% | - | 0% |
| inst_phase_asym | fast | 11% | 11% | 31% | 10% | 11% | 14% | 11% |
| inst_phase_asym | fast, resolvable | 1% | 1% | 20% | 1% | 2% | 1% | 2% |
| inst_phase_asym | slow | 40% | 35% | 38% | 36% | 41% | - | 35% |
| inst_phase_asym | slow, resolvable | 14% | 10% | 5% | 10% | 12% | - | 6% |
| inst_phase_slope | fast | 12% | 12% | 29% | 11% | 12% | 14% | 11% |
| inst_phase_slope | fast, resolvable | 2% | 2% | 18% | 3% | 4% | 2% | 3% |
| inst_phase_slope | slow | 35% | 31% | 31% | 31% | 36% | - | 28% |
| inst_phase_slope | slow, resolvable | 13% | 11% | 6% | 10% | 13% | - | 7% |
| inst_wavelength_px | fast | 2% | 3% | 4% | 1% | 2% | 2% | 1% |
| inst_wavelength_px | fast, resolvable | 1% | 3% | 3% | 1% | 2% | 1% | 1% |
| inst_wavelength_px | slow | 11% | 6% | 7% | 9% | 11% | - | 8% |
| inst_wavelength_px | slow, resolvable | 3% | 1% | 1% | 3% | 3% | - | 4% |
| kpt_conf_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| kpt_conf_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| kpt_conf_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| net_displacement | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| net_displacement | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| net_displacement | still | 4% | 6% | 0% | 0% | 4% | - | 0% |
| path_length | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| path_length | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| path_length | still | 14% | 6% | 1% | 5% | 89% | - | 6% |
| present_frac | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| present_frac | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| radius_gyration | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| radius_gyration | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| radius_gyration | still | 15% | 8% | 2% | 6% | 100% | - | 3% |
| shape_elongation | fast | 5% | 3% | 5% | 4% | 8% | 4% | 4% |
| shape_elongation | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_elongation | still | 11% | 12% | 4% | 8% | 25% | - | 13% |
| shape_extent_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_extent_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_extent_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_extent_std | fast | 0% | 0% | 0% | 0% | 1% | 0% | 0% |
| shape_extent_std | slow | 0% | 0% | 0% | 0% | 7% | - | 0% |
| shape_extent_std | still | 4% | 4% | 8% | 2% | 97% | - | 0% |
| shape_pc1_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_pc1_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_pc1_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_pc2_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shape_pc2_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| shape_pc2_mean | still | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_mean | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| speed_mean | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_mean | still | 4% | 4% | 0% | 0% | 77% | - | 0% |
| speed_median | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| speed_median | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_median | still | 13% | 6% | 6% | 3% | 88% | - | 6% |
| speed_p90 | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| speed_p90 | slow | 0% | 0% | 0% | 0% | 0% | - | 0% |
| speed_p90 | still | 0% | 0% | 0% | 0% | 32% | - | 0% |
| straightness | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| straightness | slow | 0% | 0% | 1% | 0% | - | - | 1% |
| tip_angle_std | fast | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| tip_angle_std | slow | 2% | 0% | 0% | 1% | 5% | - | 1% |
| tip_angle_std | still | 21% | 0% | 49% | 50% | 50% | - | 50% |
| wave_amp_asym | fast | 14% | 10% | 18% | 10% | 18% | 15% | 14% |
| wave_amp_asym | fast, resolvable | 8% | 6% | 16% | 9% | 15% | 7% | 11% |
| wave_amp_asym | slow | 14% | 15% | 17% | 21% | 23% | - | 15% |
| wave_amp_asym | slow, resolvable | 5% | 4% | 5% | 6% | 17% | - | 6% |
| wave_amp_asym | still | 37% | 2% | 51% | 32% | 68% | - | 47% |
| wave_amp_integral | fast | 23% | 24% | 50% | 20% | 33% | 35% | 28% |
| wave_amp_integral | fast, resolvable | 12% | 12% | 41% | 7% | 22% | 23% | 17% |
| wave_amp_integral | slow | 25% | 27% | 29% | 31% | 26% | - | 24% |
| wave_amp_integral | slow, resolvable | 4% | 8% | 8% | 10% | 12% | - | 6% |
| wave_amp_integral | still | 14% | 0% | 20% | 11% | 94% | - | 23% |
| wave_amp_mean | fast | 17% | 17% | 49% | 14% | 28% | 27% | 21% |
| wave_amp_mean | fast, resolvable | 6% | 6% | 42% | 3% | 16% | 15% | 9% |
| wave_amp_mean | slow | 24% | 24% | 26% | 34% | 21% | - | 18% |
| wave_amp_mean | slow, resolvable | 5% | 4% | 4% | 3% | 11% | - | 3% |
| wave_amp_mean | still | 58% | 31% | 69% | 72% | 100% | - | 87% |
| wave_angular_amp | fast | 21% | 33% | 28% | 14% | 41% | 24% | 17% |
| wave_angular_amp | fast, resolvable | 13% | 27% | 23% | 7% | 39% | 17% | 11% |
| wave_angular_amp | slow | 29% | 36% | 33% | 21% | 31% | - | 28% |
| wave_angular_amp | slow, resolvable | 23% | 33% | 26% | 14% | 29% | - | 20% |
| wave_angular_amp | still | 75% | 88% | 93% | 95% | 100% | - | 95% |
| wave_disp_amp_max | fast | 0% | 0% | 0% | 0% | 19% | 0% | 0% |
| wave_disp_amp_max | fast, resolvable | 0% | 0% | 0% | 0% | 17% | 0% | 0% |
| wave_disp_amp_max | slow | 1% | 0% | 1% | 0% | 12% | - | 1% |
| wave_disp_amp_max | slow, resolvable | 0% | 0% | 0% | 0% | 11% | - | 1% |
| wave_disp_amp_max | still | 1% | 0% | 4% | 0% | 25% | - | 0% |
| wave_disp_amp_mean | fast | 0% | 0% | 0% | 0% | 24% | 0% | 1% |
| wave_disp_amp_mean | fast, resolvable | 0% | 0% | 0% | 0% | 25% | 0% | 1% |
| wave_disp_amp_mean | slow | 1% | 0% | 1% | 0% | 14% | - | 1% |
| wave_disp_amp_mean | slow, resolvable | 0% | 0% | 1% | 0% | 14% | - | 2% |
| wave_disp_amp_mean | still | 0% | 0% | 5% | 0% | 40% | - | 0% |
| wave_disp_amp_tip | fast | 1% | 0% | 0% | 0% | 29% | 1% | 1% |
| wave_disp_amp_tip | fast, resolvable | 1% | 0% | 0% | 0% | 28% | 1% | 1% |
| wave_disp_amp_tip | slow | 1% | 0% | 1% | 0% | 10% | - | 0% |
| wave_disp_amp_tip | slow, resolvable | 0% | 0% | 0% | 0% | 8% | - | 0% |
| wave_disp_amp_tip | still | 1% | 0% | 4% | 0% | 17% | - | 0% |
| wave_fit_error | fast | 13% | 18% | 40% | 15% | 32% | 20% | 15% |
| wave_fit_error | fast, resolvable | 13% | 17% | 35% | 11% | 29% | 19% | 9% |
| wave_fit_error | slow | 8% | 11% | 14% | 11% | 13% | - | 9% |
| wave_fit_error | slow, resolvable | 8% | 11% | 11% | 3% | 9% | - | 6% |
| wave_fit_error | still | 38% | 38% | 25% | 25% | 30% | - | 29% |
| wave_flow | fast | 5% | 21% | 30% | 20% | 26% | 11% | 6% |
| wave_flow | fast, resolvable | 6% | 24% | 25% | 23% | 30% | 11% | 7% |
| wave_flow | slow | 73% | 78% | 50% | 87% | 91% | - | 68% |
| wave_flow | slow, resolvable | 69% | 79% | 45% | 87% | 97% | - | 63% |
| wave_flow_coherence | fast | 6% | 20% | 31% | 18% | 23% | 10% | 5% |
| wave_flow_coherence | fast, resolvable | 7% | 23% | 25% | 21% | 27% | 10% | 6% |
| wave_flow_coherence | slow | 76% | 79% | 50% | 85% | 86% | - | 71% |
| wave_flow_coherence | slow, resolvable | 75% | 85% | 49% | 92% | 99% | - | 73% |
| wave_freq_central_hz | fast | 2% | 0% | 6% | 1% | 6% | 8% | 2% |
| wave_freq_central_hz | fast, resolvable | 2% | 0% | 6% | 2% | 7% | 8% | 3% |
| wave_freq_central_hz | slow | 11% | 9% | 10% | 30% | 20% | - | 10% |
| wave_freq_central_hz | slow, resolvable | 8% | 6% | 6% | 15% | 13% | - | 4% |
| wave_freq_distal_hz | fast | 5% | 1% | 11% | 5% | 16% | 19% | 5% |
| wave_freq_distal_hz | fast, resolvable | 5% | 0% | 11% | 6% | 15% | 20% | 6% |
| wave_freq_distal_hz | slow | 14% | 13% | 6% | 31% | 24% | - | 10% |
| wave_freq_distal_hz | slow, resolvable | 9% | 9% | 1% | 16% | 17% | - | 4% |
| wave_freq_drift_hz | fast | 14% | 12% | 29% | 7% | 33% | 23% | 14% |
| wave_freq_drift_hz | fast, resolvable | 15% | 13% | 29% | 8% | 35% | 23% | 17% |
| wave_freq_drift_hz | slow | 3% | 8% | 10% | 7% | 0% | - | 0% |
| wave_freq_drift_hz | slow, resolvable | 0% | 1% | 0% | 0% | 0% | - | 0% |
| wave_freq_hz | fast | 3% | 1% | 10% | 5% | 9% | 13% | 5% |
| wave_freq_hz | fast, resolvable | 4% | 1% | 11% | 6% | 10% | 14% | 5% |
| wave_freq_hz | slow | 10% | 8% | 7% | 27% | 17% | - | 10% |
| wave_freq_hz | slow, resolvable | 6% | 4% | 2% | 13% | 9% | - | 4% |
| wave_freq_proximal_hz | fast | 8% | 1% | 20% | 7% | 18% | 24% | 8% |
| wave_freq_proximal_hz | fast, resolvable | 9% | 2% | 24% | 8% | 21% | 28% | 10% |
| wave_freq_proximal_hz | slow | 14% | 15% | 14% | 33% | 25% | - | 14% |
| wave_freq_proximal_hz | slow, resolvable | 11% | 13% | 12% | 19% | 19% | - | 11% |
| wave_freq_track_sd_hz | fast | 3% | 3% | 5% | 1% | 8% | 7% | 5% |
| wave_freq_track_sd_hz | fast, resolvable | 3% | 4% | 5% | 1% | 10% | 7% | 6% |
| wave_freq_track_sd_hz | slow | 5% | 10% | 0% | 10% | 3% | - | 4% |
| wave_freq_track_sd_hz | slow, resolvable | 3% | 4% | 0% | 4% | 4% | - | 1% |
| wave_interp_frac | fast | 31% | 17% | 42% | 33% | 80% | 34% | 41% |
| wave_interp_frac | fast, resolvable | 31% | 15% | 39% | 26% | 77% | 33% | 37% |
| wave_interp_frac | slow | 66% | 32% | 74% | 50% | 86% | - | 71% |
| wave_interp_frac | slow, resolvable | 66% | 33% | 72% | 41% | 85% | - | 69% |
| wave_interp_frac | still | 77% | 41% | 96% | 90% | 93% | - | 97% |
| wave_length_px | fast | 1% | 1% | 0% | 0% | 0% | 0% | 0% |
| wave_length_px | fast, resolvable | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| wave_length_px | slow | 5% | 8% | 9% | 6% | 30% | - | 6% |
| wave_length_px | slow, resolvable | 0% | 0% | 0% | 1% | 29% | - | 0% |
| wave_length_px | still | 0% | 0% | 0% | 2% | 41% | - | 0% |
| wave_phase_asym | fast | 12% | 12% | 31% | 11% | 17% | 16% | 11% |
| wave_phase_asym | fast, resolvable | 2% | 2% | 20% | 3% | 8% | 5% | 3% |
| wave_phase_asym | slow | 43% | 35% | 40% | 48% | 56% | - | 36% |
| wave_phase_asym | slow, resolvable | 19% | 12% | 13% | 19% | 33% | - | 11% |
| wave_phase_cycles | fast | 11% | 12% | 9% | 10% | 13% | 14% | 9% |
| wave_phase_cycles | fast, resolvable | 3% | 3% | 2% | 3% | 5% | 3% | 3% |
| wave_phase_cycles | slow | 40% | 35% | 36% | 44% | 51% | - | 35% |
| wave_phase_cycles | slow, resolvable | 14% | 12% | 10% | 12% | 24% | - | 8% |
| wave_phase_rsq | fast | 15% | 21% | 29% | 19% | 30% | 23% | 18% |
| wave_phase_rsq | fast, resolvable | 15% | 23% | 33% | 23% | 33% | 25% | 20% |
| wave_phase_rsq | slow | 36% | 29% | 33% | 41% | 46% | - | 35% |
| wave_phase_rsq | slow, resolvable | 25% | 17% | 16% | 20% | 28% | - | 21% |
| wave_phase_slope | fast | 13% | 13% | 34% | 12% | 20% | 17% | 13% |
| wave_phase_slope | fast, resolvable | 4% | 3% | 23% | 4% | 11% | 6% | 5% |
| wave_phase_slope | slow | 41% | 31% | 34% | 45% | 53% | - | 34% |
| wave_phase_slope | slow, resolvable | 20% | 11% | 13% | 19% | 27% | - | 12% |
| wave_resolvable_hz | fast | 9% | 1% | 4% | 28% | 35% | 10% | 14% |
| wave_resolvable_hz | fast, resolvable | 10% | 2% | 1% | 30% | 39% | 12% | 16% |
| wave_resolvable_hz | slow | 43% | 3% | 10% | 64% | 76% | - | 38% |
| wave_resolvable_hz | slow, resolvable | 45% | 2% | 14% | 56% | 68% | - | 40% |
| wave_resolvable_hz | still | 54% | 1% | 44% | 100% | 96% | - | 70% |
| wave_speed_px_s | fast | 21% | 24% | 49% | 23% | 34% | 35% | 24% |
| wave_speed_px_s | fast, resolvable | 12% | 16% | 43% | 17% | 29% | 28% | 18% |
| wave_speed_px_s | slow | 28% | 19% | 18% | 37% | 40% | - | 23% |
| wave_speed_px_s | slow, resolvable | 15% | 6% | 6% | 15% | 24% | - | 10% |
| wave_static_asym | fast | 1% | 2% | 2% | 1% | 4% | 3% | 1% |
| wave_static_asym | fast, resolvable | 1% | 2% | 2% | 2% | 4% | 3% | 1% |
| wave_static_asym | slow | 10% | 3% | 5% | 16% | 21% | - | 10% |
| wave_static_asym | slow, resolvable | 12% | 1% | 4% | 16% | 20% | - | 8% |
| wave_static_asym | still | 23% | 0% | 24% | 30% | 38% | - | 13% |
| wave_static_mean | fast | 0% | 0% | 0% | 0% | 2% | 0% | 0% |
| wave_static_mean | fast, resolvable | 0% | 0% | 0% | 0% | 2% | 0% | 0% |
| wave_static_mean | slow | 2% | 0% | 0% | 1% | 3% | - | 1% |
| wave_static_mean | slow, resolvable | 1% | 0% | 0% | 0% | 2% | - | 0% |
| wave_static_mean | still | 7% | 0% | 24% | 22% | 40% | - | 6% |
| wave_static_para | fast | 2% | 2% | 1% | 3% | 11% | 4% | 1% |
| wave_static_para | fast, resolvable | 2% | 2% | 1% | 3% | 12% | 4% | 2% |
| wave_static_para | slow | 13% | 4% | 5% | 18% | 22% | - | 10% |
| wave_static_para | slow, resolvable | 12% | 1% | 3% | 15% | 19% | - | 9% |
| wave_static_para | still | 18% | 0% | 18% | 49% | 60% | - | 39% |
| wave_wavelength_px | fast | 3% | 3% | 7% | 2% | 4% | 5% | 3% |
| wave_wavelength_px | fast, resolvable | 2% | 4% | 7% | 3% | 4% | 5% | 4% |
| wave_wavelength_px | slow | 18% | 8% | 13% | 18% | 21% | - | 12% |
| wave_wavelength_px | slow, resolvable | 8% | 1% | 7% | 6% | 11% | - | 3% |
| wave_wavelength_ratio | fast | 4% | 4% | 8% | 4% | 7% | 11% | 6% |
| wave_wavelength_ratio | fast, resolvable | 5% | 5% | 10% | 5% | 9% | 11% | 7% |
| wave_wavelength_ratio | slow | 17% | 7% | 16% | 19% | 16% | - | 11% |
| wave_wavelength_ratio | slow, resolvable | 12% | 4% | 14% | 9% | 10% | - | 7% |
| wave_window_frames | fast | 18% | 3% | 29% | 4% | 56% | 20% | 23% |
| wave_window_frames | fast, resolvable | 21% | 4% | 27% | 5% | 57% | 23% | 27% |
| wave_window_frames | slow | 70% | 16% | 63% | 48% | 95% | - | 69% |
| wave_window_frames | slow, resolvable | 69% | 11% | 66% | 39% | 90% | - | 64% |
| wave_window_frames | still | 65% | 17% | 83% | 23% | 100% | - | 92% |
| wave_xy_fit_error | fast | 9% | 14% | 25% | 6% | 36% | 11% | 8% |
| wave_xy_fit_error | fast, resolvable | 10% | 16% | 26% | 5% | 38% | 11% | 7% |
| wave_xy_fit_error | slow | 11% | 6% | 7% | 4% | 14% | - | 7% |
| wave_xy_fit_error | slow, resolvable | 10% | 7% | 8% | 1% | 14% | - | 8% |
| wave_xy_fit_error | still | 31% | 46% | 31% | 44% | 67% | - | 49% |
