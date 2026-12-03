# Measurements

What the suggestion model sees for each clip, how each value is defined, and how well it
matches ground truth. Lengths are in px, times in s, angles in rad.

## Beat waveform (`wave_*`)

The beat is measured as `processFile.m` of the flagella-analysis-pipeline (Fochler et al. 2025)
measures it, except for the smoothing. Each sliding window (`spectral.window` frames, 0.75 s by
default, one every 5 frames) is one pipeline run. A clip takes the median of the windows centred
inside it, or the nearest window if none is.

Per frame, the flagellum is a cubic spline through Base, Flag1..Flag5, Tip, smoothed with the
fixed cutoff of the per-frame beat (below), then moved so its base is the origin and the axis from
the Head-Base midpoint to the Base keypoint is +x. The pipeline smooths with `spaps` instead
(tolerance 0.2 L px^2), which straightens weak beats and flattens the phase along the flagellum
(see Limits); `wavespectra.spectral_series(..., matlab=True)` keeps that smoothing for the
comparison against MATLAB. Per window, L is the largest moving mean of the per-frame
length; frames shorter than 0.9 L are bad, gaps of up to two bad frames are bridged and the
longest run of good frames is kept. The flagellum is resampled to 200 points over 0.9 L, its
tangent angle psi(s, t) smoothed along s and Fourier transformed in time with no window
function.

| column | pipeline output | definition |
|---|---|---|
| `wave_freq_hz` | `domFreq` | the bin above 1 Hz whose amplitude, summed over +-1 Hz and along s, is largest |
| `wave_freq_proximal_hz`, `_central_hz`, `_distal_hz` | `domFreqProximal`, ... | the same over each third of 0.9 L |
| `wave_amp_mean`, `_asym`, `_para` | `legendreCoeffsDomFreqAmp` | Legendre coefficients 0 to 2 of that summed amplitude along s, at `wave_freq_hz` |
| `wave_amp_integral` | `domFreqAmpSummed` | the same amplitude integrated along s (rad px) |
| `wave_phase_asym`, `_para` | `legendreCoeffsDomFreqPhase` | Legendre coefficients 1 and 2 of the phase along s, unwrapped |
| `wave_phase_rsq` | `phaseLinearityRsq` | R^2 of a line through the phase |
| `wave_phase_cycles` | `numPhaseCycles` | range of the phase / 2 pi |
| `wave_static_mean` | `averageFlagAngleFromBase` | integral of the absolute time-mean angle, over L |
| `wave_freq_dominance` | `domFreqDominance` | the summed amplitude at `wave_freq_hz` over the whole spectrum less its static part |
| `wave_fit_error` | `qualityOfFitAngle` | relative RMS error of psi rebuilt from the bins within 1 Hz of 0 and of `wave_freq_hz` |
| `wave_xy_fit_error` | `qualityOfFitXYOptimal` | the same for the shape, each frame rotated to fit best |
| `wave_disp_amp_max` | `amplitudeSpatialAllData` | half the largest distance between two positions of a point, largest along s (px) |
| `wave_angular_amp` | `amplitudeAngularAllData` | half the range of psi over time, largest along s |
| `wave_length_px` | `flagLength` | L |
| `wave_bad_window` | `badFileFlag` | fewer than 30 good frames, or more than 20% bridged |

Read off the same analysis:

| column | definition |
|---|---|
| `wave_phase_slope` | slope of the line through the phase (rad/px) |
| `wave_wavelength_px`, `_ratio` | 2 pi / abs(slope), and that over L |
| `wave_direction` | -sign(slope): +1 base to tip, -1 tip to base |
| `wave_speed_px_s` | direction x wavelength x frequency |
| `wave_static_asym`, `_para` | Legendre coefficients 1 and 2 of the time-mean psi |
| `wave_disp_amp_mean`, `_tip` | the spatial amplitude averaged along s, and at the tip |
| `wave_excess` | the peak summed amplitude over the median one |
| `wave_censored`, `wave_resolvable_hz` | the peak is below the floor of 2.5 cycles per window (3.3 Hz at 0.75 s); the floor |
| `wave_interp_frac`, `wave_window_frames` | share of frames bridged; frames analysed |
| `wave_flow`, `_coherence`, `_direction` | direction from the correlation -<dpsi/dt dpsi/ds> of the keypoint chords, no spectrum |
| `wave_freq_drift_hz`, `wave_freq_track_sd_hz` | spread of the frequency nearby and over the whole track |

Details that matter for correctness:

* The pipeline also rejects a frame whose whole trace, body included, is under 0.9 of its
  typical length. Here that trace is Head-Base plus the flagellum. A centerline project
  (`centerline.enabled`) has no traced body and drops that test, judging frames on the
  flagellum alone, as the centerline pipeline's `processFileCenterline.m` does.
* With `matlab=True` the smoothing is `spaps`' problem solved exactly: the cubic smoothing
  spline with trapezoid weights, its smoothing parameter set by the residual budget. MATLAB's
  `spaps` stops once the residual is within 1% of the budget, which leaves differences below 1%
  on identical input.
* At the default 0.75 s window the +-1 Hz band is the peak bin alone, so a beat between two bins
  reads up to 36% low in `wave_amp_*`.
* A still flagellum has no peak. trackanno reads the first bin (1.3 Hz at 0.75 s); MATLAB reads
  whichever bin its rounding favours.
* The pipeline takes the body centre from the body's skeleton; trackanno has Head and Base, so
  the centre is their midpoint. For a bent body the two axes differ by a constant angle, which
  shifts `wave_static_mean` and nothing else (0.07 rad median on the simulator's cells).
* The fixed cutoff acts alike on x and y, so the measured shape does not depend on the cell's
  orientation in the image. The pipeline's `spaps` works on x and y separately (see Limits).

## Beat per frame (`inst_*`)

The beat read in every frame, so a switch of beat type shows within a few frames instead of
across a 0.75 s window. Each frame's flagellum is the spline through the keypoints, smoothed with
a fixed cutoff: a bend one keypoint segment long keeps half its amplitude. On a centerline
(`centerline.enabled`) the cutoff is 2 um instead, the same for every cell and magnification,
which needs the pixel size (`tiff.pixel_size_um` for TIFF; an ND2 records it, and
`nd2.pixel_size_um` overrides it). The `wave_*` columns use the same smoothing. It acts alike on
x and y, so unlike the pipeline's `spaps` it does not depend on the cell's orientation, does not
straighten a weak beat, and does not depend on magnification. Its tangent angle is taken at 100
points along 0.9 of that frame's length. A 1 Hz high-pass removes the static shape, then each
point's angle goes through a Morlet wavelet transform (omega0 = 6) on 48 log-spaced frequencies
from 1.5 Hz to 0.35 times the frame rate. The ridge is the frequency path through the power summed
along s that pays a penalty for each octave it moves (a Viterbi path). At the ridge every frame has
an amplitude and a phase per point along s, read as the pipeline reads its spectrum at the peak.

| column | definition |
|---|---|
| `inst_freq_hz` | phase advance per frame at the ridge, weighted by power along s |
| `inst_excess` | ridge power over the median power across frequencies: the confidence of the frame |
| `inst_amp_mean`, `_asym`, `_para` | Legendre coefficients 0 to 2 of the amplitude along s |
| `inst_phase_asym`, `_para` | Legendre coefficients 1 and 2 of the phase along s, unwrapped |
| `inst_phase_slope`, `inst_wavelength_px`, `inst_direction` | slope of a line through the phase (rad/px), 2 pi / abs(slope), and -sign(slope) |
| `inst_angle_mean` | mean tangent angle along 0.9 L, its sign chosen per track so the median is positive |
| `inst_curvature_mean` | mean absolute change of the angle along s (rad/px) |

The `beat` feature group summarises a clip: the median of each column over its frames inside the
wavelet's cone of influence (all frames for the angle, curvature and excess), with
`inst_freq_sd_hz`, `inst_angle_sd` and `inst_confident_frac`, the share of those frames with
`inst_excess` >= 30. The cut only counts frames, since slow beats read a lower excess (see Limits).
A clip with no frame inside the cone, near the end of a track or a gap, is summarised over all its
frames, which is a weaker reading. `inst_uncertain` is 1 when the clip's `inst_excess` is below 5:
the frequency and direction of such a clip are often wrong (see Validation). Its values are kept,
so filter on the flag where it matters.

* The wavelet's time window shrinks with frequency: its width is 6 / (2 pi f), 0.16 s at 6 Hz and
  0.05 s at 20 Hz.
* `inst_amp_*` is the cosine amplitude, within 2% wherever the beat falls between the 48
  frequencies. Below 3 Hz the 1 Hz high-pass lowers it: 4% at 2.5 Hz, 10% at 1.8 Hz.
* Up to 5 missing frames are bridged in time (their values are NaN); a longer gap splits the track.

## Trajectory, body and shape

Read over the clip (`clips.frames`, 50 frames by default). Keypoint jitter at 100 fps is as large as
a cell's motion from one frame to the next, so every rate is a change over 0.1 s: the difference of
two consecutive 0.1 s means, divided by the time between them. The rates (speed, turning, rotation)
are computed per frame over the whole track and then summarised over the clip's frames. The rate on
a frame compares the 0.1 s before it with the 0.1 s from it on (turning: the heading 0.05 s before
and after, each over 0.2 s), so it is centred on that frame and reads 0.1 s (0.15 s) past either
end of the clip. The first and last 0.1 s of a track (0.15 s for turning) have no rate. Path,
displacement and spread are measured over the clip's frames alone.

Rotation is the slope of a cubic fitted to the Head-Base angle over the 21 frames centred on each
frame (at 100 fps). It keeps 99% of a turn at 2.5 Hz and 84% at 5 Hz, and drops what is faster:
on powa7 the angle jitters 2.4° per frame, and a cell beating at 20 to 30 Hz rocks about ±1° with
each beat (coherent with its flagellum). Unfiltered, these read as about 4 and 2 rad/s. The floor
on still cells is about 0.5 rad/s. A wobble at a slow beat (2 to 6 Hz) cannot be told from turning
and stays in the rate.

| columns | definition |
|---|---|
| `speed_*`, `immotile_frac` | box centre speed; immotile below 10 px/s (in px, so it depends on magnification) |
| `path_length`, `net_displacement`, `straightness`, `radius_gyration` | the box centre's path; straightness needs a mean move above 3x the 0.5 px jitter per 0.1 s |
| `turn_*` | change of the box centre's heading over 0.1 s, per second |
| `body_speed_*`, `body_immotile_frac`, `body_path_length`, `body_net_displacement`, `body_straightness`, `body_radius_gyration`, `body_turn_*` | the same for the Head-Base midpoint, which does not sway with the beat |
| `body_rotation_speed` | rotation of the Head-Base axis per second: the slope of a cubic fitted over 0.1 s either side of each frame |
| `body_len_*` | Head to Base distance |
| `flagellum_len_*`, `_cv` | sum of circular arcs through Base, Flag1..Flag5, Tip; on a centerline, through points 2 um apart along the smoothed curve, since chords between jittered pixels add up too long |
| `tip_angle_std` | spread of the Base-to-Tip direction against the body axis |
| `shape_*`, `area_*`, `aspect_*` | keypoint cloud extent and principal axes; box area and aspect |

The box contains the flagellum, so it sways with the beat: prefer the `body_*` columns where there
are keypoints. The box columns are what a project without keypoints has.

## Validation

### Against the MATLAB pipeline

`validation/matlab/` runs the pipeline itself on simulated cells and compares every output it
writes with trackanno's, smoothed as the pipeline smooths (`matlab=True`):

    uv run python validation/matlab/cells.py --simulator PATH/synthetic_leishmania.py --out OUT
    uv run python validation/matlab/run_matlab.py --cells OUT --pipeline PATH/flagella-analysis-pipeline
    uv run python validation/matlab/compare.py --cells OUT

60 simulated cells, two 0.75 s snippets each (100 fps, 0.325 um/px), 90 of them with a
resolvable beat:

* **Same input**: MATLAB reads the keypoints trackanno reads, written as a trace. This tests the
  analysis itself.
* **Dense skeleton**: MATLAB reads the simulator's whole skeleton at 1 px (clean) or on integer
  pixels (realistic); trackanno reads the keypoints, clean or jittered. This adds what eight
  keypoints cannot carry.

Share of snippets within 1% of MATLAB's value (of its `wave_amp_mean` for `wave_amp_asym` and
`wave_amp_para`, of pi for `wave_phase_para`):

| column | same input | same input, jitter | dense, clean | dense, realistic |
|---|---|---|---|---|
| `wave_freq_hz` | 100% | 98% | 98% | 81% |
| `wave_freq_proximal_hz` | 100% | 98% | 97% | 76% |
| `wave_freq_central_hz` | 100% | 98% | 98% | 81% |
| `wave_freq_distal_hz` | 100% | 97% | 98% | 82% |
| `wave_amp_mean` | 90% | 86% | 44% | 7% |
| `wave_amp_asym` | 84% | 84% | 29% | 4% |
| `wave_amp_para` | 77% | 74% | 32% | 3% |
| `wave_amp_integral` | 90% | 86% | 40% | 16% |
| `wave_phase_asym` | 84% | 81% | 22% | 13% |
| `wave_phase_para` | 96% | 92% | 58% | 20% |
| `wave_phase_rsq` | 93% | 87% | 68% | 52% |
| `wave_phase_cycles` | 63% | 68% | 20% | 9% |
| `wave_static_mean` | 100% | 93% | 6% | 7% |
| `wave_freq_dominance` | 92% | 88% | 20% | 0% |
| `wave_fit_error` | 82% | 86% | 12% | 3% |
| `wave_xy_fit_error` | 81% | 87% | 28% | 2% |
| `wave_disp_amp_max` | 68% | 47% | 28% | 2% |
| `wave_angular_amp` | 66% | 71% | 27% | 4% |
| `wave_length_px` | 100% | 100% | 86% | 8% |
| `wave_bad_window` | 100% agree | 100% agree | 100% agree | 93% agree |

On the same input every column correlates at r >= 0.97 with MATLAB's, except `wave_phase_rsq`
on clean keypoints (0.68, from one window; 93% within 1%). What remains is the sampling (the
pipeline smooths at the trace's own points, about 1 px apart, trackanno at 128 points) and
MATLAB's `spaps` stopping within 1% of its budget. Fed the dense skeleton itself, at MATLAB's own
points and body centre, trackanno matches MATLAB within 1% in every resolvable window.
Against the dense skeleton, the static angle differs by the body
axis (see above), the amplitude profile carries detail between keypoints that the spline cannot
recover, and on realistic input the integer-pixel skeleton and the keypoint jitter each add noise
of their own.

### Against the simulator

`validation/accuracy.py` measures simulated cells as the feature table does and compares every
clip column with what the cell did. `validation/accuracy_sweep.sh` runs it as SLURM arrays, and
its `report` command puts the runs on one page: [accuracy.md](accuracy.md) has every column.

    uv run python validation/accuracy.py simulate --simulator PATH/synthetic_leishmania.py --out OUT/part_0000 --cells 20 --noise real --centerline
    uv run python validation/real_table.py --config PROJECT/config.yaml --out REAL.parquet
    uv run python validation/accuracy.py merge --parts OUT --out OUT/report --real REAL.parquet

* **Truth.** Frequency, direction and length are the simulator's parameters. Amplitude, phase,
  wavelength and static shape come from its exact tangent angle, unsmoothed: a least-squares
  sinusoid at the true frequency at each point of the first 0.9 of the flagellum. Motion is its
  swimming before the body rocks with the beat; input columns are what was fed in. Columns that
  describe the analysis (fit errors, bad windows, window length) take the same analysis of the
  exact flagellum. `wave_excess`, `inst_excess`, `inst_confident_frac` and `inst_uncertain` have
  no true value.
* **Noise.** Keypoint error as measured on frozen real cells: 0.5 to 1.6 px RMS, growing towards
  the Tip, correlated in time (lag one 0.45 along the chain, 0.70 across, at 100 fps) and between
  neighbouring nodes (0.65); 3% of frames and 0.5% of keypoints dropped. A second run uses white
  noise of 0.3 px on Head and Base and 0.6 px on the flagellum.
* **Runs.** 490 cells (10,574 clips of 0.5 s) at 100 fps and 0.325 um/px with each noise. With
  the measured noise, 171 to 200 cells each at 50 fps, at 200 fps, at 0.65 um/px, with tip-to-base
  beats of 24 to 40 Hz and with tip-to-base cells turning up to 8 rad/s. Cells that switch beat
  type too often for a clip to hold one beat drop out.
* **Off.** The share of clips whose error exceeds the spread (IQR / 1.349) of that column among
  291 labelled real clips (0.5 s, 100 fps, 20x) of the matching behaviour: tip-to-base for fast
  beats, base-to-tip for slow, frozen for still. The error is first put in the real clips' pixel
  size and frame rate, and a `wave_*` column with an `inst_*` counterpart takes the counterpart's
  real spread. It counts clips wrong by more than real cells differ.
* **Resolvable.** At least 2.5 cycles in the 0.75 s window and a wavelength of at least 2.5
  keypoint spacings (0.42 L). A third of the simulator's slow beats are shorter waves, which eight
  keypoints cannot sample (see Limits); keypoints cannot tell whether real base-to-tip waves are
  that short.

With the measured noise at 100 fps (p90 of the error, relative where marked %, or the median
error where a column reads off-centre):

| column | fast beats | slow beats | use |
|---|---|---|---|
| `inst_freq_hz` | 1.4%, 2% off | 33%, 9% off (resolvable 3.8%, 6% off) | yes; check `inst_uncertain` |
| `wave_freq_hz` | 4.7%, 3% off | 109%, 14% off | fast beats |
| `wave_freq_proximal_hz`, `_central_hz`, `_distal_hz` | 4.2 to 44%, 2 to 7% off | 95 to 141%, 15 to 18% off | fast beats |
| `inst_direction`, `wave_direction`, `wave_flow_direction` | resolvable: 97 to 99% right | resolvable: 91 to 94% right | resolvable waves (74 to 80% right over all slow clips) |
| `inst_angle_mean`, `inst_angle_sd`, `wave_static_mean`, `wave_static_asym`, `tip_angle_std` | 0% off | 0 to 10% off | yes |
| `inst_amp_mean` | 42% (resolvable 16%), 10% off (1%) | 87% (resolvable 38%), 25% off (4%) | resolvable waves |
| `inst_amp_asym`, `inst_phase_asym`, `inst_phase_slope`, `inst_wavelength_px` | resolvable: 1 to 3% off | resolvable: 2 to 14% off | resolvable waves |
| `wave_phase_slope`, `wave_phase_cycles`, `wave_phase_asym`, `wave_wavelength_px`, `_ratio` | resolvable: 2 to 5% off | resolvable: 8 to 22% off | resolvable waves |
| `wave_amp_asym`, `wave_speed_px_s` | resolvable: 8%, 13% off | resolvable: 10%, 16% off | with care |
| `wave_amp_mean`, `wave_amp_integral` | median 15 to 21% low, 12 to 25% off | median 7 to 21% low, 11 to 30% off | not as amplitudes |
| `wave_angular_amp`, `wave_disp_amp_*` | median 9 to 41% high | median 19 to 56% high | ranks only |
| `wave_amp_para`, `wave_phase_para`, `wave_phase_rsq` | resolvable: 15 to 32% off | resolvable: 16 to 25% off | no |
| `inst_amp_para`, `inst_phase_para`, `inst_curvature_mean` | 26 to 28% off | 16 to 34% off | no |
| `body_speed_*`, `body_net_displacement`, `body_path_length`, `body_radius_gyration` | 0.6 to 7.2 px or px/s, 0% off | 0.3 to 6.5, 0% off | yes, for moving cells |
| `body_len_mean`, `flagellum_len_mean`, `wave_length_px` | 1.0%, 7.8%, 12% | 1.0%, 13%, 23% | yes |
| `body_len_std`, `flagellum_len_std`, `flagellum_len_cv` | true 0, read 0.9 px, 1.5 px, 0.03 | 0.9 px, 2.9 px, 0.07 | jitter, not the cell |
| box columns (`speed_*`, `turn_*`, `path_length`, ...) | 0 to 12% off | 18 to 56% off | prefer `body_*` |
| `immotile_frac`, `body_immotile_frac` | 9%, 0% off | 64%, 43% off | not for slow swimmers |

Still cells read the noise: `body_speed_mean` 4.4 px/s, `inst_angle_sd` 0.15 rad and
`body_path_length` 2.2 px over a clip.

The `wave_*` columns smooth as the `inst_*` columns do, so on resolvable waves their phase and
wavelength read as well. Their amplitudes still read low, since the 0.75 s window reads the peak
bin alone and a beat between two bins loses up to 36%, and the swing of each point
(`wave_angular_amp`, `wave_disp_amp_*`) reads high, since the jitter adds to it. With the
pipeline's own smoothing (`matlab=True`) the phase flattens along the flagellum: on 80 cells
`wave_wavelength_px` was off in 36% of fast resolvable clips (5% with the fixed cutoff) and
`wave_amp_para` in 83% (32%).

Columns that describe the analysis follow the noise more than the cell. With the measured noise
the pipeline's 10% length test drops frames of slow beats: `wave_window_frames` falls from 75 to a
median of 31, `wave_bad_window` agrees with the exact flagellum's in 29% of slow clips (71% of
fast ones), and the frequency loses resolution with the window. Real base-to-tip clips keep a
median of 28 frames.

**Real clips are harder.** Frozen real cells read about twice the amplitude and speed the measured
noise gives a still simulated cell (`inst_amp_mean` 0.23 against 0.13 rad, `body_speed_mean` 10.6
against 4.4 px/s, `body_rotation_speed` 1.3 against 0.3 rad/s), and real beats stand out less: the
median `inst_excess` is 5 to 7 on real beating clips, against 20 (slow) and 59 (fast) simulated.
The noise spectrum does match: on frozen cells `inst_freq_hz` reads 2.9 Hz, against 7.3 Hz with
the measured noise and 31 Hz with white noise. Read the simulated errors as a best case and judge
real clips by their own confidence:

| `inst_excess` | `inst_freq_hz` within 10% (simulated) | direction right (all waves) | real base-to-tip | real tip-to-base |
|---|---|---|---|---|
| below 3 | 36% | 50% | 8% | 4% |
| 3 to 5 | 63% | 66% | 34% | 33% |
| 5 to 10 | 92% | 74% | 26% | 26% |
| 10 to 30 | 100% | 89% | 21% | 15% |
| 30 or more | 100% | 92% | 2% | 16% |

`inst_uncertain` marks the clips below 5: there `inst_freq_hz` is within 10% in 54% of fast and
45% of slow simulated clips, against 100% and 98% above it. `wave_freq_hz` needs a `wave_excess`
of 8 (100% of fast and 79% of slow clips within 10%); 38% of real base-to-tip and 21% of
tip-to-base clips reach it. `inst_confident_frac` is stricter than needed: simulated clips with
any confident frame are within 10% in 100%, those without in 88% (fast) and 73% (slow), but 66% of
real tip-to-base and 83% of base-to-tip clips have none. The page
[accuracy.md](accuracy.md) repeats these tables with the clip counts.

Under other conditions (see [accuracy.md](accuracy.md) for every column):

* **Frame rate.** At 50 fps the simulator's fast beats (15 to 28 Hz) reach the Nyquist frequency:
  on fast clips `inst_freq_hz` is 8% off, `inst_amp_mean` 51% and the direction right in 77%
  (resolvable). At 200 fps the per-frame columns read as at 100 fps, but the default 75-frame
  window lasts 0.375 s, so slow beats lose `wave_freq_hz` (35% off, against 14%): scale
  `spectral.window` with the frame rate.
* **Pixel size.** At 0.65 um/px (a 27 px flagellum) fast-beat frequency holds (1% off), slow beats
  lose (16%), and shape columns suffer: `inst_amp_mean` 17% and 33% off, `inst_curvature_mean` 51
  and 38%, `body_turn_abs_mean` on slow cells 100%. Real cells at 20x lie between the two scales
  (a median flagellum of 34 px, against 54 px simulated).
* **Fast beats.** Tip-to-base beats of 24 to 40 Hz read as well as slower ones: `inst_freq_hz`
  p90 1.7%, 1% off; `wave_freq_hz` 10% off.
* **Turning.** For cells turning at up to 8 rad/s, `body_rotation_speed` is within 0.11 rad/s
  (p90) and `body_turn_abs_mean` within 1.0 rad/s. The box centre sweeps around a turning cell,
  so `speed_mean` reads 49 px/s fast (median). In the other runs cells hardly turn, and
  `body_rotation_speed` reads the body's rocking with the beat, 0.15 to 0.27 rad/s.
* **White noise.** White noise of 0.3 and 0.6 px, though smaller, has power at the beat
  frequency: slow-beat `inst_freq_hz` p90 rises from 33% to 307% (18% off).
* **Centerline.** A 129-node centerline with the same noise (assumed: no centerline model's error
  has been measured) reads fast beats as keypoints do (`inst_amp_mean` p90 12%) and slow ones
  worse (58% on resolvable waves, against 38%). `flagellum_len_mean` is within 3.1% (fast) and
  7.1% (slow) (p90), closer than from keypoints.

### Beat per frame

`validation/run.py` tracks 250 simulated cells with white jitter (0.3 px on Head and Base, 0.6 px
along the flagellum), 3% dropped frames and 0.5% dropped keypoints. It is deterministic, so a
rerun reproduces the numbers below.

    uv run python validation/run.py --simulator PATH/synthetic_leishmania.py --out OUT --workers 3

Frame by frame: 70,615 frames inside one beat type with a resolvable wave, against the simulator's
beat at that frame. The windowed estimate is the window centred on the
frame. Frames without a value count as wrong.

| estimate | frequency within 10% | within 5% | direction right |
|---|---|---|---|
| per frame, clean keypoints | 97.1% | 94.8% | 98.7% |
| per frame, with jitter | 87.3% | 84.8% | 88.6% |
| per frame, with jitter, `inst_excess` >= 30 (59% of frames) | 100.0% | 99.2% | 99.1% |
| windowed, with jitter (a value in 80% of frames) | 67.0% | 57.7% | 75.1% |

The wavelet width, jump penalty, smoothing cutoff and confidence cut were chosen on cells with seeds
below 250. On 250 fresh cells (`--first-seed 5000`) the same rows read 96.7%, 86.8% and 99.9% for
the frequency and 98.1%, 88.6% and 99.4% for the direction.

After 155 switches between beat types, the per-frame frequency settles within 10% of the new beat
already during the simulator's 0.2 s blend (median 6 frames before it ends; 81% settle), the
windowed one 22 frames after it (68% settle). Over 50-frame clips with jitter, every clip has a
value: `inst_freq_hz` is within 2.1% of the simulator's frequency (p90), `inst_wavelength_px`
within 1.1% of its wavelength (median; `wave_wavelength_px` within 0.9%) and `inst_direction`
right in 96.6%. Medians over the frames with `inst_excess` >= 30 alone reach 1.6% and 99.4%, but
leave a quarter of base-to-tip clips and an eighth of tip-to-base clips without a value; on those
clips the all-frame median is right in direction 82% of the time, so read `inst_confident_frac`
alongside.

Against MATLAB's outputs for the same 0.75 s snippets (`validation/matlab/compare.py`), the
per-frame frequency lies within half a MATLAB bin (0.66 Hz) of MATLAB's in 81 to 91% of snippets.
Amplitude and phase gradient read 14 to 23% and about 10% higher than MATLAB's, because the
pipeline's smoothing and its peak-bin readout both lower them. On the same snippets, against the
true beat (computed independently from the simulator's angle):

| clean / jittered keypoints | MATLAB | per frame |
|---|---|---|
| amplitude, median error | -18% / -18% | -0.6% / +0.8% |
| phase slope, median error | -17% / -18% | +1.7% / -2.5% |
| phase asymmetry, median error | -0.56 / -0.45 rad | 0.00 / -0.03 rad |
| frequency, p90 error | 0.56 / 0.61 Hz | 0.17 / 0.29 Hz |
| direction right | 94% / 98% | 100% / 99% |

On a clean, noise-free wave the two agree where MATLAB's window is exact: on a frequency bin,
frequency and amplitude match, and the remaining gap is the pipeline's smoothing (amplitude 16%
low at 60 px, 1.4% at 400 px; phase gradient 18% low at 60 px, 8% at 400 px). Without that
smoothing, the pipeline's analysis and the per-frame readout both land within 2% of the truth.

How much beat the per-frame readout needs, on synthetic beats with and without jitter:

| beat available | frequency |
|---|---|
| half a period | 25% off: not measurable |
| 1 period | 2 to 3% off |
| 3 periods | within about 2%; `inst_excess` passes 30 from about 3 periods |
| a burst of another frequency for 1 period | 26 to 61% of the change shows |
| a burst for 3 periods | 87 to 97% of the change shows, 80 to 97% of its frames within 10% |

The 0.75 s window needs a burst to last about 0.4 s, whatever its frequency. A narrower wavelet
(omega0 = 3) would catch 2-period bursts but drops the per-frame accuracy with jitter from 94% to
88% of frames within 10%; the jump penalty makes no difference to brief bursts.

### Real tracks

On 100 real tracks (powa7, 100 fps, 0.325 um/px, 6,192 windows), windows neither bad nor censored
above 15 Hz are 99.9% tip to base and those of 4 to 10 Hz 90% base to tip with a static angle of
0.92 rad, as expected for *Leishmania*; the spectral and flow directions agree on 98% and 91% of
them. 36% of real windows are marked bad.

On powa_large (670 labelled clips, 2-fold leave-movie-out), real beats are slow or weak: only 5 to
22% of base-to-tip frames reach `inst_excess` 30. The `beat` group alone scores a macro-F1 of
0.68 with its clip medians over all frames inside the cone, against 0.56 over confident frames only.

## Limits

* **Spatial resolution.** Seven nodes give six segments, so a wave shorter than 2.5 segments
  (lambda < 0.42 L) cannot be measured: it folds into a longer wave running the other way, with a
  linear phase that looks entirely normal. Direction is then right in fewer than half the windows.
  Treat a measured `wave_wavelength_ratio` below 0.5 with suspicion.
* **Slow beats.** A beat needs 2.5 cycles in the window; slower ones are censored. A longer
  `spectral.window` lowers the floor but blurs switches between beat types.
* **Brief changes.** The per-frame readout follows a change of beat that lasts about 3 periods
  (0.15 s at 20 Hz, 0.3 s at 10 Hz); a shorter one shows only in part, and half a period of beat
  gives no frequency. Its ridge starts at 1.5 Hz, so on a short flagellum with a weak beat slow
  drift of the shape can win; `inst_excess` stays below the confidence cut there.
* **Angle slips.** At a sharp bend, often where a keypoint doubles back onto its neighbour, the
  angle unwrapped along s can turn the other way from one frame to the next, so the rest of the
  flagellum reads a whole turn off in that frame. The per-frame amplitude and the spread of the
  angle are inflated around such frames, and the windowed `wave_angular_amp` too. The angle is
  not corrected in time.
* **Confidence of slow beats.** Each frequency's wavelet collects noise in proportion to its
  bandwidth, and a slow beat's overtones fall inside the searched range, so `inst_excess` favours
  fast beats: a 4 Hz beat reads about a third of a 20 Hz beat of the same size. On the simulator
  40 to 48% of base-to-tip frames reach 30, against 72 to 77% of tip-to-base frames; on powa_large
  4 to 9%, against 67%. Compare `inst_excess` only between beats of similar frequency.
* **The pipeline's smoothing** (`matlab=True` only). `spaps` allows an RMS residual of 0.45 px
  at any scale, so a flagellum of 25 to 90 px (20x) is smoothed hard. Against the simulator's
  parameters, wavelengths come out 31% long (median), and on the exact flagellum the direction is
  wrong in 7% of windows, mostly flagella under 30 px or waves longer than 2 L. It smooths a
  flagellum whose sideways swing is within about 1 px to a straight line (6 of 86 simulated
  windows), and it smooths x and y separately, so turning a cell by 45 degrees in the image
  changes its wavelength by up to 9%. The fixed cutoff avoids all three.
* **Keypoint jitter.** Read `inst_excess` (`wave_excess` for the window) as the confidence of a
  clip; below 5 (8) the frequency is often lost in the noise, and `inst_uncertain` marks it. Jitter moves the per-frame length of
  a flagellum by more than the 10% the pipeline allows: with white jitter a third of windows on
  flagella under 30 px are marked bad (5% above that), with the noise measured on real cells the
  windows of slow beats keep a median of 31 of 75 frames. The spread of a length over a clip
  (`*_len_std`, `flagellum_len_cv`) is mostly this jitter. Turning below about 0.5 rad/s cannot be
  told from straight swimming over 0.1 s.
* **Units.** Lengths and speeds are in px, so features from movies at different magnifications are
  not comparable, and `IMMOTILE_PX_PER_SEC` (10 px/s) assumes about 0.3 um/px.
