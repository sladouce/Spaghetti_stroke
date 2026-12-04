# Gaze laterality during an everyday meal after stroke: replication package

Data and code to reproduce the analyses, tables and figures of the article *Wearable eye tracking during an everyday meal can reveal lateral gaze biases not apparent on cognitive screening: a single-case series in chronic stroke*.

Four chronic stroke survivors (Patients 1–4) and 21 older adults (the comparison sample, C01–C21) ate a plate of spaghetti while wearing eye-tracking glasses and motion sensors. A computer-vision model located the plate in the video of the glasses' scene camera, so gaze could be expressed relative to the plate centre. Gaze laterality is the horizontal displacement of gaze from the plate centre, in degrees of visual angle. Because the scene camera turns with the head, gaze laterality is also divided into the position of the eyes in the head and the direction of the head relative to the plate. Each patient is compared with the comparison sample using single-case statistics (Crawford–Howell test, Benjamini–Hochberg correction).

## What is shared

The package contains only derived, pseudonymised tables in CSV format:

- the gaze point and the plate centre in the scene image, one row per video frame, with the object under gaze;
- the validity of the eye tracker's gaze stream;
- the four head and trunk angles analysed in Supplementary Methods B;
- the synchronisation of the motion recordings.

It does not contain:

- scene videos;
- raw eye-tracking or motion recordings;
- computer-vision outputs;
- clinical, demographic or questionnaire data.

Table 1 (patient characteristics) therefore cannot be regenerated here. Everything else in the article can, as listed under [Outputs](#outputs).

The plate-detection model and its training images are available at https://github.com/sladouce/Spaghetti_Eye-tracking.

## Quick start

Requires Python 3.10 or later. The results were produced with Python 3.11 and the package versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python scripts/run_all.py
```

`run_all.py` runs every step in order. It finishes by comparing every regenerated table cell and every value quoted in the text with the published values (`scripts/check_manuscript_values.py`). A full run takes about a minute, and the outputs are written to `results/`. Run `python scripts/run_all.py --skip-figures` to skip the figures. Unit tests: `python -m unittest discover -s tests`.

## Folder structure

```
config/              analysis settings (analysis.json), the same analysis restricted to the
                     19 comparison participants with complete motion data
                     (analysis_complete_motion.json), and the alternative region definitions
                     (sensitivity.json)
data/                the shared data (described below)
manuscript_values/   the values printed in the article, used by check_manuscript_values.py
scripts/             one script per analysis step, table or figure; run_all.py runs them all
src/meal_single_case/ analysis code: reading the data (config.py), gaze measures, single-case
                     statistics, sensitivity analyses, plate-relative densities, and
                     (preprocessing.py) the function that derived the plate-centre column from
                     the computer-vision outputs
preprocessing/       reconstruct_orientation.py: head and trunk orientation from the raw
                     inertial recordings (Supplementary Methods B); documentation only
assets/              drawings and photograph used in Figures 1 and 2
tests/               unit tests
```

The two preprocessing modules document how the shared tables were derived from the raw recordings and the computer-vision outputs. They cannot be run on the shared data.

## Data

All times are in seconds. Image positions are in pixels of the scene image (1920 × 1080), measured from the image centre: x is positive to the right and y is positive downwards. Angles are in degrees. Participants are identified by `participant`: C01–C21 for comparison participants and Patient 1 to Patient 4 as in the article. `group` is `comparison` or `patient`.

### `data/gaze_frames.csv`

One row per scene-video frame (about 25 per second) for which a valid gaze sample and a plate centre were available, within the analysed meal interval. The file has 229,111 rows covering 25 participants.

| Column | Description |
|---|---|
| `time_s` | Time since the first analysed frame |
| `gaze_x_px`, `gaze_y_px` | Position of the gaze point relative to the image centre |
| `plate_x_px`, `plate_y_px` | Position of the plate centre (centre of the detected bounding box) relative to the image centre |
| `plate_centre_unchanged_s` | Total duration of the run of identical plate-centre coordinates that this frame belongs to. Every frame of a run longer than 5 s is excluded from all analyses. |
| `object_under_gaze` | `plate`, `glass` or `grinder` when the frame's gaze sample fell inside the bounding box detected for that object (priority glass > grinder > plate), `background` otherwise. No fixation detection is involved. |

The analysis code (`read_gaze` in `src/meal_single_case/config.py`) derives the measures used in the article:

- **gaze laterality** = `gaze_x_px − plate_x_px`; negative values are to the left of the plate centre;
- **eye-in-head position** = `gaze_x_px`, the position of the gaze point relative to the image centre, which lies straight ahead of the head;
- **head direction relative to the plate** = `−plate_x_px`; positive values mean that the head was pointed to the right of the plate.

Gaze laterality is therefore the sum of eye-in-head position and head direction. All three are converted to degrees with the processing factor of 0.0587° per pixel. This factor is an approximation (Supplementary Methods A). The region boundaries are ±10° (central region) and ±47.5° (outer limit).

### `data/gaze_stream_quality.csv`

One row per participant. Describes the eye tracker's own 100-Hz gaze stream within the analysed interval, extended by one video frame at each end (Section 3.1, Tables S8 and S9).

| Column | Description |
|---|---|
| `interval_start_s` | Time of the first analysed frame from the start of the scene video. Used only to place gaze and motion in the same 2-s bins (Supplementary Methods B). |
| `analysed_duration_s` | Length of the analysed interval |
| `video_frames` | Number of scene-video frames in the analysed interval |
| `frames_with_valid_gaze` | Number of those frames for which a new valid gaze sample had been recorded since the previous frame (each such frame has a row in `gaze_frames.csv`) |
| `gaze_samples`, `valid_samples` | Number of 100-Hz samples, and of samples with a gaze estimate |
| `gaps_n` | Number of gaps. A gap is a run of samples without a gaze estimate. |
| `gap_median_s`, `gap_p95_s`, `gap_longest_s` | Gap durations, each measured as the time between the valid samples on either side |
| `gaps_over_1s_n` | Number of gaps longer than 1 s |

### `data/head_trunk_orientation.csv`

Head and trunk orientation at 25 Hz within the analysed interval, for the four patients and the 19 comparison participants who wore both motion sensors (212,988 rows). Only the four angles analysed in the article are included.

| Column | Description |
|---|---|
| `time_s` | Time on the clock of `gaze_frames.csv` (0 = first analysed video frame). The motion recording can start a few seconds after the first analysed frame. |
| `head_pitch`, `head_yaw` | Head orientation (inertial sensors built into the glasses) |
| `trunk_roll` | Trunk orientation (sensor on a chest belt at the lower end of the sternum) |
| `head_on_trunk_yaw` | Yaw of the head relative to the trunk |

Angles are relative to the participant's average seated posture. Positive pitch is forward flexion, positive roll is a tilt to the participant's right, and positive yaw is a rotation to the participant's right. Supplementary Methods B explains why the yaw angles were not used to interpret the gaze shifts: they did not agree with the head direction measured from the scene camera.

### `data/motion_synchronisation.csv`

One row for each recording in `head_trunk_orientation.csv` (Supplementary Methods B).

| Column | Description |
|---|---|
| `clock_fit_residual_ms` | Residual of the linear mapping between the motion and eye-tracker clocks |
| `clock_anchor_difference_s` | Difference between the two independent estimates of the clock offset |
| `gaze_interval_covered` | Proportion of the analysed gaze interval covered by the motion recording |
| `standing_posture_detected` | Whether a standing posture before the meal could be identified |
| `forward_axis_planarity` | Proportion of trunk tilt variance along the estimated forward (sagittal) axis |
| `forward_axis_split_half_difference_deg` | Angle between the axes estimated from the first and second halves of the meal, ignoring direction |
| `forward_axis_direction_consistent` | Whether the two halves gave the same direction (sign) of the axis |

## Outputs

| Article | Produced by | Output in `results/` |
|---|---|---|
| Table 2; Table S5 | `run_analysis.py`, `build_reporting_statistics.py`, `build_manuscript_tables.py` | `manuscript_tables/table_2.csv`, `table_s5.csv`; full results in `tables/single_case_results_reporting.csv` |
| Section 3.3 (eye and head contributions) | `build_eye_head_analyses.py` | `tables/eye_head_components.csv`, `tables/eye_head_components_tests.csv` |
| Table S1 | `build_table_s1.py` | `manuscript_tables/table_s1.csv` |
| Table S2 and Supplementary Analysis C | `build_table_s2.py`, `build_eye_head_analyses.py` | `manuscript_tables/table_s2a.csv`, `table_s2b.csv`; `tables/within_meal_drift.csv`, `plate_minus_grinder_drift.csv`, `grinder_sample_coverage.csv`, `eye_head_drift.csv`, `eye_head_drift_tests.csv` |
| Table S3 | `build_manuscript_tables.py` | `manuscript_tables/table_s3.csv` |
| Table S4 and Supplementary Methods B | `build_table_s4.py`, `build_eye_head_analyses.py` | `manuscript_tables/table_s4.csv`; `tables/head_trunk_movement.csv`, `tables/imu_vs_camera_check.csv` |
| Table S6 | `run_analysis.py --config config/analysis_complete_motion.json`, `build_manuscript_tables.py` | `manuscript_tables/table_s6.csv` |
| Table S7 | `run_sensitivity.py`, `build_manuscript_tables.py` | `manuscript_tables/table_s7.csv` |
| Tables S9–S12 (data flow, constant offset, leave-one-out, first 200 s) | `build_supplementary_analyses.py` | `manuscript_tables/table_s9.csv` to `table_s12.csv`; full results in `tables/offset_sensitivity.csv` and `tables/first_200s_results.csv` |
| Table S8 and the values reported in the text | `build_text_values.py` | `manuscript_tables/table_s8.csv`, `manuscript_text_values.csv` |
| Figure 1 | `build_figure1_setup.py` | `figures/figure1_setup_and_reference_frame.png` and `.svg` |
| Figure 2 and Figure S1 | `run_analysis.py`, `build_eye_head_analyses.py`, `build_figure2_gaze_composite.py` | `figures/figure2_gaze_composite.png`, `figures/figure_s1_time_course.png` and `.svg` |

`build_setup_drawing.py` rearranges the original line drawing (`assets/setup.png`) into the drawing used in Figure 1 (`assets/setup_tray.png`). Its output is included, so it does not need to be run.
