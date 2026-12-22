# sensor-spoof-detect

Find spoofed GNSS, IMU and LiDAR data on robots and drones by checking the
sensors against each other in a Kalman filter.

The project is simulation based. So far it has a planar vehicle simulator
with GNSS fixes, two GNSS spoofing profiles (a position jump and a slow
drag-off), wheel odometry speed, a gyro yaw rate with the Bosch BMI088
noise density and zero-rate offset, a magnetometer with Bosch BMM150
noise, a constant-velocity Kalman filter (an EKF once the speed is fused),
a unicycle EKF that lets the gyro carry the heading, a per-step normalised
innovation squared (NIS) gate and a two-sided CUSUM on the innovations.
A 2D LiDAR scan simulator (Slamtec RPLIDAR A1M8 range limits) with a range
shift and a fake object attack is in. Checked beam by beam against the
map from the filter's pose, the scans miss a 0.3 m range shift, because
the pose error is larger than the LiDAR noise
(`experiments/lidar_residuals.py`). Fitting a pose correction and a
common shift to each scan first finds a 5 cm shift on 95 % of scans
with no clean scan flagged, and leaving out the beams that read far
short of the map keeps a fake object from pulling the fit, so the two
attacks show up in different numbers (`experiments/lidar_scan_fit.py`).
Each number has its own alarm: a CUSUM on the shift finds a 1 cm shift
after a median 2 s at about one false alarm an hour, and two scans in a
row with short beams report a fake object 0.2 s after it appears
(`experiments/lidar_alarms.py`). The map is exact in these runs, and the
`spoofdet` command does not read scans yet.

With GNSS as the only sensor the gate catches a 15 m jump within about 2 s
but misses a 1 m/s drag-off completely, even after it has pulled the track
60 m away. Adding wheel speed exposes a 1 m/s drag-off along the direction
of travel (the gate trips on 94 % of steps after the first 2 s), but not a
pull sideways, because speed says nothing about heading. With the gyro a
1 m/s sideways pull trips the gate on 93 % of steps. A 0.2 m/s sideways
pull still trips it on only 8 %: the gyro measures turns, not heading, so
the filter's heading slowly follows the spoofed track. The innovations
stay small but lean to one side, and a CUSUM on them adds that up: at
about one false alarm an hour it finds the 0.2 m/s sideways pull on every
run after a median 8 s, where a NIS gate with the same false alarm rate
finds it on 54 % of runs after 38 s. An attacker who pulls more slowly
still gets through: at 0.02 m/s sideways the fixes end 11 m off after
9 minutes on most runs with no alarm, because the filter's heading turns
onto the spoofed track within a few minutes and the lean goes away.
A real gyro makes this worse. The BMI088's 1 deg/s zero-rate offset makes
the plain filter's CUSUM alarm on most steps, so the filter now estimates
the offset as a fifth state. That brings clean-run false alarms back to
0.4/h, but the offset estimate is one more way for the filter's heading to
turn onto the spoofed track: with a random walk on the offset for
temperature drift, a 0.1 m/s sideways pull is found on 22 % of runs,
against all of them before. A magnetometer heading (Bosch BMM150 noise)
closes that gap, since the filter's heading can no longer turn without the
magnetometer disagreeing: 0.1 m/s is found on every run after a median
13 s and 0.02 m/s on 97 % of runs. That holds only for a well calibrated
magnetometer. A 2 uT hard-iron offset, the residual the datasheet gives
after calibration, tilts the heading by about 4 degrees and the CUSUM then
alarms thousands of times an hour on clean runs. Estimating that offset as
two more filter states brings false alarms back to 0.5/h, at a price: the
filter can explain part of a slow pull as offset, so 0.05 m/s is found on
74 % of runs and 0.02 m/s on 25 %. A tighter calibration (0.5 uT prior
and offset) gives the same numbers, because the turns in the first minute
teach the filter the offset whatever the prior was. Holding the offset
estimate once it has been learned stops the drag pulling it, but the
small error left in the held offset makes the heading innovation lean
too: held at 60 s, 0.05 m/s is found on 97 % of runs, while clean runs
alarm 37 times an hour. Raising the magnetometer's noise figure instead
still leaves 769 false alarms an hour. A first learned detector, a
logistic regression on 30 s windows of the innovations trained on
sideways drags, does worse than the CUSUM at the same false alarm rate
on every attack tried, including the ones it was trained on (0.05 m/s
found on 50 % of runs against 74 %). A Gaussian fitted to clean 30 s
windows only, which alarms on how far a window's mean innovations are
from the clean ones, does better than both on the slow drags: 0.05 m/s
found on 98 % of runs after a median 32 s, to the left or the right,
against 74 % after 59 s for the CUSUM. It is slower on a sudden 5 m jump
(2.7 s against 0.3 s). Running the two together, alarming on either with
the alarm budget split between them, keeps most of both: 0.05 m/s found
on 95 % of runs and the jump in 0.4 s. Its clean test runs alarmed 1.1
times an hour against a budget of 0.8 set on 100 clean runs, but that
budget was itself low: set on 500 clean runs it is 1.0 an hour, and on
500 clean test runs (83 h) the pair alarms 0.9 times an hour and finds
0.05 m/s on 93 % of runs. A per-step chi-square gate on the filter's
NIS, at the same false alarm rate, finds the slow sideways drags no more
often than its false alarms alone would (0.05 m/s on 20 % of runs) and
misses 17 % of 5 m jumps; HOW_IT_WORKS.md has the full table of all five
detectors and the plot below, from `experiments/detector_table.py`.

![Fraction of runs alarmed against time after onset](figures/detection_by_time.png)

HOW_IT_WORKS.md explains the
filters, the detectors and where the simulation flatters them; NOTES.md
has the dated numbers.

## Run it

```sh
pip install -e ".[dev]"
pytest
python experiments/crude_gnss_gate.py   # about 35 s
python experiments/odo_cross_check.py   # about 150 s
python experiments/cusum_vs_gate.py     # about 140 s
python experiments/slow_drag.py         # about 4 min
python experiments/gyro_offset.py       # about 12 min
python experiments/magnetometer.py      # about 10 min
python experiments/hard_iron.py         # about 14 min
python experiments/hard_iron_prior.py   # about 18 min
python experiments/hard_iron_hold.py    # about 16 min
python experiments/learned_vs_cusum.py  # about 4 min on 4 cores
python experiments/clean_gaussian.py    # about 4.5 min on 4 cores
python experiments/either_alarm.py      # about 4 min on 4 cores
python experiments/calibration_size.py  # about 8 min on 4 cores
pip install -e ".[plot]"
python experiments/detector_table.py    # about 6 min on 4 cores
python experiments/gnss_rate.py         # about 4 min on 4 cores
python experiments/gnss_rate_threshold.py  # about 27 min on 4 cores
python experiments/drift_1hz.py         # about 8 min on 4 cores
python experiments/drift_10hz.py        # about 5 min on 4 cores
python experiments/drift_5hz.py         # about 8 min on 4 cores
python experiments/gnss_correlated.py   # about 6 min on 4 cores
python experiments/gnss_error_states.py # about 10 min on 4 cores
python experiments/drag_hiding.py       # about 15 min on 4 cores
python experiments/hard_iron_hold_gm.py # about 11 min on 4 cores
python experiments/wheel_slip.py        # about 3 min on 4 cores
python experiments/wheel_scale_state.py # about 11 min on 4 cores
python experiments/lidar_residuals.py   # about 30 s on 4 cores
python experiments/lidar_scan_fit.py    # about 7 min on 4 cores
python experiments/lidar_alarms.py      # about 8 min on 4 cores
```

## Check a log

`pip install -e .` also installs a `spoofdet` command. It reads a CSV log
with a header row and one row per sample at a fixed rate: `t_s`, `east_m`
and `north_m` (GNSS fixes in a local ENU frame), `speed_mps` (wheel
odometry), `yaw_rate_radps` (gyro, counterclockwise positive), and
optionally `mag_fwd_ut` and `mag_left_ut` (horizontal magnetometer
reading, body frame). It runs the five-state gyro filter, adds the
magnetometer and its hard-iron states when those columns are there, and
prints the CUSUM alarms grouped into intervals:

```sh
spoofdet simulate log.csv --attack drag-across --size 0.1   # 10 min, 10 Hz
spoofdet detect log.csv --out steps.csv                     # about 2 s
```

```
log.csv: 6000 samples, 599.9 s, GNSS 10 Hz, wheel speed, gyro, magnetometer
alarms 8.8 s to 8.8 s: 1 (across 1)
alarms 84.0 s to 162.7 s: 8 (across 5, speed 1, heading 2)
alarms 202.0 s to 305.9 s: 52 (across 51, heading 1)
alarms 342.2 s to 342.2 s: 1 (speed 1)
alarms 399.5 s to 597.9 s: 104 (across 104)
```

The pull starts at 60 s. The single alarms at 8.8 s and 342.2 s are false
alarms: the same seed without the attack alarms at 8.8 s, 155.8 s and
342.2 s. At the default threshold a clean log alarms about once an
hour (7 alarms in 9.9 h of clean simulated logs), so one isolated alarm
means little and a long train of them on the same column is the sign to
look for. `--out` writes the NIS, the track-frame innovations and the
alarm flag per step. The noise figures default to the parts the
simulator models (BMI088 gyro, BMM150 magnetometer) and the assumed GNSS
and wheel speed values; `spoofdet detect --help` lists them. Exit status
is 0 with no alarms, 1 with alarms and 2 for a log it cannot use.

The rows follow the wheel speed and gyro, which need a value on every
row. A GNSS receiver or magnetometer that reports less often leaves its
cells empty on the rows in between, and the filter updates on whatever
is there, so a 1 Hz receiver goes in without resampling; `spoofdet
simulate --gnss-hz 1` writes such a log. The start window then grows to
10 fix intervals. At the same CUSUM threshold, 1 Hz fixes give fewer
false alarms (0.61/h against 0.97/h at 10 Hz) and slower detection: the
0.1 m/s sideways drag is found on 0.96 of runs after a median 44 s,
against 0.98 after 17 s at 10 Hz (`experiments/gnss_rate.py`, 100
seeds). `--threshold 9.75` brings 1 Hz back to about one false alarm
an hour but only cuts that delay to 41 s
(`experiments/gnss_rate_threshold.py`). A smaller CUSUM drift on the
position columns does more: at drift 0.25 with threshold 13.5, still
about one false alarm an hour, 1 Hz finds the 0.05 m/s drag on 0.94 of
runs after 73 s, against 0.66 after 152 s at drift 0.5
(`experiments/drift_1hz.py`); `--position-drift 0.25 --threshold 13.5`
sets that up. At 10 Hz the same drift needs threshold 18.25 and finds
the 0.05 m/s drag on 0.98 of runs after 26 s, against 0.71 after 58 s
with the defaults (`experiments/drift_10hz.py`), and at 5 Hz it needs
17.0 and finds it on 0.97 of runs after 31 s, against 0.72 after 55 s
(`experiments/drift_5hz.py`). The numbers above all
come from simulated logs with white GNSS noise. With GNSS error that
wanders over a minute, as a real receiver's does, the same defaults
alarm hundreds of times an hour on clean logs
(`experiments/gnss_correlated.py`, HOW_IT_WORKS.md).
`--gnss-corr-std` and `--gnss-corr-time-s` model that error as two more
filter states, which brings the clean rate back to about 1.4 an hour
when the correlation time is right, but then a slow drag hides in the
modelled wander and is found little more often than chance
(`experiments/gnss_error_states.py`). It hides in the estimated
hard-iron offset of the magnetometer: with the offset taken as known
(`--hard-iron-std-ut 0`), position drift 0.25 and threshold 18.75 find
0.97 of 0.05 m/s drags at 0.67 clean alarms an hour, but an offset
that is 0.5 uT off then gives 19 an hour (`experiments/drag_hiding.py`).
Holding the offset once learned (`--hard-iron-hold-s`) keeps it from
taking the drag but does not bring the drag back: 0.42 of 0.1 m/s
drags at best, and 0.05 m/s stays near chance
(`experiments/hard_iron_hold_gm.py`).

The filter also takes the wheel speed as exact apart from white noise.
A wheel radius 1 % off makes every simulated clean log alarm, about
300 times an hour, all on the along-track column, because to the filter
it looks like a slow drag along the track; 2 % gives about 1400 an
hour, and a 2 s slip of 20 % once a minute about 440
(`experiments/wheel_slip.py`).
`spoofdet simulate --wheel-scale-error` and `--slip-per-min` write such
logs. `spoofdet detect --wheel-scale-std 0.05` estimates the scale as
one more filter state, which takes radius errors up to 5 % back to 0.7
clean alarms an hour and still finds 0.1 m/s along-track drags that
start after the filter has settled; 0.05 m/s drops from all runs to
0.80 (`experiments/wheel_scale_state.py`). An along drag that is there
from power-on, on a vehicle at a steady speed, can hide in the learned
scale, so the option is off by default.
