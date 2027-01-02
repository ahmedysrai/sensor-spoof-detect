# sensor-spoof-detect

Checks a ground robot's or small drone's logged GNSS fixes against its wheel
speed, gyro and magnetometer, and reports the stretches where they disagree
the way they do when the fixes are spoofed. The sensors are fused in an
extended Kalman filter and a CUSUM adds up the filter's innovations, so a pull
of 10 cm/s that never makes a single fix look wrong still builds up to an
alarm. There is also a check of 2D LiDAR scans against a known map.

The project is simulation based. The slow-drag results below assume white GNSS
noise, and they mostly go away when the GNSS error wanders over a minute as a
real receiver's does; see "Where it fails".

![Fraction of runs alarmed against time after onset](figures/detection_by_time.png)

## Check a log

```sh
pip install -e .
spoofdet simulate log.csv --attack drag-across --size 0.1   # 10 min, 10 Hz
spoofdet detect log.csv --out steps.csv                     # about 2 s
```

```
log.csv: 6000 samples, 599.9 s, GNSS 10 Hz, wheel speed, gyro, magnetometer; threshold 18.25
alarms 77.8 s to 133.8 s: 9 (across 9)
alarms 185.8 s to 319.9 s: 48 (along 1, across 47)
alarms 374.0 s to 597.0 s: 86 (across 86)
```

The pull starts at 60 s, and the same seed without the attack gives no alarms.
A clean log gets about one false alarm an hour, so look for a long train on one
column and don't read much into a single alarm.

The log is a CSV with a header and one row per sample:

| column | content |
|---|---|
| `t_s` | time in s |
| `east_m`, `north_m` | GNSS fix in a local ENU frame |
| `speed_mps` | wheel speed, needed on every row |
| `yaw_rate_radps` | gyro, counterclockwise positive, needed on every row |
| `mag_fwd_ut`, `mag_left_ut` | horizontal magnetometer in the body frame, optional |

Other columns, blank lines and lines starting with `#` are ignored. Leave the
GNSS and magnetometer cells empty on rows without a new reading, so a 1 Hz
receiver goes in without resampling. The log may start before the receiver has a
fix or with the vehicle parked: the filter gets its heading from the first 5 to
10 s of driving with fixes, and checks nothing before that. Missing rows are
bridged up to 10 s at a time; split the log at a longer gap. `--out` writes the
NIS, the innovations and the alarm flag per step. The exit status is 0 with no
alarms, 1 with alarms and 2 for a log it cannot use.

The noise defaults are the Bosch BMI088 gyro and BMM150 magnetometer
datasheet figures, plus assumed values for GNSS (1.5 m per axis) and wheel
speed (0.05 m/s). Set them to your own sensors. The options most likely to
matter:

- `--gnss-corr-std` and `--gnss-corr-time-s` model GNSS error that wanders.
  Without them such a log alarms hundreds of times an hour.
- `--threshold` defaults to a value for the log's GNSS rate, 13.5 at 1 Hz to
  18.25 at 10 Hz, set for the default drifts with the other sensors at 10 Hz.
  Raise it for fewer false alarms.
- `--accel-std` (2.0 m/s^2) should be near the hardest braking of the
  vehicle. Set to 0.2, every stop raises alarms on the speed column.
- `--declination-deg` is the angle from the log's north axis to magnetic north,
  east positive, from a field model such as the WMM. It defaults to 0, and
  each degree it is off costs false alarms: 1 deg gives 10 an hour, 5 deg
  about 120 (`python experiments/declination.py`).
- `--fixed-step` is for loggers that stamp evenly sampled data late or
  roughly. By default uneven stamps are taken as the true sample times; if
  they are not, 20 ms of error at 10 Hz gives 56 false alarms an hour.
- `--wheel-scale-std 0` takes the wheel radius as exact. By default a radius
  up to about 5 % off is learned, at some cost against slow pulls along the
  track; see "Where it fails".

## Results

`spoofdet detect` with its defaults on simulated logs with white GNSS noise:
false alarms on 82 h of clean logs, then the fraction of 100 attacked runs
found and the median delay (`python experiments/detect_options.py`, about
24 min on 4 cores):

| GNSS | false alarms/h | 0.05 m/s sideways | 0.1 m/s sideways | 0.05 m/s along | 5 m jump |
|---|---|---|---|---|---|
| 10 Hz | 1.10 | 0.98, 26 s | 1.00, 13 s | 1.00, 24 s | 1.00, 0.6 s |
| 5 Hz | 1.02 | 0.97, 31 s | 1.00, 17 s | 0.98, 32 s | 1.00, 1.0 s |
| 2 Hz | 1.00 | 0.95, 51 s | 1.00, 26 s | 0.96, 48 s | 1.00, 2.5 s |
| 1 Hz | 0.95 | 0.95, 75 s | 1.00, 35 s | 0.97, 69 s | 1.00, 5.0 s |

Other detectors against a CUSUM with the usual drift of 0.5 sd, all on the
filter without the learned wheel scale, GNSS at 10 Hz, every threshold set to
about one false alarm an hour:

| attack on the fixes | chi-square gate on each step | CUSUM | clean Gaussian, 30 s | CUSUM or Gaussian |
|---|---|---|---|---|
| 0.02 m/s sideways | 0.15, 235 s | 0.25, 337 s | 0.51, 142 s | 0.37, 201 s |
| 0.05 m/s sideways | 0.20, 252 s | 0.74, 59 s | 0.97, 32 s | 0.93, 34 s |
| 0.1 m/s sideways | 0.37, 321 s | 0.99, 18 s | 1.00, 20 s | 1.00, 18 s |
| 0.1 m/s along the track | 1.00, 82 s | 1.00, 14 s | 1.00, 18 s | 1.00, 14 s |
| 5 m jump | 0.83, 1.0 s | 1.00, 0.3 s | 1.00, 2.8 s | 1.00, 0.4 s |

False alarms alone reach 0.14 of runs in that time, so the gate is close to
useless on slow sideways pulls. The clean Gaussian is fitted to 30 s windows
of innovations from clean runs only. It beats the 0.5 sd CUSUM on slow drags,
and the smaller position drift in `spoofdet detect` makes up most of that; the
Gaussian is in `learned.py`. `python experiments/detector_table.py` prints
this table and draws the figure (needs `pip install -e ".[plot]"`, about 6 min
on 4 cores).

For LiDAR, `lidar.py` fits a pose correction and a common range shift to each
scan. A 1 cm range shift is found after a median 2 s, and a fake object 2 deg
wide at 4 m after 0.2 s (`python experiments/lidar_alarms.py`, about 8 min on
4 cores). These are library functions: the `spoofdet` command does not read
scans.

## Where it fails

- With 2 m of GNSS error correlated over a minute and the filter told so,
  only 0.23 of 0.05 m/s drags and 0.33 of 0.1 m/s drags are found, against
  about 0.16 from false alarms alone. The filter turns its heading onto the
  spoofed track and calls the difference magnetometer offset. Jumps are still
  found at once.
- An along-track drag that is there from power-on, on a vehicle at a steady
  speed, can hide in the learned wheel scale. `--wheel-scale-std 0` closes
  that gap if the radius is known to well under 1 %.
- Wheel slip is not handled. A 2 s slip of 20 % once a minute alarms about 150
  times an hour.
- The LiDAR check assumes an exact map and an empty room. A real box that the
  map lacks looks the same as a fake object.
- Fixes that come in while the vehicle is still parked at the start are not
  checked, so a pull that is over by the pull-away goes unseen.
- Missing rows let a slow pull hide. With a 3 s gap twice a minute, 0.05 m/s
  sideways is found on 0.80 of runs at 10 Hz and 0.63 at 1 Hz. Single lost
  rows change nothing (`python experiments/missing_rows.py`).
- The simulated vehicle is planar and never slides sideways. The results above
  are for drives without a stop; with a 10 s stop once a minute the 10 Hz and
  1 Hz numbers stay about the same (`python experiments/stop_and_go.py`).

HOW_IT_WORKS.md has the filters, the detectors, what the simulation assumes
and the script behind every number, with run times.

## Layout

```
src/spoofdet/   simulator, attacks, filters, detectors, LiDAR check, CLI
experiments/    one script per result
tests/          pytest, about 20 s (pip install -e ".[dev]")
NOTES.md        dated log of what was tried, including what didn't work
```

MIT licence.
