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
log.csv: 6000 samples, 599.9 s, GNSS 10 Hz, wheel speed, gyro, magnetometer
alarms 8.8 s to 8.8 s: 1 (across 1)
alarms 84.0 s to 162.7 s: 8 (across 5, speed 1, heading 2)
alarms 202.0 s to 305.9 s: 52 (across 51, heading 1)
alarms 342.2 s to 342.2 s: 1 (speed 1)
alarms 399.5 s to 597.9 s: 104 (across 104)
```

The pull starts at 60 s. The alarms at 8.8 s and 342.2 s are false: the same
seed without the attack has them too. A clean log gets about one false alarm
an hour, so look for a long train on one column and don't read much into a
single alarm.

The log is a CSV with a header and one row per sample at a fixed rate:

| column | content |
|---|---|
| `t_s` | time in s |
| `east_m`, `north_m` | GNSS fix in a local ENU frame |
| `speed_mps` | wheel speed, needed on every row |
| `yaw_rate_radps` | gyro, counterclockwise positive, needed on every row |
| `mag_fwd_ut`, `mag_left_ut` | horizontal magnetometer in the body frame, optional |

Leave the GNSS and magnetometer cells empty on rows without a new reading, so
a 1 Hz receiver goes in without resampling. `--out` writes the NIS, the
innovations and the alarm flag per step. The exit status is 0 with no alarms,
1 with alarms and 2 for a log it cannot use.

The noise defaults are the Bosch BMI088 gyro and BMM150 magnetometer
datasheet figures, plus assumed values for GNSS (1.5 m per axis) and wheel
speed (0.05 m/s). Set them to your own sensors. The options most likely to
matter:

- `--gnss-corr-std` and `--gnss-corr-time-s` model GNSS error that wanders.
  Without them such a log alarms hundreds of times an hour.
- `--wheel-scale-std 0.05` learns a wrong wheel radius. Without it a radius
  1 % off alarms about 300 times an hour.
- `--position-drift 0.25 --threshold 18.25` finds slower drags at 10 Hz GNSS
  with the same false alarm rate. The threshold is 17.0 at 5 Hz and 13.5 at
  1 Hz.

## Results

Fraction of 100 simulated runs found and the median delay, every detector set
to about one false alarm an hour, GNSS at 10 Hz with white noise:

| attack on the fixes | chi-square gate on each step | CUSUM | clean Gaussian, 30 s | CUSUM or Gaussian |
|---|---|---|---|---|
| 0.02 m/s sideways | 0.15, 235 s | 0.25, 337 s | 0.51, 142 s | 0.37, 201 s |
| 0.05 m/s sideways | 0.20, 252 s | 0.74, 59 s | 0.97, 32 s | 0.93, 34 s |
| 0.1 m/s sideways | 0.37, 321 s | 0.99, 18 s | 1.00, 20 s | 1.00, 18 s |
| 0.1 m/s along the track | 1.00, 82 s | 1.00, 14 s | 1.00, 18 s | 1.00, 14 s |
| 5 m jump | 0.83, 1.0 s | 1.00, 0.3 s | 1.00, 2.8 s | 1.00, 0.4 s |

False alarms alone reach 0.14 of runs in that time, so the gate is close to
useless on slow sideways pulls. The clean Gaussian is fitted to 30 s windows
of innovations from clean runs only. `spoofdet detect` runs the CUSUM; the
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
  only 0.25 of 0.05 m/s drags and 0.32 of 0.1 m/s drags are found, against
  about 0.19 from false alarms alone. The filter turns its heading onto the
  spoofed track and calls the difference magnetometer offset. Jumps are still
  found at once.
- An along-track drag that is there from power-on, on a vehicle at a steady
  speed, can hide in the learned wheel scale. That is why the option is off by
  default.
- Wheel slip is not handled. A 2 s slip of 20 % once a minute alarms about 440
  times an hour.
- The LiDAR check assumes an exact map and an empty room. A real box that the
  map lacks looks the same as a fake object.
- The simulated vehicle is planar, never stops and never slides sideways.

HOW_IT_WORKS.md has the filters, the detectors, what the simulation assumes
and the script behind every number, with run times.

## Layout

```
src/spoofdet/   simulator, attacks, filters, detectors, LiDAR check, CLI
experiments/    one script per result
tests/          pytest, about 15 s (pip install -e ".[dev]")
NOTES.md        dated log of what was tried, including what didn't work
```

MIT licence.
