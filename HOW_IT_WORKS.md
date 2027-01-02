# How it works

A ground robot or small drone usually trusts its GNSS position. Someone
who can make the receiver report false but plausible positions can pull
the vehicle off its route without any single fix looking wrong. The
vehicle also carries sensors the spoofer does not control (wheel
odometry, a gyro, a magnetometer), so this project fuses them with the
fixes in a Kalman filter and watches the innovations for a disagreement
that should not be there.

The project is simulation based. The attacks change the position values
a receiver reports; the RF side of spoofing is out of scope, and there is
no code that generates spoofing signals. NOTES.md is the dated log behind
every number here.

## From sensors to an alarm

1. `sim.simulate_trajectory`: a planar vehicle in ENU at 10 Hz, white
   acceleration noise on a constant-velocity model, starting at
   (2.0, 0.5) m/s.
2. `sim.gnss_fixes`, `sim.wheel_speed`, `sim.gyro_yaw_rate` and
   `sim.magnetometer` turn the true track into sensor readings.
3. `attacks.jump`, `drag_off`, `drag_across_track` and `drag_along_track`
   change the fixes from t = 60 s on.
4. `kf.run_gnss_odo_gyro_filter` fuses everything and returns the state
   track, the NIS per step and the innovations in the track frame.
5. `cusum.cusum` runs a two-sided CUSUM on each innovation column and
   gives the alarms.

`spoofdet detect` does steps 4 and 5 on a CSV log, and `spoofdet simulate`
writes such a log from steps 1 to 3. LiDAR scans have their own check in
`lidar.py`, outside the filter and the command.

## The filter

The state is position, heading $\psi$ (counterclockwise from east) and
speed, with the gyro rate $\omega$ as the input of the prediction and $b$
its zero-rate offset:

$$
e_k = e_{k-1} + s\,\Delta t \cos\psi, \quad
n_k = n_{k-1} + s\,\Delta t \sin\psi, \quad
\psi_k = \psi_{k-1} + (\omega_k - b)\,\Delta t
$$

Gyro noise is process noise on $\psi$ and along-track acceleration is
process noise on $s$. The vehicle moves along its heading with no
sideslip, which is what lets the gyro hold the direction of travel
against the fixes. GNSS position, wheel speed and magnetometer heading are
the measurement rows. A row with no new reading is skipped, so a 1 Hz
receiver works with 10 Hz wheels and gyro. The step $\Delta t$ comes from
the time stamps of each row; "Uneven time stamps" has what that costs.

Two simpler filters came first and stay in `kf.py` as baselines. With GNSS
alone and a constant-velocity model, a drag-off looks like a slightly
different velocity: the velocity state absorbs it and the innovations stay
white. Adding wheel speed catches a pull along the track, but a pull
sideways only changes the implied speed in second order. Holding the
heading takes the gyro.

The filter needs a heading to start from. A straight-line fit to the first
2 s of fixes failed on one seed in 200, and a longer one would be biased by
the turns inside it. `fit_start_heading` therefore dead-reckons the
5 s after the first fix (10 s or more when GNSS is slower than 5 Hz) from
wheel speed and gyro and solves for the final position and heading. If the
vehicle is parked at that fix the window opens where it moves off, which is
the first 1 s over which the wheel speed averages more than 5 sd of its
noise. If that window covers too little ground (heading sd over 0.2 rad) it
moves on, 1 s at a time, to the first place that gives a heading. With
$c = \cos\psi$ and $s = \sin\psi$ every fix is linear in $(e, n, c, s)$, so it is one
least-squares solve and the turns cost nothing.

A sensor error that the filter does not know about leans the innovations
the way an attack does, so the larger ones are states of their own:

| state | model | if left out |
|---|---|---|
| gyro zero-rate offset | random walk, 1 deg/s prior | 32462 false alarms/h at 1 deg/s |
| magnetometer hard iron, forward and left | constant, 2 uT prior | 6065/h at 2 uT |
| wheel speed scale | constant, 0.05 prior | 1411/h at a radius 2 % off |
| slow GNSS error, east and north | Gauss-Markov, off by default | 756/h at 2 m over 60 s |

The start fit uses the raw readings, so its errors are tied to the gyro
offset, the wheel scale and the GNSS error, and the start covariance
carries those correlations. Each state also gives an attacker somewhere to
hide, and most of the results below come down to that trade.

The filter returns its position innovations rotated into the track frame
(along and across the predicted heading, left positive), plus the speed
and heading innovations, each divided by its sd from $S$. When the filter
matches the data they are close to white $N(0, 1)$: before an attack the
across column had mean 0.00, sd 1.00 and lag-1 autocorrelation 0.002 over
40 seeds.

## The detectors

The baseline is a chi-square gate on each step's NIS,
$\nu^T S^{-1} \nu$. A slow drag keeps every innovation small. One sd of
lean on one of three dimensions raises the mean NIS from 3 to only about
4, which the gate cannot tell from noise.

CUSUM adds the lean up. For each column $y$, with drift $d$ and threshold
$h$,

$$
g_k = \max(0,\ g_{k-1} + y_k - d),
$$

the same for $-y$, alarm when either passes $h$, then restart from zero
so a persistent attack keeps alarming. The usual drift for a shift of one
sd is 0.5, and most experiments use it with a threshold of 10.5, which
gave 0.83 alarms an hour on 111 h of white noise in three columns. The
columns are treated as independent and their correlation in $S$ is
ignored.

`learned.py` has two detectors on 30 s windows of the innovations. A
logistic regression trained on clean and dragged runs lost to the CUSUM on
every attack, the ones it was trained on included. A Gaussian fitted to
the window means of clean runs only does better: it scores a window by its
squared Mahalanobis distance from the clean mean, never sees an attack and
treats left and right alike.

Detectors are only compared at the same false alarm rate, about one an
hour, with thresholds set on clean runs that are not used for testing. 100
calibration runs were too few for that: a Gaussian on 60 s windows set to
0.79/h on them gave 2.60/h on test runs, and 0.77/h once it was set on 500
(`calibration_size.py`).

## What is simulated, and where it flatters the method

Everything is simulated, and in several places the generator is kinder
than a real vehicle would be.

- GNSS noise is white, 1.5 m per axis, independent every 0.1 s, unless a
  result says otherwise. The u-blox NEO-M8 data sheet (UBX-15031086 R14,
  table 1) gives 2.5 m CEP, which is 2.12 m per axis. Real GNSS error is
  correlated over seconds to minutes (multipath, the atmosphere), and
  correlated error looks much more like a slow drag than white noise
  does. This assumption flatters the detector most, by a wide margin; see
  "GNSS error that wanders".
- The filter is told the exact noise model the generator used, for every
  sensor, apart from the deliberate mismatches below.
- The trajectory is a random walk in velocity from (2.0, 0.5) m/s. Over
  100 runs of 600 s the speed has a median of 2.3 m/s, 0.9 to 4.3 m/s from
  the 5th to the 95th percentile, and the vehicle is within 45 deg of its
  first direction 82 % of the time. It always moves the way it points, so
  there is no reversing, and a walk that passes close to zero speed swings
  round faster than a vehicle could: one run in ten turns faster than
  1.2 rad/s somewhere. It is planar and level, and never slips sideways.
  With `--parked-s` it stands still first and pulls away at 0.5 m/s^2
  (assumed), and with `--stops-per-min` it stops at random times on the
  way, 10 s each (assumed).
- Wheel speed has white noise of 0.05 m/s (assumed) and no slip or
  wheel-radius scale error, except under "Wheel radius and slip".
- Gyro noise is the Bosch BMI088 noise density, 0.014 deg/s/sqrt(Hz)
  (datasheet BST-BMI088-DS000-19 rev. 1.9, table 5), which is 5.5e-4
  rad/s per 0.1 s sample. The 1 deg/s zero-rate offset is the same
  table's typical value with offset cancellation off. In the data it is
  constant. The filter's walk on it, 1.1e-4 rad/s per sqrt(s), is my
  assumption from the table's +-0.015 deg/s per K and 10 K of warming in
  10 minutes; nothing has measured it.
- The magnetometer noise is the Bosch BMM150 regular preset, 0.6 uT rms
  per axis at 10 Hz (datasheet BST-BMM150-DS001-05 rev. 1.4, page 8).
  The horizontal field of 25 uT is assumed (it is site dependent), the
  field points north with no declination except under "Declination", and
  there is no tilt, no soft iron and no disturbance from motors or
  currents. Hard iron appears only in the cases that test it.
- LiDAR scans follow the RPLIDAR A1M8 range limits with an assumed noise of
  1 % of range, independent per beam, in a closed 20 x 15 m room whose map
  is exact.
- The attacker starts at 60 s, once the filter has settled.

## Results

Results are the fraction of runs with an alarm after the onset and the
median delay to the first one. Runs are 600 s with the attack from 60 s,
100 seeds, unless said otherwise. At one false alarm an hour about 0.14 of
runs alarm in that time with no attack at all, so a fraction near that
means the attack was not seen. Clean rates come from 16.5 h (a handful of
alarms, so only the order of magnitude) or from 83 h where the thresholds
were set on 500 runs. NOTES.md has the full tables.

### What each sensor adds

The first comparisons use 200 runs of 120 s with the attack from 60 s.
With a gate at 0.01 false alarms per step, GNSS alone sees a 15 m jump on
0.86 of steps in the first 2 s, but a 1 m/s drag-off on 0.011, after
pulling the track 60 m away (`crude_gnss_gate.py`). Wheel speed raises a
1 m/s drag along the track to 0.94 of steps. Sideways it is 0.33, and 0.93
with the gyro (`odo_cross_check.py`). At 0.2 m/s sideways the gate needs a
median 38 s and finds 0.54 of runs within a minute; the CUSUM finds all of
them after 8.0 s, when the fixes are 1.6 m off (`cusum_vs_gate.py`).

Slower sideways drags are the hard case. This is the same CUSUM (0.5 and
10.5) as the filter goes from ideal sensors to ones with offsets:

| filter and data | clean alarms/h | 0.02 m/s | 0.05 m/s | 0.1 m/s |
|---|---|---|---|---|
| gyro with no offset | 0.5 | 0.21, 90 s | 0.84, 35 s | 1.00, 16 s |
| 1 deg/s gyro offset, estimated | 0.4 | 0.06, 62 s | 0.11, 105 s | 0.22, 191 s |
| + calibrated magnetometer | 0.7 | 0.97, 79 s | 1.00, 25 s | 1.00, 13 s |
| + 2 uT hard iron, estimated | 0.5 | 0.25, 337 s | 0.74, 59 s | 0.99, 18 s |

(`slow_drag.py`, `gyro_offset.py`, `magnetometer.py`, `hard_iron.py`.) The
gyro measures turns and not heading, so the fixes rotate the filter's
heading onto the spoofed track, which runs at a constant angle
$\arctan(\text{rate} / \text{speed})$ to the true one. After about a
minute the lean is a tenth of what it was. A free gyro offset makes that
turn cheaper still. A magnetometer that can be trusted stops it, and an
unknown hard-iron offset lets it back in: under a 0.05 m/s drag the
forward offset estimate ends 0.41 uT low (`hard_iron_hold.py`).

I tried three ways around the hard-iron cost. Raising the magnetometer sd
to cover the offset leaves 769 false alarms an hour, because the error is
constant and not noise. A tighter prior changes nothing by the time the
attack starts, since the turns have already taught the filter the offset
(`hard_iron_prior.py`). Holding the estimate from 60 s on stops the drag
from moving it, but the held value is off by about 0.17 uT and the CUSUM
adds that up to 36.7 false alarms an hour (`hard_iron_hold.py`). The
offset stays free by default; `--hard-iron-hold-s` holds it.

### The detectors side by side

All on the filter with the gyro offset and hard-iron states, every
threshold set on 500 clean runs to 0.99 alarms an hour
(`detector_table.py`). The last column alarms when either the CUSUM or the
30 s Gaussian does, with half the budget each.

| attack | gate | CUSUM | Gaussian 30 s | Gaussian 60 s | either, half each |
|---|---|---|---|---|---|
| none, alarms per hour | 0.97 | 1.00 | 0.88 | 0.77 | 0.88 |
| 0.02 m/s left | 0.15, 235 s | 0.25, 337 s | 0.51, 142 s | 0.54, 91 s | 0.37, 201 s |
| 0.05 m/s left | 0.20, 252 s | 0.74, 59 s | 0.97, 32 s | 0.99, 40 s | 0.93, 34 s |
| 0.1 m/s left | 0.37, 321 s | 0.99, 18 s | 1.00, 20 s | 1.00, 25 s | 1.00, 18 s |
| 0.05 m/s right | 0.19, 206 s | 0.72, 58 s | 0.99, 32 s | 0.99, 42 s | 0.97, 35 s |
| 0.1 m/s along | 1.00, 82 s | 1.00, 14 s | 1.00, 18 s | 1.00, 22 s | 1.00, 14 s |
| 5 m jump | 0.83, 1.0 s | 1.00, 0.3 s | 1.00, 2.8 s | 1.00, 4.9 s | 1.00, 0.4 s |

The gate finds the slowest sideways drags no more often than its false
alarms would. It also misses the 5 m jump on 17 runs in 100, because a 5 m
step against 1.5 m GNSS noise is not always past a threshold set for one
alarm an hour.

![Fraction of runs alarmed against time after onset](figures/detection_by_time.png)

The Gaussian beats this CUSUM on slow drags and is slower on sudden
attacks. My reading is that a drift of 0.5 sd throws away any smaller
lean, which is what a drag half absorbed by the offset states leaves. A
window mean has no such floor and pays with the window's delay.

### Drift and GNSS rate

That suggests a smaller drift on the along and across columns. Each drift
gets its own threshold, set to the same clean rate on 500 runs
(`drift_10hz.py`, `drift_5hz.py`, `drift_1hz.py`). For the 0.05 m/s
sideways drag:

| GNSS | drift 0.5, threshold | found | drift 0.25, threshold | found |
|---|---|---|---|---|
| 10 Hz | 10.5 | 0.71, 58 s | 18.25 | 0.98, 26 s |
| 5 Hz | 10.25 | 0.72, 55 s | 17.0 | 0.97, 31 s |
| 1 Hz | 9.75 | 0.66, 152 s | 13.5 | 0.94, 73 s |

A 5 m jump takes up to 1 s longer, since the threshold is higher. Slower
GNSS is slower to detect with because there are fewer fixes to add up;
lowering the threshold at 1 Hz buys back only 3 s of the 27 s that a
0.1 m/s drag loses against 10 Hz (`gnss_rate_threshold.py`).

### Stops

The simulated drives above never stop. With a 10 s stop about once a
minute, a filter told the 0.2 m/s^2 of acceleration noise the drives are
made with alarms hundreds of times an hour, nearly all on the speed
column. Alarms an hour on that column (`stop_and_go.py`, 6.6 h per cell,
GNSS at 10 Hz):

| braking | acceleration sd 0.2 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|
| 0.5 m/s^2 | 362 | 70 | 0.0 | 0.0 |
| 1 m/s^2 | 425 | 125 | 10.4 | 0.0 |
| 3 m/s^2 | 402 | 156 | 53 | 0.3 |

Braking holds one acceleration for seconds, so the predicted speed stays
behind the wheels in the same direction all the way down and the CUSUM adds
that up. An sd near the braking itself lets the speed state follow. It costs
nothing measurable against GNSS attacks, because the wheels then correct the
speed on every row and the drag shows on the position columns. With 2.0 and
stops at 1 m/s^2 there are 0.97 and 1.01 alarms an hour at 10 and 1 Hz, and
0.05 m/s sideways is found on 1.00 and 0.99 of runs. Standing still by
itself raises no alarms: the gyro and magnetometer keep the heading.

### Uneven time stamps

A logger's stamps are never quite even, and the log does not say why. Either
the samples were taken early or late, or they were even and the stamps are
off. The two need opposite treatment (`uneven_steps.py`, 33 h of clean logs
per row, 10 Hz, each sample or stamp off by up to the given time):

| what is off | filter step | 5 ms, alarms/h | 20 ms, alarms/h |
|---|---|---|---|
| the samples | from the stamps | 1.03 | 1.00 |
| the samples | mean step | 3.63 | 40.6 |
| the stamps | from the stamps | 3.96 | 55.9 |

The gyro makes the difference. A wrong step turns the heading by the yaw rate
times the error, which at 0.1 rad/s and 20 ms is 2 mrad, against 0.055 mrad
of gyro noise. With the mean step (`--fixed-step`) noisy stamps on even
samples have no effect at all. Even logs give 1.09, and 0.05 m/s sideways is
found on 0.97 or 0.98 of runs in every row. `detect` goes by the stamps
unless told otherwise. A step under half the median is refused as a wrong or
doubled stamp, and one over 1.5 times the median is a gap.

### Missing rows

`detect` puts the rows of a gap back with evenly spaced times and no fix,
speed or magnetometer reading, so the filter only predicts through them. The
yaw rate has to come from somewhere: it is a straight line between the
readings on either side. How wrong that is depends on how the vehicle steers,
so it is measured on the log itself, by drawing the same line across every
stretch of that length that has its rows and taking the rms of the turn it
misses. That goes in as process noise on the heading. The acceleration sd is
raised by $\sqrt{m}$ over $m$ rows, which allows for braking all the way
through the gap.

Without the extra noise, 1 s gaps twice a minute give about 340 heading and 70
across alarms an hour. With it (`missing_rows.py`, two gaps a minute, 33 h of
clean logs and 100 attacked ones per cell, delays in s):

| GNSS | gap | alarms/h | 0.05 m/s sideways | 0.05 m/s along | 5 m jump |
|---|---|---|---|---|---|
| 10 Hz | none | 1.09 | 0.98, 26 | 1.00, 24 | 1.00, 0.6 |
| 10 Hz | 0.1 s | 1.15 | 0.98, 26 | 1.00, 25 | 1.00, 0.6 |
| 10 Hz | 1 s | 1.06 | 0.98, 27 | 0.90, 35 | 1.00, 0.6 |
| 10 Hz | 3 s | 1.03 | 0.80, 38 | 0.84, 38 | 0.92, 0.6 |
| 1 Hz | none | 1.22 | 0.95, 75 | 0.97, 69 | 1.00, 5.0 |
| 1 Hz | 0.1 s | 1.28 | 0.95, 76 | 0.97, 70 | 1.00, 5.0 |
| 1 Hz | 1 s | 0.61 | 0.89, 75 | 0.63, 102 | 0.97, 6.0 |
| 1 Hz | 3 s | 0.43 | 0.63, 122 | 0.49, 142 | 0.74, 5.0 |

A lost row costs nothing. A longer gap costs detection, probably because
after it the filter takes the vehicle's place from the fixes again, and
whatever the pull had built up by then goes with it. Gaps over 10 s are
refused.

### What detect runs by default

Position drift 0.25, speed 0.5 and heading 1.0, with the gyro offset,
hard-iron and wheel scale states on and an acceleration sd of 2.0 m/s^2.
The heading drift is higher because it halves the alarms after a real
change of the magnetometer offset and costs nothing on the drags
(`hard_iron_hold_gm.py`). It would cost sensitivity to an attack on the
magnetometer itself, which is not simulated. The threshold is 13.5, 17.0
or 18.25 at 1, 5 or 10 Hz GNSS and a straight line in the log of the rate
in between.

Those thresholds were set without the scale state, with a heading drift
of 0.5 and an acceleration sd of 0.2, so `detect_options.py` checks the
combination without tuning anything. Its main table is in the README: 0.95
to 1.10 false alarms an hour from 1 to 10 Hz, 2 Hz included, where the
threshold is interpolated. Other clean logs at 10 Hz, 16.5 h each:

| clean log | alarms/h |
|---|---|
| wheel radius +2 %, -5 % | 1.21, 1.15 |
| 2 uT hard-iron offset | 1.21 |
| no magnetometer | 0.61 |
| slip 20 %, 2 s once a minute | 151 |
| 2.06 m GNSS wander (60 s), modelled | 1.15 |
| the same wander taken as white noise | 857 |

### GNSS error that wanders

`gnss_correlated.py` splits the data sheet's 2.12 m per axis into 0.5 m of
white noise and 2.06 m of first-order Gauss-Markov error. The split and
the correlation times are my assumptions; the data sheet gives neither. A
filter that takes the total as white alarms 1631, 756 and 92 times an hour
at 10, 60 and 300 s. A wander of 2 m over a minute is a drag of a few
cm/s, the size of attack the CUSUM is tuned to find.

With `--gnss-corr-std` and `--gnss-corr-time-s` the filter carries that
error as two states with the generator's own model
(`gnss_error_states.py`). At the right correlation time the clean rate
comes back to 1.4 to 1.5 an hour, and the slow drags go with it: 0.25 to
0.30 of the 0.05 m/s ones and 0.29 to 0.36 of the 0.1 m/s ones are found,
where 0.19 would alarm by chance. A jump is still found at once. A wrong
time fails both ways: 60 s in the filter on 10 s data gives 541 alarms an
hour, and on 300 s data it finds almost nothing.

The drag hides in the hard-iron estimate, not in the GNSS error states.
The filter turns its heading onto the spoofed track, and on a straight run
a forward offset makes the magnetometer read exactly that turned heading.
`drag_hiding.py` varies the prior on the offset, each row with its own
threshold for one alarm an hour:

| hard-iron prior | position drift | clean alarms/h | 0.05 m/s sideways | 0.1 m/s sideways |
|---|---|---|---|---|
| 2 uT | 0.5 | 1.03 | 0.20, 121 s | 0.27, 163 s |
| 2 uT | 0.1 | 0.97 | 0.32, 363 s | 0.54, 222 s |
| offset known | 0.25 | 0.67 | 0.97, 325 s | 1.00, 161 s |
| offset known | 0.1 | 0.97 | 1.00, 191 s | 1.00, 85 s |
| taken as known, 0.5 uT off | 0.25 | 18.6 | 0.32, 353 s | 0.90, 241 s |

So with a real receiver, catching slow drags is a question of how well the
compass is calibrated and how long that can be trusted, more than of the
GNSS error model. Holding a learned offset does not get there either: at
best 0.42 of the 0.1 m/s drags (`hard_iron_hold_gm.py`), because the gyro
offset and the GNSS error states then share the drag out between them.

### Wheel radius and slip

With the wheel radius taken as exact, 1 % of error gives 305 alarms an
hour and 2 % about 1400 (`wheel_slip.py`). The speed state follows the
wheels, which are far more precise than the fixes, so the prediction runs
ahead and every fix lands a little behind it. To the filter that is an
attacker dragging the fixes backwards.

The scale state learns the error $k$ from a speed row $h = (1 + k)\,s$.
With position drift 0.5 it gives 0.7 alarms an hour at every radius tried,
up to 5 % off, and finds 0.80 of the 0.05 m/s along drags against 1.00
without it (`wheel_scale_state.py`). The default drift of 0.25 wins that
back. The drag does go into $k$, but slowly, since $k$ is a constant with
60 s of clean driving behind it, and a scale error grows with speed while
a drag does not. Both of those can be missing: in a scratch run with the
0.1 m/s drag on from the first sample and the vehicle at an almost
constant speed, it was found on 2 runs of 20.

Slip has no such fix here. It shows on the speed column while it lasts and
then on the along column as the carried position is pulled back.

### Declination

The magnetometer gives the heading from magnetic north, and the fixes are
in a frame that has true or grid north. Until the filter is told the angle
between the two, its heading has two sources that disagree by that angle
all the time. Alarms an hour on clean logs (`declination.py`, 16.7 h per
row, 10 Hz):

| angle not accounted for | along | across | heading |
|---|---|---|---|
| none | 0.7 | 0.5 | 0.0 |
| 1 deg | 0.8 | 9.2 | 0.0 |
| 2 deg | 1.6 | 29.0 | 0.2 |
| 5 deg | 7.4 | 105.7 | 2.9 |
| 10 deg | 24.3 | 259.1 | 18.2 |

It looks like a sideways drag because it is the same disagreement: a
0.05 m/s drag at 2.3 m/s turns the track by 1.2 deg. The hard-iron states
cannot take it up for good, since an offset fixed to the vehicle gives a
heading error that changes as it turns and this one does not.
`--declination-deg` takes the angle off every reading. With it, a 20 deg
log is back to 0.6 and 0.7. A magnetometer mounted at an angle does the
same thing and goes in the same option.

### LiDAR scans against the map

`lidar.py` casts a 2D scan against a map of straight walls. Compared beam
by beam from the filter's pose, which is 0.11 m off, a scan hardly shows a
0.3 m range shift (`lidar_residuals.py`). `lidar.fit_scan` therefore fits
a pose correction and one common range shift to each scan. In a closed room
no pose change lengthens every beam, so the two separate, and the
corrected pose is within about 1 cm and 0.05 deg (`lidar_scan_fit.py`).

A fake object would pull that fit towards itself, so beams more than 10 sd
short of the map are left out, first from the start pose and then again
from the fitted one. Where the map has no wall in range, a return is
compared with the 12 m maximum. Each scan then gives two numbers, and
`lidar.scan_alarms` gives each its own alarm: the shift over its sd goes
through the CUSUM, and the count of short beams alarms when it is at least
2 on two scans in a row. An object is in the scan or it is not, so there
is nothing to add up.

Scans at 5 Hz, attacks from 300 s, 50 seeds, 5 minutes after the onset
(`lidar_alarms.py`). The shift thresholds are set to one false alarm an
hour on 16.4 h of other clean runs.

| attack | shift CUSUM | single-scan gate | short beams |
|---|---|---|---|
| shift 0.005 m | 1.00, 6.3 s | 0.60, 135 s | 0.00 |
| shift 0.01 m | 1.00, 2.0 s | 1.00, 31 s | 0.00 |
| shift 0.05 m | 1.00, 0.2 s | 1.00, 0.0 s | 0.00 |
| object, 20 deg wide at 1.5 m | 0.08 | 0.16 | 1.00, 0.2 s |
| object, 2 deg wide at 4 m | 0.10 | 0.10 | 1.00, 0.2 s |

About 0.08 of runs alarm in 5 minutes by chance, so the shift alarm says
nothing about an object, and which alarm fires names the attack. On 8.2 h
of clean test runs the CUSUM alarms 9 times and the short beams never.
Scans are used from 10 s. The filter starts up to about 2 m off, and from
that far real walls can look short and be reported as an object: 6 of 150
clean runs did that, all before 7.5 s.

## Limits and what comes next

- With wandering GNSS error and an uncertain compass, slow drags are found
  little more often than chance. This is the main limit for a real
  receiver, and the correlation time has to come from logs of the receiver
  in use.
- The hard-iron states rely on the turns in these runs (36 to 106 deg of
  heading change in 10 minutes on the seeds checked). A vehicle that
  drives straight leaves the offset and a heading error
  indistinguishable. A small random walk on the offset, so that it can
  follow a real change, is not tried.
- The gyro offset walk sets how much of a drag can hide in the gyro
  offset, and my value is a guess. A temperature input would let it be
  much smaller.
- An along drag that runs from power-on at a steady speed hides in the
  wheel scale, and wheel slip makes clean runs alarm. A check of the
  wheels against an accelerometer would help with slip; the simulator does
  not model one.
- Every threshold assumes that clean runs in the field look like these. A
  vehicle that reverses or slides needs its own, and the Gaussian
  would have to be refitted on its clean logs. The default thresholds also
  assume wheel speed and gyro at 10 Hz.
- The LiDAR check needs an exact map. A fixed range error or a map a few
  mm off would alarm the shift CUSUM the way a spoofed shift does, and a
  box or person that the map lacks looks the same as a fake object. The
  fitted pose is not fed back to the filter.
- Not tried: an attacker who ramps the rate up slowly, and an attack that
  starts long after the offsets have settled.

## Reproducing the numbers

```sh
pip install -e ".[dev,plot]"
pytest
python experiments/detector_table.py
```

Seeds are fixed, so each script prints the same table every time. The
first nine run on one core, the others use four. The date is the NOTES.md
entry with the full table.

| script in `experiments/` | run time | NOTES.md |
|---|---|---|
| `crude_gnss_gate.py` | 35 s | 2026-11-18 |
| `odo_cross_check.py` | 2.5 min | 2026-11-20 |
| `cusum_vs_gate.py` | 2.5 min | 2026-11-21 |
| `slow_drag.py` | 4 min | 2026-11-22 |
| `gyro_offset.py` | 12 min | 2026-11-23 |
| `magnetometer.py` | 10 min | 2026-11-24 |
| `hard_iron.py` | 14 min | 2026-11-26 |
| `hard_iron_prior.py` | 18 min | 2026-11-28 |
| `hard_iron_hold.py` | 16 min | 2026-11-29 |
| `learned_vs_cusum.py` | 4 min | 2026-11-30 |
| `clean_gaussian.py` | 4.5 min | 2026-12-01 |
| `either_alarm.py` | 4 min | 2026-12-02 |
| `calibration_size.py` | 8 min | 2026-12-03 |
| `detector_table.py` | 6 min | 2026-12-04 |
| `gnss_rate.py` | 4 min | 2026-12-05 |
| `gnss_rate_threshold.py` | 27 min | 2026-12-06 |
| `drift_1hz.py` | 8 min | 2026-12-07 |
| `drift_10hz.py` | 5 min | 2026-12-09 |
| `drift_5hz.py` | 8 min | 2026-12-10 |
| `gnss_correlated.py` | 6 min | 2026-12-11 |
| `gnss_error_states.py` | 10 min | 2026-12-12 |
| `drag_hiding.py` | 15 min | 2026-12-13 |
| `hard_iron_hold_gm.py` | 11 min | 2026-12-14 |
| `wheel_slip.py` | 3 min | 2026-12-16 |
| `wheel_scale_state.py` | 11 min | 2026-12-17 |
| `lidar_residuals.py` | 30 s | 2026-12-19 |
| `lidar_scan_fit.py` | 7 min | 2026-12-21 |
| `lidar_alarms.py` | 8 min | 2026-12-22 |
| `detect_options.py` | 24 min | 2026-12-30 |
| `parked_start.py` | 3 min | 2026-12-28 |
| `stop_and_go.py` | 9 min | 2026-12-30 |
| `uneven_steps.py` | 6 min | 2026-12-30 |
| `missing_rows.py` | 9 min | 2026-12-31 |
| `declination.py` | 2.5 min | 2027-01-02 |
