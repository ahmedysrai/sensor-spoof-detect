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
3. `attacks.jump`, `attacks.drag_off` and `attacks.drag_across_track`
   change the fixes from t = 60 s on.
4. `kf.run_gnss_odo_gyro_filter` fuses everything and returns the state
   track, the NIS per step and the innovations in the track frame.
5. `nis.nis_threshold` (per-step chi-square gate) and `cusum.cusum`
   (two-sided CUSUM per innovation column) turn those into alarms.
6. The scripts in `experiments/` run 100 or 200 seeds per case and print
   the fraction of runs found, the median delay to the first alarm and
   the false alarms per hour on clean runs.

## The filters

There are three, and each is kept as the baseline for the next.

The first is a constant-velocity Kalman filter on GNSS alone, state
$x = [e, n, v_e, v_n]$. It catches a 15 m jump but misses a drag-off
entirely: a position ramp looks like a slightly different velocity, the
velocity state absorbs it and the innovations stay white. With GNSS as
the only sensor nothing in the filter can disagree with the spoofed
track.

The second adds wheel speed $|v|$ as a third measurement row, linearised
at the prediction with $\partial |v| / \partial v = v / |v|$. The row is
only used once the heading is known, meaning the largest velocity sd is
under 0.2 of the predicted speed. Without that check the filter started
with an unknown heading, linearised the speed row along a wrong one and
raised the false alarm rate from 0.010 to 0.088 per step, nearly all of
it in the first 30 s.
Speed catches a pull along the track but says almost nothing about a pull
sideways, which only changes the implied speed in second order.

The third is a unicycle EKF, state $x = [e, n, \psi, s]$ with heading
$\psi$ counterclockwise from east, and the gyro as the input of the
prediction:

$$
e_k = e_{k-1} + s\,\Delta t \cos\psi, \quad
n_k = n_{k-1} + s\,\Delta t \sin\psi, \quad
\psi_k = \psi_{k-1} + (\omega_k - b)\,\Delta t
$$

Gyro noise is process noise on $\psi$ and along-track acceleration is
process noise on $s$. The vehicle moves along its heading with no
sideslip, which is what lets the gyro hold the direction of travel
against the fixes. GNSS position and wheel speed are linear measurement
rows.

This filter needs a heading to start from. A straight-line fit to the
first 2 s of fixes failed on one seed in 200 (fitted speed 0.41 m/s, too
low to give a heading), and a longer straight fit would be biased by the
turns inside it. So `fit_start_heading` dead-reckons the first 5 s from
wheel speed and gyro and solves for the final position and heading: with
$c = \cos\psi$ and $s = \sin\psi$ every fix is linear in $(e, n, c, s)$, so
it is one least-squares solve and the turns cost nothing.

Two optional parts sit on top. The gyro zero-rate offset $b$ can be a
fifth state with a random walk. Because the start fit dead-reckons with
the raw rates, an offset turns the fitted path and puts the start heading
off by about $b T / 2$ for a window of $T$ seconds, so the start
covariance carries that term and its correlation $-\sigma_b^2 T / 2$ with
$b$. And a magnetometer heading can be a fourth measurement row on
$\psi$, its innovation wrapped to $\pm\pi$.

The filter returns its position innovations rotated into the track frame
(along and across the predicted heading, left positive), plus the speed
and magnetometer innovations, each divided by its sd from $S$. When the
filter matches the data they are close to white $N(0, 1)$: before an
attack the across column had mean 0.00, sd 1.00 and lag-1
autocorrelation 0.002 over 40 seeds.

## The detectors

The NIS gate tests each step on its own:
$\nu^T S^{-1} \nu$ against the chi-square quantile for the measurement
dimension. A slow drag keeps every innovation small. One sd of lean on
one of three dimensions raises the mean NIS from 3 to only about 4, which
the gate cannot tell from noise.

CUSUM adds the lean up. For each column $y$, with drift $d$ and threshold
$h$,

$$
g_k = \max(0,\ g_{k-1} + y_k - d),
$$

the same for $-y$, alarm when either passes $h$, then restart from zero
so a persistent attack keeps alarming. I kept $d = 0.5$, the usual choice
for a shift of one sd. The threshold came from running the CUSUM on 111 h
of white $N(0, 1)$ samples in three columns: 10 gave 1.42 alarms an hour,
10.5 gave 0.83 and 11 gave 0.50. I kept 10.5, about one an hour. The NIS
gate it is compared with is set to the same budget, a per-step false
alarm probability of 1/36000. `spoofdet detect` uses other drifts, given in
"What detect runs by default" below. The CUSUM treats the columns as
independent and ignores their correlation in $S$.

## What is simulated, and where it flatters the method

Everything is simulated, and in several places the generator is kinder
than a real vehicle would be.

- GNSS noise is white, 1.5 m per axis, independent every 0.1 s, in every
  result except the sections from "Time-correlated GNSS error" to
  "Holding the offset" below. The u-blox NEO-M8 data sheet
  (UBX-15031086 R14, table 1) gives 2.5 m CEP, which is 2.12 m per axis.
  Real GNSS error is correlated over seconds to minutes (multipath, the
  atmosphere), and correlated error looks much more like a slow drag than
  white noise does. Those sections show this is the assumption that
  flatters the detector most, by a wide margin.
- The filter is told the exact noise model the generator used, for every
  sensor. There is no model mismatch, apart from the deliberate cases
  below.
- The trajectory is a smooth random walk in velocity at about 2 m/s. It
  never stops, never reverses and mostly heads east-north-east. It is
  planar and level, and the vehicle never slips sideways.
- Wheel speed has white noise of 0.05 m/s (assumed) and no slip or
  wheel-radius scale error, except in the two wheel sections below.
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
  field points north with no declination, and there is no tilt, no soft
  iron and no disturbance from motors or currents. Hard iron appears only
  in the cases that test it.
- The attacker starts at 60 s, once the filter has settled.

## Reproducing the numbers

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
python experiments/detect_options.py    # about 24 min on 4 cores
python experiments/lidar_residuals.py   # about 30 s on 4 cores
python experiments/lidar_scan_fit.py    # about 7 min on 4 cores
python experiments/lidar_alarms.py      # about 8 min on 4 cores
```

Seeds are fixed, so each script prints the same table every time. The
script for each result below is named with it.

## Results

GNSS only, per-step gate at a 0.01 false alarm rate, 200 seeds
(`crude_gnss_gate.py`): a 15 m jump trips the gate on 0.86 of steps in
the first 2 s. A 1 m/s drag-off trips it on 0.011 of steps against 0.010
before the attack, after pulling the track 60 m away.

Adding wheel speed (`odo_cross_check.py`): a 1 m/s drag along the track
trips the gate on 0.94 of steps after the first 2 s, the same drag across
the track on 0.33. With the gyro filter the sideways 1 m/s goes to 0.93,
but a sideways 0.2 m/s only trips it on 0.077 of steps.

CUSUM against the gate at about one false alarm an hour, 200 seeds of
120 s (`cusum_vs_gate.py`): CUSUM finds the 0.2 m/s sideways drag on
every run after a median 8.0 s, when the fixes are 1.6 m off; the gate
finds it on 0.54 of runs after 38 s. CUSUM is two to four times faster on
every drag-off.

A slower attacker over 600 s with a drag that follows the route, 100
seeds (`slow_drag.py`): CUSUM finds 0.05 m/s on 0.84 of runs, 0.02 m/s on
0.21, and about 0.07 of runs would alarm in that time from false alarms
alone. The undetected 0.02 m/s runs end 10.8 m off. The reason is that
the gyro measures turns, not heading: the fixes rotate the filter's
heading onto the spoofed track, which runs at a constant angle
$\arctan(\text{rate} / \text{speed})$ to the true one, and after about a
minute the lean is a tenth of what it was.

With the BMI088's 1 deg/s offset in the data (`gyro_offset.py`), the
four-state filter alarms 32462 times an hour on clean runs. The offset
state brings that back to 0.4/h, but gives the heading a second way to
turn onto the spoofed track. With the assumed walk, 0.1 m/s is found on
0.22 of runs and 0.2 m/s on 0.88.

With a magnetometer heading on top (`magnetometer.py`): 0.02, 0.05 and
0.1 m/s are found on 0.97, 1.00 and 1.00 of runs after a median 79, 25
and 13 s, at 0.7 false alarms an hour. With a 2 uT hard-iron offset on
the forward axis, the residual the BMM150 datasheet quotes after
calibration, the heading is off by 3 to 4.6 degrees, the filter follows
it, and the across-track column alarms 6065 times an hour on clean runs.

Two fixes for that offset on the same data (`hard_iron.py`). Raising the
magnetometer heading sd to cover it, from 0.024 to 0.084 rad, still gives
769 false alarms an hour: the error is constant for a given heading, and
a white-noise sd only lowers its weight. Two more states for the forward
and left offset (prior 2 uT per axis) bring it to 0.5/h and learn the
offset to a few hundredths of a uT on clean runs, which turn enough over
10 minutes. But the drag can now hide in the offset, as it did in the
gyro offset: 0.02, 0.05 and 0.1 m/s are found on 0.25, 0.74 and 0.99 of
runs after a median 337, 59 and 18 s, and the forward offset estimate
ends 0.42 uT low under the 0.05 m/s drag. The same filter on data with
no offset gives the same numbers, so the cost is in carrying the states.

A better calibration does not buy that back (`hard_iron_prior.py`).
With the prior and the offset in the data both at 1 or 0.5 uT, the found
fractions stay within 0.04 of the 2 uT case and the offset estimate is
pulled by the same amount, about 8 uT per m/s of drag. The turns before
the attack have already taught the filter the offset, so the prior only
matters in the first half minute. A 0.5 uT prior on a 2 uT offset also
learns it in time, at 0.7 false alarms an hour.

Holding the offset estimate once learned (`hard_iron_hold.py`,
`hard_iron_hold_s`): from the hold time the offset states get no gain
but keep their covariance (a Schmidt-Kalman update). Held at 60 s, the
drag no longer moves the offset and 0.02, 0.05 and 0.1 m/s are found on
0.69, 0.97 and 1.00 of runs. But the held offset is still off by 0.17 uT
sd, a constant error that leans the heading innovation one way, and the
CUSUM adds it up: clean runs alarm 36.7 times an hour on the heading
column, and 0.55 of clean runs alarm after 60 s, which is most of the
0.69. Held at 120 s it is 5.4/h and 0.43, 0.82 and 0.99. When the real
offset steps by 1 uT at 300 s, both the held and the free filter alarm
over 300 times an hour, since the free states have stopped learning by
then too. I kept the free states as the default.

A first learned detector against the CUSUM on the free hard-iron filter
(`learned_vs_cusum.py`, `spoofdet.learned`): a logistic regression on
the 30 s window mean and mean square of the four innovation columns,
trained on clean runs and left sideways drags at 0.05 and 0.1 m/s, its
threshold set on separate clean seeds to the CUSUM's alarm rate. It is
worse on every attack, the trained ones included: 0.02, 0.05 and 0.1 m/s
are found on 0.17, 0.50 and 0.96 of runs (CUSUM 0.25, 0.74, 0.99), the
same drag to the right on 0.39 (CUSUM 0.72), and a 0.1 m/s drag along
the track and a 5 m jump on all or nearly all runs but a few seconds
later than the CUSUM. The regression fits the bulk of the two classes,
while the alarm threshold sits in the far tail of the clean scores, and
it put most of its weight on the across-track mean square, which cannot
tell left from right.

A Gaussian fitted to the window features of clean runs only
(`clean_gaussian.py`, `fit_clean_gaussian`) scores each 30 s window by
its squared Mahalanobis distance $d^2 = (f - \mu)^\top \Sigma^{-1} (f - \mu)$
from the clean mean $\mu$ and covariance $\Sigma$ of the four window
means, with the threshold set the same way. It never sees an attack, and
because the means are signed it treats a lean to the left and to the
right alike. On the slow drags it beats the CUSUM: 0.02, 0.05 and
0.1 m/s are found on 0.52, 0.98 and 1.00 of runs after a median 148, 32
and 20 s (CUSUM 0.25, 0.74, 0.99 after 337, 59 and 18 s), and the drag
to the right on 0.99. My reading is that the CUSUM's 0.5 sd drift
discards leans smaller than that, which is exactly what a drag half
absorbed by the offset states leaves, while a 30 s mean has no floor and
pays with the window delay instead: the 5 m jump takes 2.7 s against the
CUSUM's 0.3 s. On the test seeds it alarmed 0.9 times an hour against
the CUSUM's 0.5 (15 and 8 alarms in 16.5 h), both set to 0.79/h on the
calibration seeds. Adding the mean squares changes little. A 60 s window
came out at 1.8/h on the test seeds, so 100 clean calibration runs do
not pin its threshold down yet.

Running the CUSUM and this Gaussian together (`either_alarm.py`) and
alarming when either does keeps most of what each is good at. The 0.79/h
the CUSUM spends alone on the calibration seeds is split between them by
raising each threshold until its own calibration rate fits its share.
With half each (CUSUM threshold 11.5, Gaussian 28.7), 0.05 m/s is found
on 0.95 of runs after a median 33 s and the drag to the right on 0.98,
close to the Gaussian alone, while the 5 m jump is found in 0.4 s and
the drag along the track in 14 s, close to the CUSUM alone. The price is
on clean runs: 1.1 alarms an hour on the test seeds, against 0.9 for the
Gaussian alone and 0.5 for the CUSUM. Three quarters to the CUSUM gives
much the same; a quarter alarms 1.5 times an hour. The CUSUM's
calibration rate moves in steps of one alarm in 16.5 h, so its threshold
grid is coarse at these shares.

Those test rates turned out to say more about the 100 calibration seeds
than about the Gaussian (`calibration_size.py`). Setting every threshold
again on 500 clean calibration seeds and counting alarms on 500 clean
test seeds (82.6 h, 64 to 83 alarms per detector) gives:

| detector | budget, 100 seeds | test | budget, 500 seeds | test |
|---|---|---|---|---|
| CUSUM at 10.5 | 0.79/h | 1.00/h | 0.99/h | 1.00/h |
| Gaussian, 30 s | 0.79/h | 0.97/h | 0.99/h | 0.88/h |
| Gaussian, 60 s | 0.79/h | 2.60/h | 0.99/h | 0.77/h |
| either, half each | 0.79/h | 0.99/h | 0.99/h | 0.88/h |

The CUSUM itself alarms 1.0 times an hour on the larger test set, so the
first 100 calibration seeds were simply quiet and the 0.79/h budget they
gave was low; the 0.5/h on test seeds 0-99 was the other side of the
same noise. With 500 calibration seeds every detector comes in at or
under its budget. The 60 s window is the one that needed it: its 100-seed
threshold (23.4) was far too low and the 500-seed one is 27.3. At the
new budget the 30 s Gaussian finds 0.02 and 0.05 m/s on 0.51 and 0.97 of
runs, much as before, and the 60 s one finds them on 0.54 and 0.99, the
slowest drag after a median 91 s instead of 142 s, but it is slower on
everything faster: 0.1 m/s along the track in 21.6 s and the 5 m jump in
4.9 s. Half and half with the CUSUM finds 0.05 m/s on 0.93 of runs and
the jump in 0.4 s.

All of them side by side, with the per-step chi-square gate on the NIS
as the baseline (`detector_table.py`). Every threshold is set on the 500
clean calibration seeds to 0.99 alarms an hour; the gate's comes out at
26.4 on 4 degrees of freedom. Clean rates are from the 500 test seeds
(83 h), attacks from test seeds 0-99; each cell is the fraction of runs
found and the median delay after onset.

| attack | gate | CUSUM | Gaussian 30 s | Gaussian 60 s | either, half each |
|---|---|---|---|---|---|
| none, alarms per hour | 0.97 | 1.00 | 0.88 | 0.77 | 0.88 |
| 0.02 m/s left | 0.15, 235 s | 0.25, 337 s | 0.51, 142 s | 0.54, 91 s | 0.37, 201 s |
| 0.05 m/s left | 0.20, 252 s | 0.74, 59 s | 0.97, 32 s | 0.99, 40 s | 0.93, 34 s |
| 0.1 m/s left | 0.37, 321 s | 0.99, 18 s | 1.00, 20 s | 1.00, 25 s | 1.00, 18 s |
| 0.05 m/s right | 0.19, 206 s | 0.72, 58 s | 0.99, 32 s | 0.99, 42 s | 0.97, 35 s |
| 0.1 m/s along | 1.00, 82 s | 1.00, 14 s | 1.00, 18 s | 1.00, 22 s | 1.00, 14 s |
| 5 m jump | 0.83, 1.0 s | 1.00, 0.3 s | 1.00, 2.8 s | 1.00, 4.9 s | 1.00, 0.4 s |

The gate finds the sideways drags no more often than its false alarms
would on their own: at 0.97/h, 0.14 of runs get an alarm somewhere in the
540 s after onset whatever happens. A slow drag never makes one step's
NIS large. It also misses the 5 m jump on 17 runs in 100, because with
the offset states in the filter a 5 m step against 1.5 m GNSS noise is
not always past a threshold set for one alarm an hour.

![Fraction of runs alarmed against time after onset](figures/detection_by_time.png)

The figure, from the same script, shows how the found fractions build
up over the run for the two slowest drags; the dashed line is what false
alarms alone would give. Which detector to use depends on what matters
more: the 60 s Gaussian for the slowest drag, the CUSUM for a sudden
jump, and the half split for a detector that is close to the best on
both.

GNSS at a lower rate than the wheel and gyro, through `spoofdet detect`
with the hard-iron filter, CUSUM 0.5/10.5 and a start window of 5 s
or 10 fix intervals, 100 seeds of 600 s (`gnss_rate.py`). Found
fraction and median delay:

| GNSS rate | clean alarms/h | across 0.02 m/s | across 0.05 m/s | across 0.1 m/s | 5 m jump |
|---|---|---|---|---|---|
| 10 Hz | 0.97 | 0.34 (205 s) | 0.71 (58 s) | 0.98 (17 s) | 1.00 (0.3 s) |
| 5 Hz | 0.73 | 0.31 (284 s) | 0.70 (65 s) | 0.99 (21 s) | 1.00 (0.7 s) |
| 1 Hz | 0.61 | 0.25 (299 s) | 0.60 (165 s) | 0.96 (44 s) | 1.00 (3.0 s) |

Clean rates are over 16.5 h per row. Between fixes the filter updates
on wheel speed and magnetometer only, and the along and across columns
are empty, so the CUSUM sums ten times fewer position innovations an
hour at 1 Hz. Each one leans a little further (mean scaled across
innovation 0.62 against 0.52 over the first 100 s of a 0.1 m/s drag,
5 seeds, a check with `--out`), but nowhere near ten times further, and
the CUSUM only gains what is above the 0.5 drift on each sample. Both
the false alarm rate and the detection fall.

Setting a threshold for each rate so that its clean rate matches the
10 Hz one (1.05/h on 500 calibration logs) gives 10.25 at 5 Hz and
9.75 at 1 Hz (`gnss_rate_threshold.py`, clean rates on 500 test logs,
attacks on the same 100 seeds as above):

| GNSS rate | threshold | clean alarms/h | across 0.02 m/s | across 0.05 m/s | across 0.1 m/s | 5 m jump |
|---|---|---|---|---|---|---|
| 10 Hz | 10.5 | 1.08 | 0.34 (205 s) | 0.71 (58 s) | 0.98 (17 s) | 1.00 (0.3 s) |
| 5 Hz | 10.25 | 1.14 | 0.31 (284 s) | 0.72 (55 s) | 0.99 (21 s) | 1.00 (0.6 s) |
| 1 Hz | 9.75 | 1.27 | 0.32 (297 s) | 0.66 (152 s) | 0.97 (41 s) | 1.00 (3.0 s) |

The 1 Hz delay on the 0.1 m/s drag only drops from 44 s to 41 s, so
the threshold is not what holds 1 Hz back; the number of fixes is. The
drift, below, matters more.

What does help is a smaller drift on the along and across columns,
which keeps more of each fix's lean (speed and magnetometer stay at
0.5). A smaller drift lets clean noise build up faster, so each drift
gets its own threshold, set the same way on the 1 Hz calibration logs
to the 1.05/h budget (`drift_1hz.py`, same test and attack seeds):

| drift (along, across) | threshold | clean alarms/h | across 0.02 m/s | across 0.05 m/s | across 0.1 m/s | 5 m jump |
|---|---|---|---|---|---|---|
| 0.5 | 9.75 | 1.27 | 0.32 (297 s) | 0.66 (152 s) | 0.97 (41 s) | 1.00 (3.0 s) |
| 0.35 | 11.0 | 0.94 | 0.45 (256 s) | 0.87 (92 s) | 0.99 (35 s) | 1.00 (3.0 s) |
| 0.25 | 13.5 | 1.03 | 0.49 (213 s) | 0.94 (73 s) | 1.00 (34.5 s) | 1.00 (4.0 s) |

At drift 0.25 the 0.05 m/s drag is found on 0.94 of runs instead of
0.66, after 73 s instead of 152 s, and both new rows hold the budget on
the test logs. The 0.1 m/s delay moves less (41 s to 35 s), and the
jump takes a second longer because the higher threshold needs more
fixes when each one leans far.

The same change at 10 Hz, with thresholds set on the 10 Hz calibration
logs to the same budget (`drift_10hz.py`):

| drift (along, across) | threshold | clean alarms/h | across 0.02 m/s | across 0.05 m/s | across 0.1 m/s | 5 m jump |
|---|---|---|---|---|---|---|
| 0.5 | 10.5 | 1.08 | 0.34 (205 s) | 0.71 (58 s) | 0.98 (17 s) | 1.00 (0.3 s) |
| 0.35 | 13.75 | 1.13 | 0.50 (265 s) | 0.89 (32 s) | 0.99 (13 s) | 1.00 (0.4 s) |
| 0.25 | 18.25 | 1.13 | 0.59 (208 s) | 0.98 (26 s) | 1.00 (13 s) | 1.00 (0.5 s) |

It helps at 10 Hz as well: the 0.05 m/s drag goes from 0.71 of runs
after 58 s to 0.98 after 26 s, and 0.1 m/s from 17 s to 13 s. The
threshold has to rise further than at 1 Hz (18.25 against 13.5),
because ten times as many clean position samples an hour each add a
little more above the lower drift. Both new rows come out at 1.13/h on
the test logs, a little over the 1.05/h budget they were set to. The
jump is still found within half a second. The 0.02 m/s median at drift
0.35 is later than at 0.5 because the runs it adds are found late.

At 5 Hz (`drift_5hz.py`, budget from the 10 Hz calibration logs as at
1 Hz):

| drift (along, across) | threshold | clean alarms/h | across 0.02 m/s | across 0.05 m/s | across 0.1 m/s | 5 m jump |
|---|---|---|---|---|---|---|
| 0.5 | 10.25 | 1.14 | 0.31 (284 s) | 0.72 (55 s) | 0.99 (21 s) | 1.00 (0.6 s) |
| 0.35 | 12.75 | 1.10 | 0.45 (225 s) | 0.90 (35 s) | 1.00 (17 s) | 1.00 (0.8 s) |
| 0.25 | 17.0 | 1.08 | 0.51 (222 s) | 0.97 (31 s) | 1.00 (17 s) | 1.00 (1.0 s) |

The gain is the same as at the other rates. With drift 0.25 the
threshold that holds the budget is 13.5, 17.0 and 18.25 at 1, 5 and
10 Hz, so 5 Hz is much nearer 10 Hz than a straight line in rate would
put it. On the log of the rate the three points are close to a line.

### Time-correlated GNSS error

`gnss_correlated.py` gives the simulated receiver the data sheet's
total, 2.12 m per axis, first as white noise and then as 0.5 m white
plus 2.06 m of first-order Gauss-Markov error with a correlation time of
10, 60 or 300 s. The split and the times are my assumptions; the data
sheet gives neither. `spoofdet detect` runs with CUSUM 0.5/10.5 and
`--gnss-std` set to the total, so the filter knows how large the error
is but still treats it as white. 10 Hz, 100 seeds of 600 s, attacks
from 60 s.

| GNSS error | clean alarms/h | across 0.05 m/s | across 0.1 m/s | 5 m jump |
|---|---|---|---|---|
| white 1.5 m | 0.97 | 0.71 (58 s) | 0.98 (17 s) | 1.00 (0.3 s) |
| white 2.12 m | 1.03 | 0.64 (125 s) | 0.97 (25 s) | 1.00 (0.5 s) |
| 2.12 m, 10 s correlated | 1631 | 1.00 (1.8 s) | 1.00 (1.9 s) | 1.00 (0.5 s) |
| 2.12 m, 60 s correlated | 756 | 1.00 (10 s) | 1.00 (9.9 s) | 1.00 (0.6 s) |
| 2.12 m, 300 s correlated | 92 | 0.98 (77 s) | 1.00 (31 s) | 1.00 (0.6 s) |

The larger white error costs some delay and keeps the alarm rate. The
correlated error breaks the detector: hundreds to over a thousand
alarms an hour on clean logs, nearly all on the along and across
columns, so the "found" figures in those rows mean nothing. A wander
of 2 m over a minute is a drag of a few cm/s, the size of the attacks
the CUSUM was tuned to find. The filter has to model the wander
(a Gauss-Markov GNSS error state per axis) before the CUSUM can tell it
from an attack, and how well that can work depends on the correlation
time, which needs real receiver logs to pin down.

### GNSS error states

With `--gnss-corr-std` and `--gnss-corr-time-s` the gyro filter carries
the slow GNSS error as two more states, $[b_e, b_n]$, and a fix reads
$e + b_e$, $n + b_n$ plus white noise of `--gnss-std`. Each state is
propagated as $b_k = a\,b_{k-1} + w$ with $a = e^{-\Delta t/\tau}$ and
$\mathrm{var}(w) = \sigma^2 (1 - a^2)$, the generator's own model. The
start fit cannot tell the error from the position, so they start
anticorrelated. `gnss_error_states.py` reruns the correlated cases with
the filter told the correlation time, either the true one or 60 s
whatever the data. Same logs, seeds and attacks as above.

| data / filter $\tau$ | clean alarms/h | across 0.05 m/s | across 0.1 m/s | 5 m jump |
|---|---|---|---|---|
| white 2.12 m, white filter | 1.03 | 0.64 (125 s) | 0.97 (25 s) | 1.00 (0.5 s) |
| 10 s / 10 s | 1.51 | 0.30 (218 s) | 0.36 (224 s) | 0.95 (0.1 s) |
| 60 s / 60 s | 1.39 | 0.25 (126 s) | 0.32 (182 s) | 1.00 (0.1 s) |
| 300 s / 300 s | 1.39 | 0.26 (138 s) | 0.29 (139 s) | 1.00 (0.1 s) |
| 10 s / 60 s | 541 | 1.00 (4.4 s) | 1.00 (4.1 s) | 1.00 (0.1 s) |
| 300 s / 60 s | 0.54 | 0.11 (201 s) | 0.13 (294 s) | 1.00 (0.1 s) |

With the correlation time right, the clean rate comes back to about the
budget (a little over, since the threshold was set on white logs), and
the slow drags go with it. At 1.4 alarms an hour, a run has about a 0.19
chance of a false alarm in the 540 s after the onset, so finding 0.25 to
0.36 of the drags is barely better than chance. A jump is still found
at once, since a step is nothing like the modelled wander.

### Where the drag hides

During a 0.05 or 0.1 m/s sideways drag with the error states on, the
across innovation leans by under 0.04 sd, so no CUSUM drift can
pick it up. The error states hardly move either. What moves is the
forward hard-iron estimate, by about 0.4 uT per 0.05 m/s of drag over
the run: the filter turns its heading onto the spoofed track, and on a
straight run a forward offset makes the magnetometer read exactly that
turned heading, so its heading row stays quiet. Without the error
states the position innovations lean while the heading turns, which is
what the CUSUM saw in the white runs. `drag_hiding.py` sets the
hard-iron prior to 2 uT (default), 0.5 uT and 0 (no offset states) and
the position drift to 0.5, 0.25 and 0.1, each pair with its own
threshold for 1 clean alarm an hour on GNSS-error calibration logs
(0.5 m white plus 2.06 m at 60 s, matched filter, 10 Hz):

| hard-iron prior | drift | threshold | clean alarms/h | across 0.05 m/s | across 0.1 m/s | 5 m jump |
|---|---|---|---|---|---|---|
| 2 uT | 0.5 | 10.75 | 1.03 | 0.20 (121 s) | 0.27 (163 s) | 1.00 (0.1 s) |
| 2 uT | 0.1 | 38.75 | 0.97 | 0.32 (363 s) | 0.54 (222 s) | 0.99 (0.9 s) |
| 0.5 uT | 0.1 | 38.25 | 1.15 | 0.39 (344 s) | 0.68 (160 s) | 0.99 (0.8 s) |
| 0 | 0.5 | 11.00 | 0.73 | 0.32 (245 s) | 1.00 (323 s) | 1.00 (0.1 s) |
| 0 | 0.25 | 18.75 | 0.67 | 0.97 (325 s) | 1.00 (161 s) | 1.00 (0.2 s) |
| 0 | 0.1 | 39.75 | 0.97 | 1.00 (191 s) | 1.00 (85 s) | 0.96 (0.9 s) |
| 0, 0.5 uT in data | 0.25 | 18.75 | 18.6 | 0.32 (353 s) | 0.90 (241 s) | 1.00 (0.2 s) |

(Every row is in NOTES.md, 2026-12-13.) With the offset known, the
slow drags come back: drift 0.25 finds 0.97 of the 0.05 m/s ones and
drift 0.1 all of them, about three minutes in. With a prior of even
0.5 uT they stay near chance. The last row is the price: a 0.5 uT
offset the filter does not know about is a constant 0.02 rad heading
bias, which on a straight run looks just like a slow sideways drag,
and the small drifts that catch the drag alarm on it 19 to 39 times
an hour. So with a real receiver, catching slow drags is a question of
how well the compass is calibrated and how long that calibration can
be trusted, more than of the GNSS error model.

A wrong correlation time fails in both directions. A filter time longer
than the true one (60 s on 10 s data) expects the error to hold still
and alarms hundreds of times an hour; a shorter one (60 s on 300 s
data) lets the error state take everything and finds almost nothing.

### Holding the offset

`--hard-iron-hold-s` stops the offset estimate at a set time and keeps
it, with its covariance still in P. `hard_iron_hold_gm.py` runs it on
the same correlated-error data, now with a real 2 uT forward offset to
learn first, attacks from 60 s, and each row's threshold set for 1
clean alarm an hour. The last column is a clean run whose real offset
steps from 2 to 3 uT at 300 s:

| hold | drift pos / heading | threshold | clean alarms/h | across 0.05 m/s | across 0.1 m/s | 5 m jump | 1 uT step, runs with alarms |
|---|---|---|---|---|---|---|---|
| none | 0.5 / 0.5 | 10.75 | 1.03 | 0.18 (112 s) | 0.27 (163 s) | 1.00 (0.1 s) | 0.88 (19/h) |
| none | 0.25 / 1.0 | 18.75 | 0.91 | 0.16 (319 s) | 0.28 (290 s) | 1.00 (0.2 s) | 0.35 (5.6/h) |
| 60 s | 0.5 / 0.5 | 42.00 | 0.54 | 0.08 (463 s) | 0.17 (399 s) | 0.13 (2.3 s) | 0.24 (8.3/h) |
| 60 s | 0.25 / 1.0 | 19.75 | 0.73 | 0.10 (213 s) | 0.42 (249 s) | 1.00 (0.2 s) | 0.29 (5.5/h) |
| 120 s | 0.25 / 1.0 | 18.50 | 1.15 | 0.17 (242 s) | 0.37 (250 s) | 1.00 (0.2 s) | 0.37 (7.8/h) |

(Every row is in NOTES.md, 2026-12-14.) Holding stops the offset from
taking the drag, but the drag does not come back: 0.1 m/s goes from
0.28 to 0.42 at best and 0.05 m/s stays at chance. With the heading
held still, the gyro offset estimate and the GNSS error states share
the drag out, and the across innovation leans by about 0.06 sd. The
held offset is also never quite right (about 0.17 uT sd at 60 s), and
that error leans the heading column for the rest of the run; with a
heading drift of 0.5 the threshold has to go to 42 to keep the
budget, which loses even the 5 m jump. A heading drift of 1.0 covers
that lean, and on the free filter it also halves the alarms after a
real offset change while leaving the drag and clean numbers as they
were.

### Wheel slip and wheel radius

The filter treats wheel speed as the true speed plus 0.05 m/s of white
noise. `wheel_slip.py` gives it clean logs (white GNSS, no attack)
whose wheels are wrong in two ways: a constant radius error, and slip
episodes once a minute on average, 2 s each, in which the wheels read
fast (spin) or slow (skid). `spoofdet simulate --wheel-scale-error`
and `--slip-per-min --slip-s --slip` write such logs. CUSUM 0.5/10.5,
no wheel scale state,
100 seeds, 16.5 h per row:

| case | clean alarms/h | runs with an alarm | share along / across / speed / heading |
|---|---|---|---|
| none | 1.0 | 0.12 | 0.19 / 0.25 / 0.50 / 0.06 |
| radius +1 % | 305 | 1.00 | 1.00 / 0 / 0 / 0 |
| radius +2 % | 1444 | 1.00 | 1.00 / 0 / 0 / 0 |
| radius -2 % | 1453 | 1.00 | 1.00 / 0 / 0 / 0 |
| radius +5 % | 5315 | 1.00 | 1.00 / 0 / 0 / 0 |
| slip 10 % | 103 | 0.97 | 0.50 / 0 / 0.49 / 0 |
| slip 20 % | 440 | 1.00 | 0.65 / 0 / 0.34 / 0 |
| slip 50 % | 1791 | 1.00 | 0.78 / 0 / 0.21 / 0 |
| skid 20 % | 440 | 1.00 | 0.66 / 0 / 0.34 / 0 |

A radius error of 1 % is enough to make every clean run alarm, and the
alarms are all on the along-track column. The speed state follows the
wheels, which are far more precise than the fixes, so the predicted
position runs 2 cm/s ahead of the true one at +1 % and 2 m/s, and each
fix lands a little behind the prediction: on seed 2 at +2 % the mean
along innovation after 60 s is -0.95 sd, against 0.00 with the right
radius. To the filter this is the same thing as an attacker dragging
the fixes backwards along the track at 4 cm/s. A slip episode shows on
the speed column while it lasts and then on along-track for a while
after, as the position the filter carried forward during the slip is
pulled back. Spin and skid of the same size give the same rate.

So wheel odometry, the sensor that catches along-track drags, needs
its scale known to well under 1 %. A tyre's rolling radius changes
with load, pressure and wear; by how much has to be measured on the
vehicle in use, or learned by the filter (next section). Slip needs either a looser speed noise while the
vehicle accelerates or a check of the wheel speed against the gyro and
accelerometer, which this simulator does not model.

### Learning the wheel scale

`spoofdet detect --wheel-scale-std F` adds the scale error $k$ as one
more state, a constant with a zero-mean prior of sd F. The speed row
becomes $h = (1 + k)\,s$, linearised at the prediction like the
magnetometer row: $\partial h / \partial s = 1 + k$ and
$\partial h / \partial k = s$. The filter starts from the measured
speed, which is off by about $s k$, so the start covariance has the
speed and $k$ anticorrelated, as with the GNSS error states.

`wheel_scale_state.py` compares it (F = 0.05) with the filter without
it. Each gets its threshold at 1 clean alarm an hour on
calibration seeds 2000-2199 with the radius exact; both come out at
10.75. White GNSS, 10 Hz, 100 test seeds, attacks from 60 s:

| | no scale state | scale sd 0.05 |
|---|---|---|
| clean/h, radius exact | 0.7 | 0.7 |
| clean/h, radius +2 % | 1411 | 0.7 |
| clean/h, radius -2 % | 1419 | 0.7 |
| clean/h, radius +5 % | 5200 | 0.7 |
| along drag 0.05 m/s | 1.00 (24 s) | 0.80 (44 s) |
| along drag 0.1 m/s | 1.00 (13 s) | 1.00 (16 s) |
| along drag 0.2 m/s | 1.00 (7 s) | 1.00 (8 s) |
| along drag 0.1 m/s, radius +2 % | 1.00 (26 s) | 1.00 (16 s) |
| sideways drag 0.1 m/s | 0.98 (17 s) | 0.98 (17 s) |
| jump 5 m | 1.00 (0 s) | 1.00 (0 s) |

Cells are the fraction of runs with an alarm after 60 s and the median
delay. `spoofdet simulate --attack drag-along` pulls the fixes ahead of
the vehicle along its true track, which to the wheels reads like a
radius that is too small.

The radius error is gone: 0.7 an hour at every radius tried. The along
drag does go into $k$ (on four seeds $k$ ends near $-$rate / speed),
but it still alarms, for two reasons. The simulated speed wanders
between about 0.5 and 4 m/s in a run, and a scale error grows with
speed while a drag does not; and $k$ is a constant with 60 s of clean
driving behind it when the drag starts, so it moves slowly. A scratch
run on 20 seeds shows where this breaks: with the drag on from the
first sample and the vehicle at an almost constant speed
(acceleration sd 0.02 m/s$^2$ instead of 0.2), the 0.1 m/s along drag
was found on 2 runs of 20, against all 20 when it starts at 60 s.

So learning the scale fixes the clean rate at a small cost in slow
along drags, as long as the vehicle changes speed or the attack starts
after the filter has seen the true scale. An attacker who is there
from power-on on a vehicle that cruises at one speed can set the scale
the filter learns.

### What detect runs by default

`spoofdet detect` puts three of the results above together: position
drift 0.25, heading drift 1.0 (speed stays at 0.5) and the wheel scale
state at 0.05. The threshold depends on the GNSS rate of the log: 13.5
at 1 Hz, 17.0 at 5 Hz and 18.25 at 10 Hz from the drift tables, and in
between a straight line in the log of the rate. Those thresholds were
set with a heading drift of 0.5 and no scale state, so
`detect_options.py` checks the combination without tuning anything: 500
clean logs per rate, attacks from 60 s on 100 seeds.

| GNSS | threshold | clean alarms/h | across 0.05 m/s | across 0.1 m/s | along 0.05 m/s | 5 m jump |
|---|---|---|---|---|---|---|
| 10 Hz | 18.25 | 1.08 | 0.98 (26 s) | 1.00 (13 s) | 1.00 (24 s) | 1.00 (0.6 s) |
| 5 Hz | 17.0 | 1.07 | 0.97 (31 s) | 1.00 (17 s) | 0.98 (31 s) | 1.00 (1.0 s) |
| 2 Hz | 15.0 | 0.93 | 0.95 (51 s) | 1.00 (26 s) | 0.96 (48 s) | 1.00 (2.5 s) |
| 1 Hz | 13.5 | 0.98 | 0.95 (76 s) | 1.00 (35 s) | 0.98 (63 s) | 1.00 (5.0 s) |

The rate holds at 2 Hz, whose threshold was only interpolated. The
smaller position drift also wins back what the scale state cost: along
0.05 m/s is found on every run at 10 Hz, against 0.80 with the state at
drift 0.5. The state is on by default because the filter without it is
useless with a radius 1 % off, and I would not count on a radius being
known better than that. The price is the power-on attack above. Other clean logs at 10 Hz, 16.5 h
each:

| clean log | alarms/h |
|---|---|
| wheel radius +2 %, -5 % | 1.15, 1.15 |
| 2 uT hard-iron offset | 1.15 |
| no magnetometer | 0.61 |
| slip 20 %, 2 s once a minute | 221 |
| 2.06 m GNSS wander (60 s), modelled | 1.15 |
| the same wander taken as white noise | 856 |

With the wander modelled the drags are still close to chance: 0.25 and
0.33 of the sideways 0.05 and 0.1 m/s ones and 0.13 of the along
0.05 m/s ones, where false alarms alone give 0.16.

### LiDAR scans against the map

`lidar.py` casts a 2D scan against a map of straight walls (RPLIDAR A1M8
range limits, noise 1 % of range assumed), `attacks.py` adds a range
shift or a fake object to the scans, and `sim.simulate_in_room` gives a
route that stays inside a 20 x 15 m room. Compared beam by beam from the
filter's pose, which is 0.11 m off, a scan does not even show a 0.3 m
shift (`experiments/lidar_residuals.py`). `lidar.fit_scan` therefore
fits a pose correction and one common range shift to each scan. In a
closed room no pose change lengthens every beam, so the two separate,
and the corrected pose is within about 1 cm and 0.05 deg
(`experiments/lidar_scan_fit.py`).

A fake object would pull that fit towards itself, so beams more than
10 sd short of the map are left out, first from the start pose and then
again from the fitted one. A beam that returns something where the map
has no wall in range is compared with the 12 m maximum range. Each scan
then gives two numbers, and `lidar.scan_alarms` gives each its own
alarm:

- The shift over its sd goes through the CUSUM above. A shift stays once
  it is there, so adding it up helps.
- The number of short beams alarms when it is at least 2 on two scans in
  a row. An object is in the scan or it is not, so there is nothing to
  add up.

`experiments/lidar_alarms.py`, scans at 5 Hz, attacks from 300 s, 50
seeds. The shift thresholds are set on 16.4 h of other clean runs to one
false alarm an hour: 8.75 for the CUSUM, 4.0 sd for a gate on single
scans.

| attack | shift CUSUM | single-scan gate | short beams |
|---|---|---|---|
| shift 0.005 m | 1.00, 6.3 s | 0.60, 135 s | 0.00 |
| shift 0.01 m | 1.00, 2.0 s | 1.00, 31 s | 0.00 |
| shift 0.02 m | 1.00, 0.6 s | 1.00, 1.3 s | 0.00 |
| shift 0.05 m | 1.00, 0.2 s | 1.00, 0.0 s | 0.00 |
| object, 20 deg wide at 1.5 m | 0.08 | 0.16 | 1.00, 0.2 s |
| object, 5 deg wide at 4 m | 0.12 | 0.14 | 1.00, 0.2 s |
| object, 2 deg wide at 4 m | 0.10 | 0.10 | 1.00, 0.2 s |

Fraction of runs with an alarm in the 5 minutes after the onset, and the
median delay. On 8.2 h of clean test runs the CUSUM alarms 9 times and
the short beams never. At one false alarm an hour about 0.08 of runs
alarm in 5 minutes by chance, so the shift alarm says nothing about an
object, and an alarm on one column names the attack.

Scans are used from 10 s. The filter starts at 5 s up to about 2 m off,
and from that far real walls can look short, get left out and be
reported as an object: 6 of 150 clean runs did that, all before 7.5 s.

## Limits and what comes next

- The hard-iron states rely on the turns in these runs (36 to 106 deg
  of heading change in 10 minutes on the seeds checked). A vehicle that
  drives straight would leave the offset and a heading error
  indistinguishable. Neither a tighter prior nor holding the learned
  offset gets back to the calibrated magnetometer's numbers, with white
  or correlated GNSS error. Not tried: a small random walk on the
  offset so it can follow a real change.
- The gyro offset walk sets how much a drag can hide in the offset, and
  my value is a guess. A temperature input would let it be much smaller.
- The false alarm rates rest on 6.4 h of clean runs for the CUSUM
  comparison and 16.5 h per magnetometer case, a handful of alarms each,
  so they show the order of magnitude, not the exact rate. Only
  `calibration_size.py` and `detector_table.py` use 500 clean runs on
  each side (about 80
  alarms per detector); on the hard-iron filter it moved the CUSUM's
  rate from 0.5/h on 100 test seeds to 1.0/h.
- Not tried yet: an attacker who ramps the rate up slowly, and an attack
  that starts long after the offset has settled.
- The clean Gaussian beats the CUSUM on slow drags and loses on sudden
  ones. Running both with the budget split keeps both strengths, and
  with thresholds set on 500 clean runs every detector holds its budget
  on 500 clean test runs. Its threshold, like every threshold here, assumes the clean runs look like the field: a real
  vehicle that stops, reverses or slips would move the clean window
  means, and the Gaussian would have to be refitted on its own clean
  logs. The logistic model has only seen drags to the left and is kept
  as the baseline that lost.
- With the GNSS error modelled, slow drags of 0.05 and 0.1 m/s are
  found little more often than chance unless the hard-iron offset is
  known (above), and a known offset that is wrong by 0.5 uT gives many
  false alarms. Holding a learned offset does not bring them back
  either (0.42 of 0.1 m/s drags at best). This is the main limit for
  a real receiver. The correlation time has to come from logs of the
  receiver in use.
- A wheel radius 1 % off, or a 20 % slip episode once a minute, makes
  every clean run alarm (above). The wheel scale state learns the radius
  error and takes the clean rate back to about one an hour, but an along
  drag that runs from power-on at a steady speed then hides in the
  learned scale. Slip is not handled.
- The LiDAR alarms (above) are functions in `lidar.py`; the filter and
  the `spoofdet` command do not read scans yet, and the fitted pose is
  not fed back to the filter. They assume an exact map, no fixed range
  error in the sensor, and nothing in the room but its walls. A
  constant range error or a map that is off by a few mm would alarm the
  shift CUSUM the way a spoofed shift does, and a real box or person
  the map lacks looks the same as a fake object.
- The `spoofdet` command (README) runs the
  filter on a CSV log at the wheel and gyro rate, with GNSS and
  magnetometer cells left empty between readings. Wheel speed and gyro
  need one fixed common rate, and the default thresholds were set with
  that rate at 10 Hz.
