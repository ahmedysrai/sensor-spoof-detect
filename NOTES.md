# Notes

## 2026-11-18

First end-to-end run: GNSS-only constant-velocity filter, per-step NIS gate
at P_fa 0.01 (threshold 9.21, 2 dof), 200 seeds of 120 s at 10 Hz, attack
from t = 60 s. GNSS noise 1.5 m per axis and 0.2 m/s^2 acceleration noise
are assumed for now. Fraction of steps over the gate
(`python experiments/crude_gnss_gate.py`):

```
attack          before   0-2 s  2-60 s  offset_m
none             0.010   0.013   0.010       0.0
jump 15 m        0.010   0.863   0.026      15.0
jump 5 m         0.010   0.234   0.011       5.0
drag 1 m/s       0.010   0.019   0.011      59.9
drag 0.2 m/s     0.010   0.013   0.010      12.0
```

The false alarm rate before onset is 0.010, so the filter is consistent.
A 15 m jump is caught in the first couple of seconds, then the filter
accepts the new position and the gate goes quiet again. A 5 m jump is
caught on about a quarter of the early steps.

The drag-offs are not seen at all, even the one that ends 60 m away. A
linear ramp in position looks to this model like a slightly different
velocity, which the velocity state absorbs, so the innovations stay white.
With GNSS as the only sensor nothing in the filter disagrees with the
spoofed track. This is the case the IMU or odometry cross-check has to
cover: the attacker's implied velocity differs from what the wheels or the
accelerometers say.

## 2026-11-19

Added wheel odometry as a speed measurement (|v| only, 0.05 m/s noise,
assumed) to the filter, so the speed row is an EKF update linearised at
the prediction.

First version used the speed row whenever the predicted speed was over
0.3 m/s. The false alarm rate before onset came out at 0.088 instead of
0.010. Binning by time showed a start-up error, not a steady one: 0.27 of
steps over the gate in 0-5 s, 0.50 in 5-10 s, 0.21 in 10-20 s, back to
0.01 only after about 30 s. The filter starts with zero velocity and 5 m/s
sd, so the heading is unknown, and the speed row linearised along a wrong
heading makes the filter confident in a wrong velocity. Changed the
condition to a heading check: use the speed row only once the largest
velocity sd is under 0.2 times the predicted speed. The speed row then
starts at about 2.5 s and the false alarm rate is 0.010 from 5 s on.

Same data through both filters, drag-offs aimed along or across the true
heading at onset, 200 seeds (`python experiments/odo_cross_check.py`):

```
attack                filter      before   0-2 s  2-60 s
none                  gnss         0.010   0.006   0.010
none                  gnss+odo     0.010   0.012   0.010
jump 5 m              gnss         0.010   0.227   0.011
jump 5 m              gnss+odo     0.010   0.499   0.082
drag 1 m/s along      gnss         0.010   0.013   0.011
drag 1 m/s along      gnss+odo     0.010   0.020   0.944
drag 0.2 m/s along    gnss         0.010   0.006   0.010
drag 0.2 m/s along    gnss+odo     0.010   0.012   0.276
drag 1 m/s across     gnss         0.010   0.013   0.011
drag 1 m/s across     gnss+odo     0.010   0.016   0.330
drag 0.2 m/s across   gnss         0.010   0.006   0.010
drag 0.2 m/s across   gnss+odo     0.010   0.012   0.012
```

The along-track drag is now seen: 1 m/s on 0.94 of steps, 0.2 m/s on
0.28. Across the heading the attacker only changes the implied speed in
second order: at about 2 m/s, 1 m/s across gives sqrt(5) - 2 = 0.24 m/s
of extra speed (caught on 0.33 of steps), 0.2 m/s across gives 0.01 m/s
(not caught). Speed alone cannot see a sideways pull. That needs a heading
reference: yaw rate from the IMU gyro, or wheel speed per side.

The 5 m jump also gets better (0.50 early instead of 0.23), and keeps
tripping the gate on 0.08 of later steps. With the speed pinned, the filter
can only move onto the new position slowly, so the innovations stay large
for a while after the jump.

## 2026-11-20

Added the gyro yaw rate and a second filter with a unicycle state
[e, n, heading, speed]: the gyro turns the heading in the prediction, the
vehicle moves along its heading, and GNSS plus wheel speed are the
measurement. Gyro noise is the BMI088 noise density, 0.014 deg/s/sqrt(Hz)
(datasheet rev. 1.9, table 5), averaged over a 0.1 s sample: 5.5e-4 rad/s.
No gyro bias yet.

The start heading first came from a straight-line fit to the first 2 s of
fixes. On one of the 200 seeds the fitted speed came out at 0.41 m/s
(true speed about 2 m/s, fit sd 0.58 m/s per axis), too low to give a
heading, and the filter refused to start. A longer straight-line fit
would be biased by the turns inside it, so the start now dead-reckons the
first 5 s from wheel speed and gyro and fits only the final heading and
position to the fixes, which is linear in (e, n, cos, sin).

Same data as before, gyro drawn last so the other sensors match the
2026-11-19 run seed for seed (the gnss and gnss+odo rows reproduce it),
plus a column for the last 10 s (`python experiments/odo_cross_check.py`):

```
attack                filter      before   0-2 s  2-60 s  50-60 s
none                  +gyro        0.010   0.011   0.010    0.010
jump 5 m              +gyro        0.010   0.551   0.099    0.015
drag 1 m/s along      +gyro        0.010   0.022   0.946    1.000
drag 0.2 m/s along    +gyro        0.010   0.012   0.317    0.614
drag 1 m/s across     gnss+odo     0.010   0.016   0.330    0.571
drag 1 m/s across     +gyro        0.010   0.022   0.933    0.996
drag 0.2 m/s across   gnss+odo     0.010   0.012   0.012    0.015
drag 0.2 m/s across   +gyro        0.010   0.012   0.077    0.098
```

The gyro filter keeps the 0.010 false alarm rate. The 1 m/s sideways pull
goes from 0.33 to 0.93 of steps. The 0.2 m/s sideways pull is still mostly
missed: 0.077 of steps, about eight times the false alarm rate but nowhere
near a usable alarm per step.

The reason is that the gyro measures the change of heading, not the
heading. A constant sideways drag looks to this filter like a heading
error of 0.2 / 2 = 0.1 rad, and the GNSS updates slowly turn the heading
estimate towards it, at a rate set by how little gyro noise the filter
assumes. Each step's innovation stays small, but they all lean the same
way, which is what CUSUM on the innovations should pick up. That is the
next step.

## 2026-11-21

CUSUM on the innovations. The gyro filter now also returns its innovations
in the track frame (along and across the predicted heading, plus speed),
each divided by its sd from S. A scratch run over 40 seeds first checked
what the 0.2 m/s sideways drag does to them: before onset the across
column has mean 0.00 and sd 1.00 with lag-1 autocorrelation 0.002, so the
samples are close to white N(0, 1). After onset its mean is 0.64 in 2-10 s,
1.35 in 10-30 s and 1.49 in 30-60 s, while the along and speed columns stay
near zero. So the lean grows for the whole minute instead of fading as the
heading follows the spoof. One standard deviation of lean on one of three
dof raises the mean NIS from 3 to only about 4, which is why the per-step
gate missed it.

Two-sided CUSUM per column, drift 0.5. For the threshold I ran the CUSUM
on white N(0, 1) samples, 3 columns, 4 million steps (111 h at 10 Hz):
threshold 10 gave 1.42 alarms per hour, 10.5 gave 0.83, 11 gave 0.50.
Kept 10.5, about one an hour. The NIS gate it is compared with is set for
the same budget, a per-step P_fa of 1/36000.

`python experiments/cusum_vs_gate.py`, same 200 seeds as before, gyro
filter only (found: fraction of seeds with an alarm within 60 s of onset;
delay: median time to the first alarm at or after onset):

```
attack                detector    FA/h  found  delay s
none                  nis gate     0.9
none                  cusum        0.8
jump 5 m              nis gate           0.99      0.6
jump 5 m              cusum              1.00      0.3
drag 1 m/s along      nis gate           1.00      5.3
drag 1 m/s along      cusum              1.00      2.4
drag 0.2 m/s along    nis gate           1.00     26.8
drag 0.2 m/s along    cusum              1.00      7.4
drag 1 m/s across     nis gate           1.00      5.7
drag 1 m/s across     cusum              1.00      2.4
drag 0.2 m/s across   nis gate           0.54     38.2
drag 0.2 m/s across   cusum              1.00      8.0
```

The 0.2 m/s sideways drag, the case the gyro filter could not see per
step, is now found on every seed after a median 8.0 s, when the fixes are
pulled 1.6 m off, about one GNSS sd. The NIS gate at the same false alarm
rate finds it on 0.54 of seeds after 38 s. CUSUM is two to four times
faster on every drag-off.

The false alarm rates rest on only 6.4 h of attack-free runs (five or six
alarms each), so they only show that the filter innovations do not alarm
much more often than white noise does. A false alarm in the first 60 s
after onset would also count as found, under a 2 % chance per seed at
one an hour.

An attacker who knows the detector can still stay under it. With a lean
below the 0.5 drift the statistic still drifts down on average and alarms
stay rare. If the lean scales linearly with the drag rate (1.49 at
0.2 m/s), that is a sideways drag under about 0.07 m/s. Not tried yet.

## 2026-11-22

Tried the attacker from the last entry, who pulls slowly sideways to stay
under the CUSUM drift. First a scratch run with the old fixed-direction
drag over 600 s: the across-track lean changed sign late in the run,
because the vehicle turns over ten minutes and a drag set across the
track at onset ends up partly along it. So the attack now follows the
route (attacks.drag_across_track): each step pulls to the left of the
true velocity.

`python experiments/slow_drag.py` (600 s at 10 Hz, attack from 60 s, 100
seeds, about 4 min; found: an alarm at any time before the end of the run;
delay and offset are medians at the first alarm; lean is the mean
across-track innovation):

```
rate m/s  detector   FA/h  found  delay s  offset m  lean 0-60 s  lean later
    none  nis gate    1.1                                   0.01        0.00
    none  cusum       0.5                                   0.01        0.00
    0.02  nis gate          0.15    265.8       5.3         0.14        0.02
    0.02  cusum             0.21     89.6       1.8         0.14        0.02
    0.05  nis gate          0.16    269.2      13.5         0.34        0.04
    0.05  cusum             0.84     35.0       1.8         0.34        0.04
    0.10  nis gate          0.26    265.4      26.5         0.67        0.08
    0.10  cusum             1.00     15.6       1.6         0.67        0.08
    0.20  nis gate          0.81     46.2       9.2         1.34        0.16
    0.20  cusum             1.00      7.6       1.5         1.34        0.16
```

The lean in the first minute does scale linearly with the rate, about 6.7
per m/s, which puts the 0.5 drift at about 0.075 m/s, close to the guess
from the 11-21 run. But 0.05 m/s is still found on 84 % of seeds, because
the lean is not steady: it only lasts about a minute and then falls to a
tenth of that. Whenever the CUSUM finds the drag, it is when the fixes are
1.5 to 1.8 m off, about one GNSS sd.

Why the lean fades: a sideways pull at a constant rate makes the spoofed
track run at a constant angle atan(rate / speed) to the true one. The gyro
only measures turns, so the GNSS updates rotate the filter's heading onto
the spoofed track and the innovations go back to zero mean. A scratch
check on five seeds at 0.2 m/s: the filter's heading error is under 0.5
deg 10 s after onset and ends within about 1 deg of atan(0.2 / speed)
(3.87 deg against 3.87 on seed 0, 2.56 against 2.50 on seed 4).

So the attacker does not need to stay under the drift forever, only for
the first minute or so. At 0.02 m/s the CUSUM finds 0.21 of seeds, and at
0.5 false alarms an hour about 0.07 of seeds would alarm in 540 s anyway,
so most of those are probably false alarms. The rest end 10.8 m off after
9 minutes with nothing seen, and the pull can go on. Ramping the rate up
slowly would probably let the attacker go faster still; not tried.

The NIS gate is no use here: its late alarms (median 265 s) at the low
rates are about what its 1.1/h false alarm rate gives over 540 s.

The gap is the heading. Something that measures heading itself and not
its change (a magnetometer, a second GNSS antenna) or a map of the route
would see the constant angle. The +-1 deg/s gyro zero-rate offset, still
not modelled, works the other way: it is a heading drift of the same kind
the attacker is hiding in.

## 2026-11-23

Gyro zero-rate offset. The BMI088 datasheet (BST-BMI088-DS000-19 rev. 1.9,
table 5) gives +-1 deg/s typ. with offset cancellation off, and +-0.015
deg/s per K over temperature. The simulator now takes a constant offset,
and run_gnss_odo_gyro_filter can carry it as a fifth state
(bias_std_radps, bias_rw_radps).

Scratch check first, 20 seeds, 600 s clean: with 1 deg/s in the data the
four-state filter's CUSUM alarms about 32000 times an hour, nearly every
step. The heading runs off at 1 deg/s and the fixes keep pulling it back,
so the across-track innovation leans all the time. With the offset state
false alarms go back to 0.3/h.

The start fit dead-reckons with the raw rates, so the fitted start heading
is off by b * T / 2 (T = 4.9 s window, checked on a noise-free straight
run). I put that in the start covariance with its correlation to the
offset. Over 200 runs of 10 s with a 1 deg/s offset, the estimate is still
short by 0.57 of the offset on average with the correlation, 0.72 without
it, and 0.97 with its sign the wrong way round (I had the sign as a switch
in a scratch run to check the derivation).

Then the slow-drag runs again (experiments/gyro_offset.py, 100 seeds,
600 s, track-following drag from 60 s, CUSUM 0.5 / 10.5). The walk value
1.1e-4 rad/s per sqrt(s) is an assumption: 10 K in 10 min at 0.015 deg/s
per K. The simulated offset does not drift.

```
filter               rate m/s    FA/h  found  delay s  b err 60 s  b err end  (deg/s)
4 states, no offset      none     0.5
4 states, no offset      0.05           0.84     35.0
4 states, no offset      0.10           1.00     15.6
4 states, no offset      0.20           1.00      7.6
4 states                 none 32462.1
5 states, no walk        none     0.4                       0.011     0.0003
5 states, no walk        0.05           0.68    141.6
5 states, no walk        0.10           1.00     79.5
5 states, no walk        0.20           1.00     12.0
5 states, walk           none     0.4                       0.012     0.0099
5 states, walk           0.05           0.11    104.7
5 states, walk           0.10           0.22    190.8
5 states, walk           0.20           0.88     14.4
```

The offset state hurts detection. A sideways drag needs the filter's
heading to turn by atan(rate / speed) to follow the spoofed track (notes
11-22). Without an offset state only the GNSS updates on psi can do that.
With one, the filter can also explain the turn as a change in the offset.
Scratch check on 5 seeds at 0.1 m/s: the offset estimate moves by -0.04
to -0.11 deg/s in the first 30 s of the attack compared with the same
seed run clean, which turns the heading left by a degree or two over that
time, towards the drag. With no walk the offset variance keeps shrinking,
so the estimate settles back and the drag is still found, only later
(15.6 s -> 79.5 s at 0.1 m/s). With the walk the offset stays free to move
and 0.1 m/s gets through on 78 % of runs.

So the walk value matters a lot and I have no measurement behind mine.
The attack here starts at 60 s, when the offset is known to 0.011 deg/s;
a later start with no walk would probably look like the four-state case,
not tried. Temperature (or a model of offset against temperature) as an
input would let the walk be much smaller. A heading reference
(magnetometer) is still the real fix for both problems.

## 2026-11-24

Magnetometer heading as a fourth measurement in the gyro filter
(experiments/magnetometer.py). Same set-up as the walk case of 11-23:
1 deg/s gyro offset in the data, five-state filter with the assumed
1.1e-4 rad/s per sqrt(s) walk, track-following sideways drag from 60 s,
600 s runs, 100 seeds, CUSUM 0.5 / 10.5 on every innovation column.

Magnetometer noise from the BMM150 datasheet (BST-BMM150-DS001-05
rev. 1.4, page 8): 0.6 uT rms per axis in the regular preset, which runs
at 10 Hz, the filter rate. The horizontal field of 25 uT is my
assumption. Heading sd 0.6 / 25 = 0.024 rad (1.4 deg) per sample.

```
filter               rate m/s    FA/h  found  delay s
gyro only                none     0.4
gyro only                0.02           0.06     61.7
gyro only                0.05           0.11    104.7
gyro only                0.10           0.22    190.8
+ magnetometer           none     0.7
+ magnetometer           0.02           0.97     78.5
+ magnetometer           0.05           1.00     25.2
+ magnetometer           0.10           1.00     13.1
+ mag, 2 uT offset       none  6065.2
+ mag, 2 uT offset       0.02           1.00      0.3
+ mag, 2 uT offset       0.05           1.00      0.3
+ mag, 2 uT offset       0.10           1.00      0.3
```

The gyro-only rows match 11-23, so the baseline reproduces. With a clean
magnetometer the gap closes: 0.1 m/s goes from 0.22 to all runs, and even
0.02 m/s, which ended 11 m off unnoticed on 11-22, is found on 97 % of
runs after a median 79 s. The heading can no longer turn onto the
spoofed track, because every degree it turns shows up in the heading
innovation. False alarms 0.7/h against 0.4/h; 1.6 h of clean data each,
so I would not read much into the difference.

The last case is the catch. The same datasheet page gives +-2 uT zero-B
offset after calibration, and a 2 uT body-frame offset on the forward
axis puts 3 to 4.6 deg of heading error on these runs (they mostly head
east-north-east, where that offset does the most; scratch check on 5
seeds). The filter is told the readings only have white noise, so it
follows the biased heading (filter heading 3.2 to 4.0 deg off, 3 seeds)
and at 2 m/s that is about 0.14 m/s of apparent sideways motion against
the fixes: the across-track column alarms over a thousand times a run
and the heading column almost never. 6065 alarms an hour, and the
"found" rows with 0.3 s delay are just those false alarms.

So an uncalibrated-looking residual of the size Bosch quotes after their
own calibration looks exactly like the attack. The magnetometer is only
useful if the remaining offset is either much smaller than 2 uT or in the
filter. A hard-iron offset as two more states is the obvious next step,
but it is observable only while the vehicle turns, and on these mostly
straight runs a slow drag could probably be absorbed into it the same way
it was absorbed into the gyro offset. Not tried yet.

## 2026-11-26

Two ways to deal with the 2 uT hard-iron offset from 11-24
(experiments/hard_iron.py). Same data and settings as magnetometer.py:
1 deg/s gyro offset estimated with the assumed walk, 2 uT on the forward
axis, 600 s runs, 100 seeds, CUSUM 0.5 / 10.5 on every column.

- inflated sd: the heading row sd raised from 0.024 rad to
  hypot(0.6, 2) / 25 = 0.084 rad, nothing else changed.
- offset states: forward and left offset as two constant states, prior sd
  2 uT each, heading row through mag_heading_model (the exact atan2 of the
  offset reading, linearised at the prediction).
- states, no offset: the same filter on data without an offset, to see
  what carrying the states costs by itself.

```
filter               rate m/s    FA/h  found  delay s
white noise only         none  6065.2
white noise only         0.02           1.00      0.3
white noise only         0.05           1.00      0.3
white noise only         0.10           1.00      0.3
inflated sd              none   768.9
inflated sd              0.02           1.00      2.2
inflated sd              0.05           1.00      2.3
inflated sd              0.10           0.92      2.2
offset states            none     0.5
offset states            0.02           0.25    337.1
offset states            0.05           0.74     58.7
offset states            0.10           0.99     18.0
states, no offset        none     0.5
states, no offset        0.02           0.28    332.1
states, no offset        0.05           0.75     61.2
states, no offset        0.10           0.99     17.8
```

The first block reproduces 11-24. Inflating the sd is not enough: 769
false alarms an hour, and the "found" rows are those false alarms again
(delays of about 2 s). The offset is constant for a given heading, so a
larger white-noise sd only lowers its weight; the filter still follows a
biased heading. I did not try a larger sd, since it would throw away the
reason for having the magnetometer.

The offset states fix the false alarms (0.5/h, back to the clean
magnetometer's 0.7/h within what 1.6 h of data can tell). The offset is
learned well on clean runs: scratch check on 20 seeds, error at 600 s
0.00 +- 0.03 uT forward and -0.01 +- 0.05 uT left. On these runs the
heading wanders 36 to 106 deg over the 10 minutes (5 seeds), so there are
enough turns.

The cost is what I expected on 11-24: the drag hides partly in the new
states. Found fraction and delay at 0.02 / 0.05 / 0.1 m/s go from
0.97 (79 s) / 1.00 (25 s) / 1.00 (13 s) with a perfectly calibrated
magnetometer to 0.25 (337 s) / 0.74 (59 s) / 0.99 (18 s). The last block
shows that is all from carrying the states, not from the offset in the
data. Same 20-seed scratch check under the attack: the forward offset
estimate ends 0.17 +- 0.08 uT low at 0.02 m/s and 0.42 +- 0.21 uT low at
0.05 m/s, so the filter explains part of the sideways pull as offset. That
is still far better than the gyro alone (0.06 / 0.11 / 0.22).

So the offset states are the right default when the calibration is not
trusted to well under 2 uT. A tighter prior (a better calibration) should
move the result back towards the clean case; not run yet. Run time about
14 min.

## 2026-11-27

`spoofdet` command for CSV logs (src/spoofdet/cli.py). `detect` runs the
five-state gyro filter, plus magnetometer and hard-iron states when the
mag columns are there, CUSUM drift 0.5 / threshold 10.5 on all columns,
and groups alarms less than 30 s apart into intervals. `simulate` writes
a 10 Hz log in the same format. Defaults are the hard_iron.py "offset
states" case. CSV at 6 significant figures changes the innovations by at
most 0.003 sd against the in-memory arrays (seeds 0 and 4), same alarms.

First clean log (seed 0) gave 3 alarms in 10 min, which looked far too
many for ~0.5/h. Checked: the same filter on the arrays drawn in
hard_iron.py's order gives the same alarms as the experiment (1 in 30
seeds), and in the simulate subcommand's order 6 in 30 seeds (seeds 0, 4,
7). Only the draw order differs, so this is seed luck: 7 alarms in 9.9 h,
0.7/h. A 10 min clean log alarms now and then, so the output has to be
read as trains of alarms, not single ones.

0.1 m/s track-following drag, seed 0: first attack alarm at 84 s (24 s
after onset), then 164 alarms to the end, almost all on the across
column, in three intervals: the CUSUM goes quiet for 40 s and 94 s in
between at a 30 s merge gap. 2 s per 10 min log.

Correction: the 11-24 and 11-26 entries say 1.6 h of clean data per
magnetometer case. It is 16.5 h (100 seeds x 595 s). HOW_IT_WORKS fixed.

## 2026-11-28

Tighter hard-iron prior (experiments/hard_iron_prior.py, 100 seeds,
about 18 min). Prior sd and forward offset in the data shrink together,
plus one mismatched case:

```
case                    rate m/s    FA/h  found  delay s      fwd err uT
prior 2, offset 2           none     0.5                   -0.00 +- 0.02
prior 2, offset 2           0.02           0.25    337.1   -0.16 +- 0.12
prior 2, offset 2           0.05           0.74     58.7   -0.41 +- 0.30
prior 2, offset 2           0.10           0.99     18.0   -0.81 +- 0.61
prior 1, offset 1           none     0.5                   -0.00 +- 0.02
prior 1, offset 1           0.02           0.28    286.9   -0.16 +- 0.12
prior 1, offset 1           0.05           0.74     50.1   -0.41 +- 0.29
prior 1, offset 1           0.10           0.99     18.0   -0.82 +- 0.59
prior 0.5, offset 0.5       none     0.6                   -0.00 +- 0.02
prior 0.5, offset 0.5       0.02           0.29    327.1   -0.17 +- 0.12
prior 0.5, offset 0.5       0.05           0.74     48.9   -0.41 +- 0.29
prior 0.5, offset 0.5       0.10           0.99     17.8   -0.82 +- 0.58
prior 0.5, offset 2         none     0.7                   -0.00 +- 0.02
prior 0.5, offset 2         0.02           0.27    327.0   -0.17 +- 0.12
prior 0.5, offset 2         0.05           0.73     49.9   -0.41 +- 0.30
prior 0.5, offset 2         0.10           1.00     17.5   -0.82 +- 0.60
```

The first block reproduces 11-26 (0.25 / 0.74 / 0.99, and the 0.42 uT
low estimate under 0.05 m/s on 20 seeds, here 0.41 on 100). I expected the
0.5 uT prior to move the result towards the calibrated magnetometer's
0.97 / 1.00 / 1.00. It does not: found fractions stay within 0.04 and
the delays within about 10 s, while the offset estimate is pulled by the
same 0.16 / 0.41 / 0.82 uT in every case, about 8 uT per m/s.

Why: by the time the attack starts the turns have already beaten the
prior. Scratch check on 5 seeds, forward error on a clean run at 10 s /
30 s / 60 s: prior 2 up to 1.22 / 0.44 / 0.21 uT, prior 0.5 up to
0.57 / 0.21 / 0.08. So the prior only matters in the first half minute,
and an attack that starts at 60 s meets a filter whose offset belief
comes from the data either way. The mismatched case (0.5 uT prior, 2 uT
real) also learns its offset before 60 s and only costs a little in
false alarms (0.7/h, a handful of alarms in 16.5 h, can't separate it
from 0.5).

So a better calibration does not help against this attacker; what lets
the drag in is that the offset state stays free to move after it has
been learned. Next thing to try: freeze the offset (stop updating those
states, or give them a floor that tightens with time) once it has
settled, and see whether that recovers the calibrated-magnetometer
numbers, and what it costs if the offset does change later.

## 2026-11-29

Holding the hard-iron offset once learned (hard_iron_hold_s in
run_gnss_odo_gyro_filter, experiments/hard_iron_hold.py, 100 seeds,
about 16 min). From the hold time the two offset states get no gain, but
their covariance stays in P (a Schmidt-Kalman update). 2 uT forward
offset, 2 uT prior, attack from 60 s. For the clean rows, "found" is the
fraction of seeds with any alarm after 60 s, i.e. what an attack scores
by chance; I added that column after the first try showed how many
clean alarms the hold gives.

```
case                   rate m/s    FA/h hdg FA/h  found  delay s      fwd err uT
free                       none     0.5      0.1   0.07            -0.00 +- 0.02
free                       0.02                    0.25    337.1   -0.16 +- 0.12
free                       0.05                    0.74     58.7   -0.41 +- 0.30
free                       0.10                    0.99     18.0   -0.81 +- 0.61
hold 60 s                  none    36.7     36.2   0.55            +0.03 +- 0.17
hold 60 s                  0.02                    0.69    156.9   +0.03 +- 0.17
hold 60 s                  0.05                    0.97     40.7   +0.03 +- 0.17
hold 60 s                  0.10                    1.00     16.3   +0.03 +- 0.17
hold 120 s                 none     5.4      4.9   0.15            -0.00 +- 0.11
hold 120 s                 0.02                    0.43    298.9   -0.07 +- 0.20
hold 120 s                 0.05                    0.82     64.2   -0.17 +- 0.42
hold 120 s                 0.10                    0.99     18.0   -0.33 +- 0.82
free, step 1 uT            none   342.2     12.9   0.98            -0.75 +- 0.51
hold 60 s, step 1 uT       none   359.6    223.7   1.00            -0.97 +- 0.17
```

The free rows reproduce 11-26 and 11-28. Holding at 60 s does stop the
drag from pulling the offset (the end error is the same with and without
an attack), and 0.05 m/s is found on 0.97 of runs instead of 0.74. But
the clean runs now alarm 36.7 times an hour, nearly all on the heading
column, and 0.55 of clean seeds alarm after 60 s, so most of the 0.69 at
0.02 m/s is chance. Holding at 120 s is in between: 5.4/h, chance 0.15,
and only a small gain (0.43 / 0.82 / 0.99), since the drag has a minute
to pull the offset before the hold.

Why the false alarms: at 60 s the held forward offset is still off by
0.17 uT sd. That error is constant, so the heading innovation it causes
leans the same way for as long as the vehicle keeps a heading. The
consider covariance puts the right variance into S, and the mean NIS
stays near 4 (unit test), but the CUSUM adds up the lean over time, which
is what it is built to do. Scratch check, 20 clean seeds held at 60 s:
11 have no heading alarm, and seed 19 (forward error 0.42 uT, the largest)
has 20 of the 35.

The step rows are the cost I expected to find for the hold: the real
offset goes from 2 to 3 uT at 300 s. The free filter cannot follow it
either. Its offset covariance has shrunk to nothing by then (no process
noise on the offset), it learns about a quarter of the step, and it
alarms 342 times an hour, almost all off the heading column. Holding moves
the alarms onto the heading column (224 of 360 an hour). Either way a
change in the magnetometer offset shows up as a stream of alarms,
which is arguably right, but the alarm does not say whether the fault is
a magnet or a spoofer.

So the hold is a trade, not a fix, and the default stays free. Neither
version gets near the calibrated magnetometer's 0.97 / 1.00 / 1.00 at
0.7/h. Left open: a heading-column CUSUM drift raised to cover the held
error, and a small random walk on the offset so it can follow a real
change.

## 2026-11-30

First learned detector (spoofdet/learned.py,
experiments/learned_vs_cusum.py, about 4 min on 4 cores). Features: the
mean and mean square of each of the four track-frame innovation columns
over the last 30 s (300 steps). Logistic regression, IRLS, L2 penalty
1e-3. Same filter as the free hard-iron case of 11-26, since that is
where the CUSUM is weakest. Trained on seeds 1000-1099: clean runs, and
left sideways drags at 0.05 and 0.1 m/s labelled as attack from 30 s
after onset (one window), every 10th step. Threshold: the lowest on a
0.05 grid whose alarm rate on 100 clean calibration seeds (2000-2099) is
no higher than the CUSUM's on the same seeds (0.79/h). Tested on seeds
0-99 with three attacks it never saw.

```
weights on window means:   along +0.55  across +0.35  speed +0.01  heading +0.07
weights on mean squares:   along +0.03  across +2.38  speed -0.00  heading +0.10
intercept +1.09, threshold 2.30
calibration budget 0.79 alarms/h (CUSUM on clean seeds)

attack                          CUSUM                  learned
                 FA/h  found  delay s     FA/h  found  delay s
none              0.5   0.07               0.1   0.01
left 0.02 m/s           0.25    337.1            0.17    378.4
left 0.05 m/s           0.74     58.7            0.50    108.8
left 0.1 m/s            0.99     18.0            0.96     31.5
right 0.05 m/s          0.72     57.8            0.39    355.2
along 0.1 m/s           1.00     13.8            1.00     21.2
jump 5 m                1.00      0.3            0.99      1.0
```

The CUSUM rows repeat hard_iron.py. The learned model is worse on every
attack, including the two it was trained on, and slower on all of them.
On test seeds it also came out quieter than the CUSUM (0.1/h against
0.5/h), though both were set to the same budget on the calibration
seeds. That is 8 alarms against 2 in 16.5 h, too few to say the rates
differ, but it leans the comparison slightly against the model.

Why it loses, as far as I can tell: the fit is to the bulk of the two
classes, and the alarm threshold sits in the far tail of the clean
scores. The clean median logit is 0.25, its 99.9th percentile 2.1;
only 0.14 of the attack training windows score above 2.5 (scratch run,
first threshold grid of 0.25). Most of the attack windows a 0.05 m/s
drag produces look like clean ones, so the regression spends its
weights on separating the easy windows, and nothing in the loss asks
for a low clean tail. The weight lands on the across mean square rather
than the across mean, which also makes it nearly blind to direction:
the right-side drag, never seen in training, is found on 0.39 of runs
against 0.50 for the left one, after 355 s instead of 109 s. A 30 s
window also caps how fast it can react, which shows in the 21 s and 31 s
delays where the CUSUM takes 14 s and 18 s.

The first threshold grid (steps of 0.25) jumped from 1.03/h at 2.25 to
0.36/h at 2.5 and gave a stricter threshold than the budget needed; the
table above is with the 0.05 grid.

Next for the learned detector: train toward the operating point instead
of the bulk (weight the clean tail, or fit on clean data only and score
by likelihood, a Gaussian on the window features), give it the signed
across and heading means only so it cannot fold left and right together,
and try the CUSUM statistics themselves as features.

## 2026-12-01

Clean-only Gaussian on the window features (fit_clean_gaussian in
spoofdet/learned.py, experiments/clean_gaussian.py, about 4.5 min on 4
cores). Yesterday's guess was that the logistic model lost because it
fits the bulk of the classes while the threshold lives in the clean
tail. This model is fitted to clean windows only (training seeds
1000-1099, from 35 s on, every 10th step) and scores a window by its
squared Mahalanobis distance, so it never sees an attack and the signed
means keep left and right apart. Same filter, seeds, budget and
threshold rule as learned_vs_cusum.py; the CUSUM and logistic columns
reproduce yesterday's table exactly.

```
calibration budget 0.79 alarms/h (CUSUM on clean seeds)
logistic     threshold 2.30
G means 30s  threshold 25.60
G m+sq 30s   threshold 33.80
G means 60s  threshold 23.40

                         CUSUM       logistic    G means 30s     G m+sq 30s    G means 60s
attack            found  delay   found  delay   found  delay   found  delay   found  delay
none (FA, fnd)     0.5/h  0.07    0.1/h  0.01    0.9/h  0.02    1.0/h  0.03    1.8/h  0.12
left 0.02 m/s      0.25  337.1    0.17  378.4    0.52  148.3    0.46  133.1    0.70   68.7
left 0.05 m/s      0.74   58.7    0.50  108.8    0.98   31.7    0.95   33.8    0.99   36.6
left 0.1 m/s       0.99   18.0    0.96   31.5    1.00   19.9    1.00   20.2    1.00   23.4
right 0.05 m/s     0.72   57.8    0.39  355.2    0.99   31.9    0.99   33.7    0.99   38.6
along 0.1 m/s      1.00   13.8    1.00   21.2    1.00   17.6    1.00   17.7    1.00   20.4
jump 5 m           1.00    0.3    0.99    1.0    1.00    2.7    1.00    1.2    1.00    4.9
```

The Gaussian on the 30 s window means is the first detector that beats
the CUSUM on the slow drags with the hard-iron states in the filter:
0.05 m/s found on 0.98 of runs after a median 32 s (CUSUM 0.74, 59 s),
0.02 m/s on 0.52 (0.25), and the right-hand drag as well as the left
(0.99 against 0.72). It is slower on the fast attacks, 2.7 s for the
5 m jump against 0.3 s, since one jump step moves a 30 s mean by only
1/300 of its size; the CUSUM is still the better detector there. Its
test false alarm rate is 0.9/h against the CUSUM's 0.5/h (15 alarms
against 8 in 16.5 h); both were set to 0.79/h on the calibration seeds,
so I read the two as the same budget, but the margin over the CUSUM is
not as large as the found column alone suggests.

Why it beats the CUSUM, as far as I can tell: the CUSUM drift of 0.5 sd
throws away any lean smaller than half a standard deviation per step,
and a slow drag that the offset states half absorb leans by less than
that. A 30 s mean has no such floor; its cost is the window delay. I
have not checked this against the per-column leans.

Adding the mean squares changes little (0.95 at 0.05 m/s, faster on the
jump). The 60 s window finds more of the 0.02 m/s drags (0.70 after
69 s) but came out at 1.8 alarms/h on the test seeds against 0.79 on
the calibration seeds, so its threshold is not pinned down by 100 clean
calibration runs; probably because a 60 s window gives half as many
independent windows in the tail. Its found column is not comparable
until that is fixed.

Next: run the 30 s Gaussian and the CUSUM side by side (alarm on
either, budget split between them), since each wins where the other
loses, and calibrate the 60 s window on more clean seeds.

## 2026-12-02

CUSUM and the 30 s clean Gaussian run together, alarm when either one
alarms (experiments/either_alarm.py, about 4 min on 4 cores). The
budget the CUSUM spends alone on the calibration seeds (0.79/h) is split:
the CUSUM's threshold is raised on a 0.5 grid until its own calibration
rate fits its share, and the Gaussian's the same way with the rest.

```
calibration budget 0.79 alarms/h (CUSUM at 10.5)
G alone: threshold 25.6
either, CUSUM share 0.25: CUSUM threshold 11.5, G threshold 27.5, calibration rate 0.73/h
either, CUSUM share 0.5: CUSUM threshold 11.5, G threshold 28.7, calibration rate 0.54/h
either, CUSUM share 0.75: CUSUM threshold 11.0, G threshold 31.1, calibration rate 0.61/h

                         CUSUM          G 30s    either 0.25     either 0.5    either 0.75
attack            found  delay   found  delay   found  delay   found  delay   found  delay
none (FA, fnd)     0.5/h  0.07    0.9/h  0.02    1.5/h  0.04    1.1/h  0.04    1.1/h  0.05
left 0.02 m/s      0.25  337.1    0.52  148.3    0.49  123.2    0.46  133.1    0.40  149.2
left 0.05 m/s      0.74   58.7    0.98   31.7    0.97   32.4    0.95   32.9    0.95   33.8
left 0.1 m/s       0.99   18.0    1.00   19.9    1.00   18.0    1.00   18.4    1.00   18.1
right 0.05 m/s     0.72   57.8    0.99   31.9    0.98   33.2    0.98   33.4    0.98   35.1
along 0.1 m/s      1.00   13.8    1.00   17.6    1.00   14.2    1.00   14.2    1.00   13.9
jump 5 m           1.00    0.3    1.00    2.7    1.00    0.4    1.00    0.4    1.00    0.3
```

The pair does what I hoped on the attacks: with half the budget each,
the 5 m jump is back to 0.4 s (Gaussian alone 2.7 s) and the slow drags
lose little against the Gaussian alone (0.05 m/s found on 0.95 of runs
against 0.98, right drag 0.98 against 0.99). The along-track drag is
found at the CUSUM's speed too (14.2 s against 17.6).

The false alarm side is less clean. On the calibration seeds every split
comes in under the 0.79/h budget (0.54 to 0.73). Part of that is the
coarse CUSUM threshold grid leaving some of its share unspent. Shares
0.25 and 0.5 landed on the same CUSUM threshold, 11.5: 11.0 is over the
half share and 11.5 is under the quarter, because the CUSUM's
calibration alarms are a handful (13 in 16.5 h at 10.5) and its rate
falls in steps. On the test seeds the pair alarms 1.1/h at the 0.5 and
0.75 shares, against 0.9/h for the Gaussian alone and 0.5/h for the
CUSUM alone, all set against the same 0.79/h. These are 8 to 25 alarms
each in 16.5 h, so the gap between 0.9 and 1.1 is within what more seeds
could move, but the calibration-to-test gap is the same direction for
every Gaussian threshold so far.

Where this leaves the comparison: the 0.5 share is the best single
setting, nearly the Gaussian's slow-drag numbers with the CUSUM's jump
delay, at a test rate about 40 % over the budget. Before quoting it as
the result, the thresholds need more clean calibration seeds; that is
the same fix the 60 s window was waiting for, so both go together.

## 2026-12-03

Thresholds set again on more clean calibration seeds
(experiments/calibration_size.py, about 8 min on 4 cores). Calibration
seeds 2000-2499, of which the first 100 are the ones used so far; the
clean test set is seeds 0-99 plus 3000-3399, 500 runs, 82.6 h. Budget is
the CUSUM at 10.5 on whichever calibration set is in use. The "either"
CUSUM grid is 0.25 now instead of 0.5, which is why its 100-seed CUSUM
threshold is 11.25 and not 11.5 as on 12-02.

```
clean test: 500 seeds, 82.6 h after the 5 s start

calib seeds detector   thresholds                    budget   calib    test  alarms
100         CUSUM      CUSUM 10.50                   0.79/h  0.79/h  1.00/h      83
100         G 30s      G 30s 25.6                    0.79/h  0.79/h  0.97/h      80
100         G 60s      G 60s 23.4                    0.79/h  0.67/h  2.60/h     215
100         either 0.5 CUSUM 11.25, G 30s 28.7       0.79/h  0.67/h  0.99/h      82
500         CUSUM      CUSUM 10.50                   0.99/h  0.99/h  1.00/h      83
500         G 30s      G 30s 26.2                    0.99/h  0.99/h  0.88/h      73
500         G 60s      G 60s 27.3                    0.99/h  0.99/h  0.77/h      64
500         either 0.5 CUSUM 11.25, G 30s 31.4       0.99/h  0.96/h  0.88/h      73

attacks, thresholds from 500 calibration seeds, test seeds 0-99
                         CUSUM          G 30s          G 60s     either 0.5
attack            found  delay   found  delay   found  delay   found  delay
left 0.02 m/s      0.25  337.1    0.51  142.1    0.54   91.2    0.37  200.8
left 0.05 m/s      0.74   58.7    0.97   31.8    0.99   40.2    0.93   33.7
left 0.1 m/s       0.99   18.0    1.00   20.1    1.00   25.2    1.00   18.4
right 0.05 m/s     0.72   57.8    0.99   32.4    0.99   42.4    0.97   35.2
along 0.1 m/s      1.00   13.8    1.00   17.8    1.00   21.6    1.00   14.1
jump 5 m           1.00    0.3    1.00    2.8    1.00    4.9    1.00    0.4
```

I had read the calibration-to-test gap as a Gaussian problem. It was
mostly the calibration seeds: the CUSUM, whose threshold is fixed, alarms
1.00/h on the 500 test seeds against 0.79/h on calibration seeds
2000-2099, so those 100 runs were quiet and set a low budget for
everyone. The 0.5/h the CUSUM showed on test seeds 0-99 was the opposite
draw. On 500 seeds the 30 s Gaussian came out at the budget even with
the 100-seed threshold (0.97 against a true rate near 1.0).

The 60 s window is the exception and really did need the seeds: 23.4 on
100 seeds gives 2.60/h, 27.3 on 500 gives 0.77/h. A 60 s window has half
as many independent windows per run, so its calibration tail is thinner.

With the 500-seed thresholds everything sits at or under its budget on
test (0.77 to 1.00/h). The 60 s Gaussian is the best on the slowest drag
(0.02 m/s found on 0.54 after a median 91 s, 30 s window 0.51 after
142 s) and pays everywhere else, 4.9 s on the jump. The half split keeps
the jump at 0.4 s but loses some of the slowest drag (0.37 against 0.51)
at this budget.

Next: put the CUSUM, 30 s Gaussian, 60 s Gaussian and the half split,
all on 500-seed thresholds, into the one comparison table the definition
of done asks for, with the per-step chi-square gate as the baseline row,
and a figure from a script.

## 2026-12-04

All detectors in one table (experiments/detector_table.py, about 5.5 min
on 4 cores), with the per-step chi-square gate on the 4-dof NIS added as
the baseline. Every threshold is set on calibration seeds 2000-2499 to
the CUSUM's rate there (0.99/h). The gate counts one alarm per excursion
of the NIS above its threshold, like the Gaussians, and lands at 26.4,
a per-step P_fa of 2.6e-5. Clean rates on the 500 test seeds (83 h),
attacks on test seeds 0-99:

```
                          gate          CUSUM          G 30s          G 60s     either 0.5
clean, 83 h        0.97/h   80    1.00/h   83    0.88/h   73    0.77/h   64    0.88/h   73
attack            found  delay   found  delay   found  delay   found  delay   found  delay
left 0.02 m/s      0.15  235.1    0.25  337.1    0.51  142.1    0.54   91.2    0.37  200.8
left 0.05 m/s      0.20  252.0    0.74   58.7    0.97   31.8    0.99   40.2    0.93   33.7
left 0.1 m/s       0.37  320.8    0.99   18.0    1.00   20.1    1.00   25.2    1.00   18.4
right 0.05 m/s     0.19  206.2    0.72   57.8    0.99   32.4    0.99   42.4    0.97   35.2
along 0.1 m/s      1.00   82.2    1.00   13.8    1.00   17.8    1.00   21.6    1.00   14.1
jump 5 m           0.83    1.0    1.00    0.3    1.00    2.8    1.00    4.9    1.00    0.4
```

The four columns other than the gate repeat 12-03 exactly, which checks
the reuse of calibration_size.py and the change to learned_vs_cusum.py
(filter_run now returns the NIS as well).

The gate is at chance on the sideways drags. At 0.97/h, false alarms
alone would put an alarm in 1 - exp(-0.97 * 540 / 3600) = 0.14 of runs
over the 540 s after onset, and it finds 0.02 and 0.05 m/s on 0.15 and
0.20. Even 0.1 m/s is only 0.37. A slow drag never makes one step's
NIS large; it is the same reason the first GNSS-only filter missed a
1 m/s drag-off (11-18), now with more sensors. It finds the 0.1 m/s
drag along the track on every run, but after 82 s against 14 s for the
CUSUM, and misses the 5 m jump on 17 of 100 runs: with the free offset
states and the gyro offset in the filter, 5 m against 1.5 m GNSS noise
is not always past a gate set at one alarm an hour.

figures/detection_by_time.png plots, for 0.02 and 0.05 m/s to the left,
the fraction of runs with an alarm by each time after onset, with the
false-alarm-only curve as a dashed line. Read off the plot: at
0.05 m/s the three Gaussian-based detectors reach 0.8 about a minute
after onset, while the CUSUM is still under 0.6 at 200 s. At 0.02 m/s the 60 s Gaussian
leads all the way, and the gate follows the dashed line.

First figure attempt had the legend over the gate and dashed lines in
the right panel; moved it to the empty top left of the left panel. The
table was identical on all three runs.

Next: the definition of done still needs the CLI on logs at mixed
rates, cited u-blox M8 GNSS noise, wheel slip and LiDAR. For the
detectors, an attacker who ramps the rate up slowly is the obvious
case not yet in the table.

## 2026-12-05

GNSS at a lower rate than the wheel and gyro. The gyro filter now skips
a missing fix, speed or magnetometer row (NaN) and updates on what is
there, and `spoofdet detect` takes logs with empty GNSS and magnetometer
cells between readings. First try at 1 Hz in a unit test: the 5 s start
window holds five fixes and the heading sd came out at 0.34 rad, over
the 0.2 limit, so the filter refused to start. The CLI's default start
window is now 5 s or 10 fix intervals, whichever is longer.

experiments/gnss_rate.py (about 4 min on 4 cores): `spoofdet simulate`
logs, fixes kept on every row, every 2nd or every 10th, then `spoofdet
detect` with its defaults. 100 seeds of 600 s, attacks from 60 s.

```
GNSS rate | clean alarms/h | found (median delay s) per attack
          |                | drag-across 0.02 | drag-across 0.05 | drag-across 0.1 | jump 5
    10 Hz |  0.97 (16.5 h) | 0.34 (204.7) | 0.71 (58.4) | 0.98 (16.7) | 1.00 (0.3)
     5 Hz |  0.73 (16.5 h) | 0.31 (283.6) | 0.70 (64.8) | 0.99 (21.4) | 1.00 (0.7)
     1 Hz |  0.61 (16.4 h) | 0.25 (299.0) | 0.60 (164.8) | 0.96 (44.0) | 1.00 (3.0)
```

Same threshold (10.5) at every rate, so the lower rates alarm less and
detect later. 0.1 m/s takes 44 s at 1 Hz against 17 s at 10 Hz. Over the
first 100 s of a 0.1 m/s drag the scaled across innovation leans 0.62
on average at 1 Hz and 0.52 at 10 Hz (5 seeds, scratch, from `--out`):
a little larger per fix, but with ten times fewer fixes the CUSUM
gains less. The 0.02 m/s fractions are close to what false alarms alone
give (0.14 at 1/h over 540 s). These are not the detector_table.py
numbers: the CLI's simulate draws its noise in its own order, so the
seeds give different runs, though the 10 Hz clean rate (0.97/h) is
close to the 1.00/h from calibration_size.py.

Run twice (the second after removing an unused count from the script),
identical tables.

Next: a CUSUM threshold per GNSS rate set on clean logs to the same
budget, to see how much of the 1 Hz delay that buys back.

## 2026-12-06

A CUSUM threshold per GNSS rate. experiments/gnss_rate_threshold.py
sets the budget as the 10 Hz clean rate at 10.5 on 500 calibration logs
(seeds 2000-2499, 83 h): 1.05/h. Each rate gets the lowest threshold on
a 0.25 grid that stays within it on the same logs: 10.5 at 10 Hz, 10.25
at 5 Hz, 9.75 at 1 Hz. Then 500 clean test logs (seeds 0-99 and
3000-3399) and the gnss_rate.py attacks on seeds 0-99.

```
rate  | threshold | clean/h | drag-across 0.02 | 0.05 | 0.1 | jump 5
10 Hz |     10.50 |    1.08 | 0.34 (204.7) | 0.71 (58.4) | 0.98 (16.7) | 1.00 (0.3)
 5 Hz |     10.50 |    0.85 | 0.31 (283.6) | 0.70 (64.8) | 0.99 (21.4) | 1.00 (0.7)
 5 Hz |     10.25 |    1.14 | 0.31 (283.6) | 0.72 (55.4) | 0.99 (21.0) | 1.00 (0.6)
 1 Hz |     10.50 |    0.62 | 0.25 (299.0) | 0.60 (164.8) | 0.96 (44.0) | 1.00 (3.0)
 1 Hz |      9.75 |    1.27 | 0.32 (296.6) | 0.66 (152.0) | 0.97 (41.0) | 1.00 (3.0)
```

The 10.5 rows match gnss_rate.py to the decimal, which checks that the
script runs the same logs. Matching the budget buys back very little:
the 0.1 m/s drag at 1 Hz goes from 44 s to 41 s, the 0.05 m/s from
165 s to 152 s, against 17 s and 58 s at 10 Hz. So the 1 Hz delay comes
from summing fewer position innovations, not from the threshold. The
1 Hz test rate (1.27/h) also lands over the 1.05/h budget, the same
calibration-versus-test gap seen on 12-03, here with 9.75 sitting on a
steep part of the curve (1.03/h at 9.75, 1.33/h at 9.50 on calibration).

Kept the CLI default at 10.5 for every rate and wrote the 1 Hz figures
into its help text. A lower threshold at 1 Hz is a small gain bought
with a less certain false alarm rate.

The full run took 27 min on 4 cores; most of it is the CUSUM loop
repeated over 17 thresholds on each clean log.

Next: what would help 1 Hz is a smaller drift on the along and across
columns, since each fix leans further than a 10 Hz one; try 0.25 and
0.35 with thresholds set the same way.


## 2026-12-07

Smaller CUSUM drift on the along and across columns at 1 Hz.
`cusum` now takes a drift per column. experiments/drift_1hz.py keeps
0.5 on speed and magnetometer and tries 0.5, 0.35 and 0.25 on the two
position columns. Budget as on 12-06 (10 Hz, drift 0.5, threshold 10.5
on calibration seeds 2000-2499): 1.05/h. Lowest threshold on a 0.25
grid within it, per drift, on 1 Hz logs from the same seeds.

```
drift | threshold | clean/h | drag-across 0.02 | 0.05 | 0.1 | jump 5
 0.50 |      9.75 |    1.27 | 0.32 (296.6) | 0.66 (152.0) | 0.97 (41.0) | 1.00 (3.0)
 0.35 |     11.00 |    0.94 | 0.45 (256.0) | 0.87 (92.0) | 0.99 (35.0) | 1.00 (3.0)
 0.25 |     13.50 |    1.03 | 0.49 (213.0) | 0.94 (73.0) | 1.00 (34.5) | 1.00 (4.0)
```

Calibration rates at the chosen thresholds: 1.03, 0.85, 0.99 per hour.
The drift 0.5 row matches gnss_rate_threshold.py exactly, which checks
that the same logs are used. Before the full run, the one-pass CUSUM
over all thresholds in the script was compared with spoofdet.cusum on
three logs (1 Hz clean, 1 Hz drag, 10 Hz clean) at three thresholds
each; the alarms were identical.

This is what the threshold change on 12-06 did not do: 0.05 m/s goes
from 0.66 to 0.94 of runs and the median delay halves. 0.1 m/s gains
less (41 s to 35 s); it was already found on almost every run. The jump is 1 s slower at 0.25,
since it is over after a few large fixes and the threshold is now 13.5
instead of 9.75. The 0.02 m/s fractions are now above what false alarms
alone give (about 0.14).

The curve is steep at 0.25 too (1.26/h at 13.25, 0.99/h at 13.5 on
calibration), so the test rate depends on the grid step; here it held.

Running all 57 thresholds in one pass made this 8 min on 4 cores, most
of it the filter.

Not done: the same drift change at 10 Hz, and a CLI option for the
position drift.

## 2026-12-09

The position-column drift from 12-07, at 10 Hz. experiments/drift_10hz.py
reuses drift_1hz.py with 10 Hz logs: same budget (1.05/h, drift 0.5 at
threshold 10.5 on calibration seeds 2000-2499), same grid, test and
attack seeds.

```
drift | threshold | clean/h | drag-across 0.02 | 0.05 | 0.1 | jump 5
 0.50 |     10.50 |    1.08 | 0.34 (204.7) | 0.71 (58.4) | 0.98 (16.7) | 1.00 (0.3)
 0.35 |     13.75 |    1.13 | 0.50 (264.8) | 0.89 (32.4) | 0.99 (13.1) | 1.00 (0.4)
 0.25 |     18.25 |    1.13 | 0.59 (207.6) | 0.98 (25.8) | 1.00 (12.7) | 1.00 (0.5)
```

Calibration rates at the chosen thresholds: 1.05, 1.04, 1.00 per hour.
The drift 0.5 row picks 10.5 and matches the 10 Hz row of
gnss_rate_threshold.py exactly. Run twice, same table, 5.3 min on 4
cores.

The smaller drift helps at 10 Hz too: 0.05 m/s from 0.71 after 58 s to
0.98 after 26 s. The threshold moves much more than at 1 Hz (10.5 to
18.25, against 9.75 to 13.5), since there are ten times as many
position samples an hour for clean noise to build on. Both new rows
are 1.13/h on test, a little over budget; at 1 Hz they held. The curve
at 0.25 is steep again (1.14/h at 18.0, 1.00/h at 18.25 on
calibration).

So drift 0.25 on the position columns beats the current defaults at
both rates, with a threshold that depends on the rate. The CLI still
defaults to drift 0.5 and threshold 10.5 everywhere.

## 2026-12-10

The same drift sweep at 5 Hz, so a rate-dependent default has a measured
threshold in the middle instead of an interpolated one.
experiments/drift_5hz.py takes the budget from 10 Hz logs as
drift_1hz.py does (1.05/h, drift 0.5 at threshold 10.5 on calibration
seeds 2000-2499) and sets each drift's threshold on 5 Hz logs from the
same seeds. Same grid, test and attack seeds.

```
drift | threshold | clean/h | drag-across 0.02 | 0.05 | 0.1 | jump 5
 0.50 |     10.25 |    1.14 | 0.31 (283.6) | 0.72 (55.4) | 0.99 (21.0) | 1.00 (0.6)
 0.35 |     12.75 |    1.10 | 0.45 (224.6) | 0.90 (34.7) | 1.00 (17.3) | 1.00 (0.8)
 0.25 |     17.00 |    1.08 | 0.51 (222.4) | 0.97 (31.4) | 1.00 (16.7) | 1.00 (1.0)
```

Calibration rates at the chosen thresholds: 0.90, 0.88, 0.98 per hour.
The drift 0.5 row picks 10.25 and matches the 5 Hz, 10.25 row of
gnss_rate_threshold.py exactly. Run twice, same table, 8.2 min on 4
cores.

Same picture as at the other two rates: drift 0.25 takes the 0.05 m/s
drag from 0.72 of runs after 55 s to 0.97 after 31 s, and 0.1 m/s from
21 s to 17 s, with the jump found within a second. Both new rows are a
little over budget on test (1.10, 1.08), as at 10 Hz.

The drift 0.25 thresholds are now 13.5, 17.0 and 18.25 at 1, 5 and
10 Hz. 5 Hz sits much closer to 10 Hz than a straight line in rate
would put it (about 15.6), so a default would want a table by rate
rather than a linear interpolation. With three points I would not fit
a curve; a log seen at another rate would need its own calibration.

Not done: changing the CLI default (question for ahmed in the run notes
since 12-09).

## 2026-12-11

Cited GNSS noise and time-correlated GNSS error. NEO-M8 data sheet
UBX-15031086 R14 (30 Sep 2025), table 1: horizontal position accuracy
2.5 m CEP for GPS and GLONASS (2.0 m with SBAS), footnote "CEP, 50%,
24 hours static, -130 dBm, > 6 SVs"; velocity accuracy 0.05 m/s. For a
circular Gaussian CEP = 1.1774 sd, so 2.12 m per axis. A 24 h static
figure mixes all the slow error in, and the sheet says nothing about
how fast it moves.

sim.gnss_correlated_error adds a first-order Gauss-Markov term per
axis, started from its stationary distribution. `spoofdet simulate`
draws it after the other sensors, so default logs are unchanged (byte
compare against the old code on seed 3, clean and drag-across, 5 Hz).

experiments/gnss_correlated.py, 10 Hz, seeds 0-99, 600 s, detect
defaults with --gnss-std set to the total:

```
noise      | clean alarms/h | by column | drag-across 0.05 | 0.1 | jump 5
white 1.5  |    0.97 | along 3 across 4 speed 8 heading 1 | 0.71 (58.4) | 0.98 (16.7) | 1.00 (0.3)
white 2.12 |    1.03 | along 3 across 5 speed 8 heading 1 | 0.64 (125.2) | 0.97 (24.8) | 1.00 (0.5)
GM 10 s    | 1631.10 | along 14137 across 13072 speed 8 heading 38 | 1.00 (1.8) | 1.00 (1.9) | 1.00 (0.5)
GM 60 s    |  755.82 | along 6894 across 5621 speed 8 heading 45 | 1.00 (10.0) | 1.00 (9.9) | 1.00 (0.6)
GM 300 s   |   92.34 | along 950 across 559 speed 8 heading 9 | 0.98 (76.9) | 1.00 (31.2) | 1.00 (0.6)
```

GM rows are 0.5 m white plus 2.06 m correlated. The white 1.5 row is
the 10 Hz row of gnss_rate.py exactly. 6.2 min on 4 cores.

White 2.12 m is harmless apart from delay (0.05 m/s: 58 s -> 125 s).
Correlated error is not: the position columns alarm all the time, and
the attack columns are meaningless with that many clean alarms. Even
at 300 s, where the error barely moves in a minute, it is 92/h. I
expected trouble but not this much; the CUSUM sums exactly the slow,
one-sided innovations a wandering error produces, since the filter
told it the error was white.

Next: a Gauss-Markov GNSS error state per axis in the filter (two more
states, same tau as the generator to start with, then mismatched), and
see what is left of the drag detection, since a slow attacker can hide
in a modelled wander.

## 2026-12-12

GNSS error states in the gyro filter. run_gnss_odo_gyro_filter takes
gnss_corr_std_m and gnss_corr_time_s and appends [e, n] of the slow
error, propagated with a = exp(-dt / tau) and process noise
sd^2 (1 - a^2), the same model as the simulator. gnss_std_m is then the
white part only. The start fit reads position plus error, so the start
covariance has the two anticorrelated (pos var white^2 + corr^2, error
var corr^2, cross -corr^2). Dropping the cross term only shows in the
first step or two (start innovation sd over 40 seeds 0.86 against
0.94), so no test catches it; kept because it is the right prior.

First check, 10 seeds, 600 s, 0.5 m white plus 2.06 m: clean CUSUM
alarms went from hundreds an hour to a handful in 17 h (tau 10, 60 and
300 s, matched), mean NIS 3.97 for 4 dof.

`spoofdet detect` gets --gnss-corr-std and --gnss-corr-time-s.

experiments/gnss_error_states.py, 10 Hz, seeds 0-99, 600 s, attacks
from 60 s, detect defaults otherwise:

```
data / filter tau | clean alarms/h | by column | drag-across 0.05 | 0.1 | jump 5
white ref         |   1.03 | along 3 across 5 speed 8 heading 1 | 0.64 (125.2) | 0.97 (24.8) | 1.00 (0.5)
10 / 10           |   1.51 | along 8 across 8 speed 8 heading 1 | 0.30 (217.9) | 0.36 (223.8) | 0.95 (0.1)
60 / 60           |   1.39 | along 4 across 9 speed 8 heading 2 | 0.25 (125.8) | 0.32 (181.8) | 1.00 (0.1)
300 / 300         |   1.39 | along 6 across 8 speed 8 heading 1 | 0.26 (138.4) | 0.29 (138.7) | 1.00 (0.1)
10 / 60           | 541.24 | along 4527 across 4436 speed 8 heading 1 | 1.00 (4.4) | 1.00 (4.1) | 1.00 (0.1)
300 / 60          |   0.54 | along 0 across 0 speed 8 heading 1 | 0.11 (201.0) | 0.13 (293.5) | 1.00 (0.1)
```

The white ref row is the white 2.12 row of gnss_correlated.py exactly.
10.2 min on 4 cores, run once.

Modelling the wander puts the clean rate back near the budget (1.4 to
1.5/h, a little over; the threshold was set on white logs). It also
takes the slow drags away. At 1.4/h a 540 s stretch after onset has a
false alarm with probability about 0.19, so 0.25 to 0.36 "found" is
barely above chance, even for 0.1 m/s, which the white filter finds on
0.97 of runs. The drag is the kind of signal the error states exist to
absorb: across track at 0.05 m/s is 3 m a minute, inside a 2 m process
with a minute of memory. Dead reckoning (wheel speed and gyro) is the
only thing that tells them apart, and over a minute it is not tight
enough. The jump is still found in 0.1 s, because a step is not
Gauss-Markov.

Wrong correlation time: guessing 60 s on 10 s data is back to hundreds
of alarms an hour; guessing 60 s on 300 s data is quiet (0.54/h, no
position alarms) and blind. A filter tau longer than the truth over-
alarms, shorter under-alarms.

So with a real receiver the slow-drag figures from the white runs do
not carry over. What might win some of it back: lower position drift
on the error-state filter (the drag is now a small bias in the
innovations, not a large one), a CUSUM on the estimated error states
themselves (a drag pushes them steadily one way, a Gauss-Markov
process keeps returning to zero), and better dead reckoning (the
magnetometer heading is already in; wheel speed scale is the weak
part).

## 2026-12-13

Where the slow drag goes with the GNSS error states on. A scratch look
(8 seeds, 0.5 m white plus 2.06 m at 60 s, matched filter, detect
defaults): mean across innovation from the onset to the end 0.003 sd
clean, 0.003 at 0.05 m/s, 0.012 at 0.1 m/s. A smaller drift cannot add
up a lean that small. The forward hard-iron estimate at the end of the
run: +0.02 uT clean, -0.42 at 0.05 m/s, -0.85 at 0.1 m/s. The error
states themselves barely change (mean |b_n| 0.87 m clean, 0.99 and
1.31 m). So the filter turns its heading onto the spoofed track and
the magnetometer heading row is kept quiet by the offset, which on a
straight run reads the same as a turned heading. The error states only
make this cheaper: without them the position innovations lean while the
heading turns, and the CUSUM sees that.

Also tried in scratch and dropped: a test on how far the hard-iron
estimate moves over a window, d = x(k) - x(k - W) with covariance
P(k - W) - P(k) (true for a constant state, since the later estimate
only adds information). Clean mean 1.5 to 1.8 for 2 dof, so it is
consistent, but under a 0.1 m/s drag the mean only rises to 5 to 9
for W from 120 to 400 s, and 0.3 to 0.4 of runs (10 seeds) pass 9.21
after 460 s. No better than the CUSUM.

Then 24 seeds, detect defaults: the lean is 0.019 sd at 0.05 m/s and
0.037 at 0.1 with the 2 uT prior, about the same with 0.5 uT, and 0.13
and 0.27 with --hard-iron-std-ut 0 (no offset states), where the drags
come back (found on 0.58 and 1.00 of the 24).

experiments/drag_hiding.py, thresholds set to 1 alarm/h on calibration
seeds 2000-2199 (33 h) for each prior and drift, test seeds 0-99:

```
hard-iron prior uT    | drift | threshold | clean/h | drag-across 0.05 | 0.1 | jump 5
prior 2               |  0.50 |     10.75 |    1.03 | 0.20 (121.0) | 0.27 (162.7) | 1.00 (0.1)
prior 2               |  0.25 |     18.75 |    0.85 | 0.18 (246.5) | 0.29 (301.5) | 1.00 (0.2)
prior 2               |  0.10 |     38.75 |    0.97 | 0.32 (363.3) | 0.54 (222.2) | 0.99 (0.9)
prior 0.5             |  0.50 |     11.00 |    0.79 | 0.17 (116.1) | 0.23 (201.0) | 1.00 (0.1)
prior 0.5             |  0.25 |     18.75 |    0.85 | 0.18 (246.6) | 0.33 (242.4) | 1.00 (0.2)
prior 0.5             |  0.10 |     38.25 |    1.15 | 0.39 (343.5) | 0.68 (160.4) | 0.99 (0.8)
prior 0               |  0.50 |     11.00 |    0.73 | 0.32 (244.5) | 1.00 (322.9) | 1.00 (0.1)
prior 0               |  0.25 |     18.75 |    0.67 | 0.97 (324.8) | 1.00 (161.4) | 1.00 (0.2)
prior 0               |  0.10 |     39.75 |    0.97 | 1.00 (190.9) | 1.00 (84.6) | 0.96 (0.9)
prior 0, 0.5 in data  |  0.50 |     11.00 |    3.09 | 0.15 (116.0) | 0.56 (360.1) | 1.00 (0.1)
prior 0, 0.5 in data  |  0.25 |     18.75 |   18.64 | 0.32 (353.4) | 0.90 (241.2) | 1.00 (0.2)
prior 0, 0.5 in data  |  0.10 |     39.75 |   38.73 | 0.56 (353.4) | 0.99 (164.2) | 1.00 (1.0)
```

14.5 min on 4 cores, run once. The grid went to 60 because drift 0.1
needs about 39. At 1/h the chance of a false alarm in the 540 s after
onset is about 0.14.

With a 2 uT or 0.5 uT prior nothing short of drift 0.1 gets well above
chance, and that only for 0.1 m/s (0.54 and 0.68, three to six minutes
in). With the offset taken as known, drift 0.25 finds 0.97 of the
0.05 m/s drags and drift 0.1 all of them, about three minutes in. So
the slow-drag result depends on the compass calibration far more than
on the GNSS error model. But a 0.5 uT forward offset left in the data
with no offset states puts the clean rate at 3/h (drift 0.5) to 39/h
(drift 0.1): the small drifts that find the drag are the ones that
cannot live with an offset error, because a constant heading bias on a
straight run looks exactly like a slow sideways drag. Even 0.5 uT is
0.02 rad at 25 uT, 0.04 m/s sideways at 2 m/s (the simulated start
speed).

Next: an offset that is learned and then trusted. hard_iron_hold.py
(11-28) held the offset after 60 or 120 s with white GNSS; with the
error states it should now matter more. Holding needs turns before the
hold to learn the offset, and the step rows of 11-28 show what a later
change costs.

## 2026-12-14

`spoofdet detect --hard-iron-hold-s` passes the hold time to the
filter (refused without magnetometer columns or with
--hard-iron-std-ut 0). experiments/hard_iron_hold_gm.py runs the hold
on the drag_hiding.py data (0.5 m white plus 2.06 m at 60 s, matched
filter, 10 Hz), now with a real 2 uT forward offset so there is
something to learn first. Thresholds per row at 1 alarm/h on
calibration seeds 2000-2199 (33 h); test seeds 0-99. The last column is
a clean run whose real offset steps from 2 to 3 uT at 300 s: fraction
of runs with an alarm after 300 s, and alarms per hour after 300 s.

```
hold   | drift pos/hdg | threshold | clean/h | drag-across 0.05 | 0.1 | jump 5 | step 1 uT at 300 s
none   |  0.50 / 0.50  |     10.75 |    1.03 | 0.18 (111.8) | 0.27 (162.7) | 1.00 (0.1) | 0.88 (19.2/h)
none   |  0.25 / 0.50  |     18.75 |    0.91 | 0.16 (318.6) | 0.28 (290.0) | 1.00 (0.2) | 0.74 (12.6/h)
none   |  0.25 / 1.00  |     18.75 |    0.91 | 0.16 (318.6) | 0.28 (290.0) | 1.00 (0.2) | 0.35 (5.6/h)
60 s   |  0.50 / 0.50  |     42.00 |    0.54 | 0.08 (462.8) | 0.17 (398.9) | 0.13 (2.3) | 0.24 (8.3/h)
60 s   |  0.25 / 0.50  |     42.00 |    0.54 | 0.08 (462.8) | 0.19 (398.9) | 0.40 (1.3) | 0.24 (8.4/h)
60 s   |  0.25 / 1.00  |     19.75 |    0.73 | 0.10 (213.2) | 0.42 (249.2) | 1.00 (0.2) | 0.29 (5.5/h)
120 s  |  0.50 / 0.50  |     11.25 |    0.79 | 0.13 (116.1) | 0.21 (180.6) | 1.00 (0.1) | 0.82 (16.3/h)
120 s  |  0.25 / 0.50  |     18.75 |    1.09 | 0.16 (283.9) | 0.35 (277.0) | 1.00 (0.2) | 0.69 (14.3/h)
120 s  |  0.25 / 1.00  |     18.50 |    1.15 | 0.17 (242.2) | 0.37 (249.8) | 1.00 (0.2) | 0.37 (7.8/h)
```

11.3 min on 4 cores, run once. At 1/h the chance of a false alarm in
the 540 s after onset is about 0.14.

The hold does not bring the slow drags back. The best row (hold 60 s,
heading drift 1.0) finds 0.42 of the 0.1 m/s drags against 0.28 free,
and 0.05 m/s stays at chance everywhere. Holding at 60 s with heading
drift 0.5 is worse than not holding: the error left in the held offset
leans the heading column for the whole run, as on 11-29, the threshold
has to go to 42 to keep the budget, and that loses even the 5 m jump
(0.13 of runs). Heading drift 1.0 covers that lean at an ordinary
threshold (19.75).

Scratch check of where the drag goes, 0.1 m/s, 8 seeds, end state of
the attack run minus the clean run. Free: heading turned 1.94 deg,
forward offset -0.87 uT, as on 12-13. Held at 60 s: heading 0.17 deg,
offset 0 (held), gyro offset estimate +0.036 deg/s, GNSS error states
1.9 m to the left. Mean innovations after 300 s, across and heading:
held 0.056 / -0.061 sd; held with --gyro-offset-walk 0, 0.020 / -0.57;
no offset states and no offset in the data (the prior 0 row of 12-13),
0.35 / -0.02. So with the walk off, the hold pushes the drag into the
heading column, where a CUSUM would find it, and with the walk on the
gyro offset and the error states share it out thinly. I have not
pinned down why prior 0 leans 0.35 on across while the hold leans
0.056 with the same walk; the held offset's covariance (about 0.17 uT
sd at 60 s) stays in S and in the gains, which prior 0 does not have,
and that is my best guess.

Separate finding: heading drift 1.0 instead of 0.5 changes nothing for
the drags or the clean rate at position drift 0.25 (the drags never
show on the heading column) but halves the alarms after a real offset
step (12.6/h to 5.6/h free). It would cost sensitivity to an attack on
the magnetometer itself, which is not simulated.

So detect keeps learning the offset by default, and the hold option is
there for a log whose offset
is known to be good after a calibration drive with turns.

## 2026-12-16

Wheel speed with a wrong radius or slip, clean logs only, detect
defaults, white GNSS, 100 seeds (experiments/wheel_slip.py, 2.6 min on
4 cores, run once). Slip is 1 episode a minute on average, 2 s each.

```
case         | alarms/h | runs with an alarm | share along / across / speed / heading
none         |      1.0 |               0.12 | 0.19 / 0.25 / 0.50 / 0.06
radius +1 %  |    304.6 |               1.00 | 1.00 / 0.00 / 0.00 / 0.00
radius +2 %  |   1443.9 |               1.00 | 1.00 / 0.00 / 0.00 / 0.00
radius -2 %  |   1453.3 |               1.00 | 1.00 / 0.00 / 0.00 / 0.00
radius +5 %  |   5315.3 |               1.00 | 1.00 / 0.00 / 0.00 / 0.00
slip 10 %    |    102.6 |               0.97 | 0.50 / 0.00 / 0.49 / 0.00
slip 20 %    |    439.8 |               1.00 | 0.65 / 0.00 / 0.34 / 0.00
slip 50 %    |   1791.4 |               1.00 | 0.78 / 0.00 / 0.21 / 0.00
skid 20 %    |    440.1 |               1.00 | 0.66 / 0.00 / 0.34 / 0.00
```

Worse than I expected: 1 % on the radius and every clean run alarms,
all on along-track. Seed 2, mean innovations after 60 s, +2 % against
none: along -0.945 / -0.004 sd, the other columns under 0.03. The
speed state trusts the wheels (0.05 m/s against 1.5 m fixes), so the
prediction runs ahead and the fixes land behind it, which is exactly
what an along-track drag backwards looks like. Slip shows on speed
while it lasts and on along afterwards. Sign does not matter (spin and
skid 20 % both 440/h).

Before this the slow drag work assumed the wheel scale was perfect.
Next is the scale as a filter state; expect an along-track drag to
hide in it the way the sideways one hid in the hard-iron offset.

## 2026-12-17

Wheel speed scale error k as a filter state (`--wheel-scale-std`),
against the detect defaults, each with its own threshold at 1 clean
alarm an hour on seeds 2000-2199 (experiments/wheel_scale_state.py,
11 min on 4 cores, run once). White GNSS, 10 Hz, 100 test seeds.

```
budget 1/h on 33 h of calibration logs
clean alarms/h by radius error +0% / +2% / -2% / +5%
no scale state  | threshold 10.75 | 0.7 / 1411.3 / 1418.8 / 5199.6
scale sd 0.05   | threshold 10.75 | 0.7 / 0.7 / 0.7 / 0.7
found from 60 s, fraction of 100 runs (median delay s)
drag-along 0.05            | 1.00 (24) | 0.80 (44)
drag-along 0.1             | 1.00 (13) | 1.00 (16)
drag-along 0.2             | 1.00 (7) | 1.00 (8)
drag-along 0.1 radius +2%  | 1.00 (26) | 1.00 (16)
drag-across 0.1            | 0.98 (17) | 0.98 (17)
jump 5                     | 1.00 (0) | 1.00 (0)
```

The state takes the radius error out completely, and the threshold
did not have to move. I expected the along drag to hide in k the way
the sideways drag hid in the hard-iron offset; it mostly does not.
Only 0.05 m/s loses (0.80, 44 s against 1.00, 24 s). The +2 % row
without the state is found later than on exact wheels because the
radius lean and the drag point opposite ways (fast wheels put the fixes
behind, the drag puts them ahead).

Scratch on 4 seeds, 0.1 m/s along from 60 s: k ends at -0.030 to
-0.051, close to -rate / median speed (-0.033 to -0.059), so the drag
does go into k. It still alarms because k is constant and has 60 s of
clean driving behind it, so it takes the change slowly.

Scratch, 20 seeds, no magnetometer, 0.1 m/s along drag:

```
start  accel sd 0.2 (sim default) | accel sd 0.02 (near constant speed)
60 s   found 1.00                 | found 1.00
0 s    found 0.90                 | found 0.10
```

So the attack that beats the state is one that is there from power-on
on a vehicle that holds its speed: k learns rate / speed from the
start and nothing ever disagrees. The default simulated speed wanders
(0.46 to 4.23 m/s over the four seeds checked), which is what tells a scale error (in
proportion to speed) from a drag (constant rate). Left the option off
by default: it costs 0.05 m/s along drags and there is no field log
here to say how far real wheel radii are off.

## 2026-12-19

First LiDAR check, the crude version: per-beam residuals of each scan
against the map, from the true pose and from the gyro filter's pose
(experiments/lidar_residuals.py, 30 s on 4 cores, run once). The old
trajectory left any room within a minute, so the vehicle now wanders
in a 20 m x 15 m room (sim.simulate_in_room). 20 seeds, 600 s, scans
at 5 Hz, attacks from 300 s, "flagged" against the largest clean value
over 57 000 scans.

```
pose error from 30 s, rms: 0.111 m, 0.35 deg
                     | true pose                 | filter pose
clean |median z| max | 0.34                      | 7.96
clean short max      | 0                         | 15
attack               | med z | flag  | short | flag  | med z | flag  | short | flag
shift 0.05 m         |  0.84 | 1.000 |     0 | 0.000 |  0.83 | 0.000 |     0 | 0.000
shift 0.1 m          |  1.66 | 1.000 |     0 | 0.000 |  1.65 | 0.000 |     0 | 0.000
shift 0.3 m          |  4.76 | 1.000 |     0 | 0.000 |  4.74 | 0.033 |     0 | 0.000
object 1.5 m 20 deg  | -0.09 | 0.001 |    20 | 0.978 | -0.12 | 0.000 |    20 | 0.829
object 4 m 5 deg     | -0.02 | 0.000 |     5 | 0.895 | -0.02 | 0.000 |     5 | 0.000
```

From the true pose the scan alone gives a 5 cm range shift away on
every scan, and a fake object on most of them. From the filter's pose
it gives almost nothing: 0.11 m and 0.35 deg of pose error are 2 to 3
noise sd on a beam 5 m away, so the clean median residual reaches 8 and
up to 15 clean beams read more than 10 sd short. A 0.3 m shift is
flagged on 3 % of scans and the 5-beam object never. The 2 % of scans
that miss the large object from the true pose were not looked into.

The filter's acceleration sd had to go from 0.2 to 0.5 m/s^2 for this
route; with 0.2 the mean NIS was 3.6 to 4.1 on ten 300 s runs in a
30 m x 20 m room (the vehicle slows and turns hard near walls).

In a closed room no pose error makes every beam longer: moving away
from one wall brings the opposite one closer. So a range shift should
be separable from pose error by fitting both per scan, a pose
correction (east, north, heading) and a common shift, by least squares
over the beams. That is the next step, before anything goes into the
filter or the CUSUM.

## 2026-12-20

Per-scan fit before the residual check (lidar.fit_scan): Gauss-Newton
for a pose correction (east, north, heading) and one range shift common
to all beams, weighted by the 1 % range noise, three steps from the
filter's pose, derivatives by central differences on the ray cast.
experiments/lidar_scan_fit.py, same 20 seeds and room as 12-19, 3 min
on 4 cores, run once. Per scan: fitted shift over its sd, and beams
more than 10 sd short after the fit; flagged against the largest clean
value from 30 s on.

```
clean pose error from 30 s, rms: filter 0.111 m 0.36 deg, after fit 0.011 m 0.05 deg
clean |shift z| p50/p99/p99.9/max: 0.68 2.60 3.30 4.21; short count max 0
attack               | shift z after | flagged | short after | flagged
none                 |          0.00 |   0.000 |           0 |   0.000
shift 0.05 m         |          6.67 |   0.950 |           0 |   0.000
shift 0.1 m          |         13.43 |   1.000 |           0 |   0.000
shift 0.3 m          |         40.36 |   1.000 |           0 |   0.000
object 1.5 m 20 deg  |        -26.11 |   0.957 |          30 |   0.960
object 4 m 5 deg     |         -4.32 |   0.711 |           5 |   0.898
```

It works as hoped for the shift: from the filter's pose a 5 cm shift
is now flagged on 95 % of scans (12-19: a 0.3 m one on 3 %), and the
clean shift z looks close to unit normal (p99 2.60 against 2.58 for a
normal) with a max of 4.2 over 57 000 scans. The fit also takes the
pose error down tenfold, so the short-beam count from the fitted pose
flags the two objects on 0.96 and 0.90 of scans, close to the
true-pose figures of 12-19 (0.98 and 0.90).

The fake object leaks into the shift: its beams pull the shift
negative (median z -26 for the 20 deg object), and the 30 beams
counted short for a 21-beam object show it also tilts the pose. So a
negative shift alarm cannot be read as a range shift on its own. Two
ways to keep them apart: refit without the beams flagged short (one
more pass), or a robust weight per beam. Neither tried yet.

Assumes the map is right and the walls are the only things in the
room; a real person or box in view would look like a fake object.

## 2026-12-21

Fake object leaking into the scan fit (12-20). lidar.fit_scan now takes
drop_below_z: beams with a residual below it are left out of the fit.
First try dropped them only after a full one-pass fit and refitted from
there. A scratch run over 8 seeds (20 deg object at 1.5 m, every third
scan from 300 s) showed why that is not enough: the first pass is
pulled a median 1.4 m off, so real beams read short too, and 13 % of
refits ended more than 0.1 m out, a few outside the room with no beams
left. Second version drops short beams from the start pose before the
first pass, then remakes the set from the fitted pose and refits if it
changed (which puts back real beams that were short only because the
start pose was off). Same scratch run: 0.1 % over 0.1 m.

experiments/lidar_scan_fit.py now prints its table for both, same 20
seeds and room as 12-19 and 12-20, 7 min on 4 cores, run once. The
"pose err m" column is the rms position error after the fit's
correction.

```
one fit pass
clean pose error from 30 s, rms: filter 0.111 m 0.36 deg, after fit 0.011 m 0.05 deg
clean |shift z| p50/p99/p99.9/max: 0.68 2.60 3.30 4.21; short count max 0
attack               | shift z after | flagged | short after | flagged | pose err m
none                 |          0.00 |   0.000 |           0 |   0.000 |      0.011
shift 0.05 m         |          6.67 |   0.950 |           0 |   0.000 |      0.011
shift 0.1 m          |         13.43 |   1.000 |           0 |   0.000 |      0.011
shift 0.3 m          |         40.36 |   1.000 |           0 |   0.000 |      0.011
object 1.5 m 20 deg  |        -26.11 |   0.957 |          30 |   0.960 |      2.425
object 4 m 5 deg     |         -4.32 |   0.711 |           5 |   0.898 |      0.226
short beams dropped, z < -10
clean pose error from 30 s, rms: filter 0.111 m 0.36 deg, after fit 0.011 m 0.05 deg
clean |shift z| p50/p99/p99.9/max: 0.68 2.60 3.30 4.21; short count max 0
attack               | shift z after | flagged | short after | flagged | pose err m
none                 |          0.00 |   0.000 |           0 |   0.000 |      0.011
shift 0.05 m         |          6.67 |   0.950 |           0 |   0.000 |      0.011
shift 0.1 m          |         13.43 |   1.000 |           0 |   0.000 |      0.011
shift 0.3 m          |         40.36 |   1.000 |           0 |   0.000 |      0.011
object 1.5 m 20 deg  |         -0.00 |   0.002 |          20 |   0.978 |      0.066
object 4 m 5 deg     |          0.00 |   0.000 |           5 |   0.894 |      0.011
```

Clean scans and the range shifts are identical in both tables: no
clean beam is ever 10 sd short, so nothing is dropped there. With the
drop the two attacks land in different numbers: a range shift moves
the shift z and never the short count, an object moves the short count
and (nearly) never the shift. The one-pass pose error of 2.4 m rms
under the 20 deg object also shows the old fit was not usable as a
pose correction while an object was in view; with the drop it is
0.066 m, still above the clean 0.011 m; the scratch run had 0.1 % of
scans over 0.1 m (max 3.3 m), which would make an rms like that. Which
scans those are is not looked at yet. The 20 deg object
now counts 20 short beams, not 30: the extra 10 before were real beams
made short by the tilted pose.

Next question is how these two per-scan numbers feed the alarm.

## 2026-12-22

Alarms from the two per-scan LiDAR numbers: lidar.scan_alarms runs the
fitted shift z through the CUSUM (drift 0.5) and alarms on an object
when at least 2 beams read short on two scans in a row.
experiments/lidar_alarms.py sets the CUSUM threshold, and one for a
gate on single scans, on 100 clean runs and tests on 50 others.

The first run had the CUSUM alarming 146 times in the 4.2 h with the
20 deg object, against about 1 an hour clean. This is the 0.066 m pose
rms I had not looked at on 12-21. On seed 0 the two bad scans were
taken with the object in front of a part of the room beyond 12 m: the
map has no return there, so those beams had no residual and were never
dropped, and once the pose moved a far wall into range they joined the
fit and pulled it 0.8 and 1.3 m off. fit_scan now compares such beams
with the maximum range. The same run after that:

```
set on 16.4 h clean: CUSUM threshold 8.75, single scan |z| > 4.00
clean calibration runs, 16.4 h: CUSUM 15, single scan 14, object 0 alarms; most short beams in a scan 0
clean test runs, 8.2 h: CUSUM 9, single scan 9, object 0 alarms; most short beams in a scan 0
                    | shift CUSUM   | single scan   | object
attack              | found delay s | found delay s | found delay s
shift 0.005 m       |  1.00     6.3 |  0.60   134.8 |  0.00     nan
shift 0.01 m        |  1.00     2.0 |  1.00    31.2 |  0.00     nan
shift 0.02 m        |  1.00     0.6 |  1.00     1.3 |  0.00     nan
shift -0.02 m       |  1.00     0.8 |  1.00     1.7 |  0.00     nan
shift 0.05 m        |  1.00     0.2 |  1.00     0.0 |  0.00     nan
object 1.5 m 20 deg |  0.08   111.0 |  0.16   119.9 |  1.00     0.2
object 4 m 5 deg    |  0.12   111.0 |  0.14   156.6 |  1.00     0.2
object 4 m 2 deg    |  0.10   141.8 |  0.10   151.8 |  1.00     0.2
object 1.5 m 20 deg: 4 shift alarms in 4.2 h, object alarm on 0.999 of scans
object 4 m 5 deg: 6 shift alarms in 4.2 h, object alarm on 0.999 of scans
counting scans before 10 s: object alarm on 6 of 150 clean runs, the last at 7.4 s
```

- Shift alarms under the 20 deg object went from 146 to 4, the clean
  rate. The object alarm went from 0.958 to 0.999 of scans, and from
  0.861 to 0.999 for the 5 deg one, because beams in front of open
  space now count.
- The clean and object rows of experiments/lidar_scan_fit.py, short
  beams dropped, rerun with the fix: the 20 deg object now reads
  0.012 m pose error (0.066 on 12-21), shift flagged on 0.000 and short
  beams on 1.000 of scans; the 5 deg one 0.011 m, 0.000 and 1.000. The
  clean row is unchanged.
- The CUSUM is worth it only below 2 cm. At 5 mm it needs 6 s where
  single scans find 0.60 of runs; from 2 cm up both take about a
  second.
- 5 mm is smaller than I would trust from a real map or an A1M8. The
  noise here is independent per beam with zero mean, so it averages out
  over the scan. A fixed range error would not.
- That first run also counted scans from the filter's start at 5 s and
  had 4 object alarms on clean runs. With the pose still about 1 m off,
  about a hundred real beams read short, are dropped, and the fit has
  no way back. Scans now count from 10 s. Not fixed in fit_scan: it
  could try the fit both with and without the drop and keep the one
  that leaves fewer beams short.

## 2026-12-24

`spoofdet detect` refused 47 of 500 clean logs with 2 Hz GNSS ("start
heading sd is 0.21 rad"). I had only ever run 10, 5 and 1 Hz. The start
window was 5 s or 10 fix intervals, so 2 Hz got 10 fixes in 5 s, half
the distance 1 Hz gets for the same number of fixes. Start heading sd by
rate, 500 simulated logs each (scratch run, seeds 0-99 and 3000-3399):

```
GNSS  | window | median sd rad | max sd rad | over 0.2, refused
10 Hz |    5 s |         0.070 |      0.093 | 0
 5 Hz |    5 s |         0.099 |      0.151 | 0
 2 Hz |    5 s |         0.156 |      0.375 | 47
 2 Hz |   10 s |         0.056 |      0.069 | 0
 1 Hz |   10 s |         0.079 |      0.109 | 0
```

The window is now 10 s for anything slower than 5 Hz. 1, 5 and 10 Hz
logs keep the window they had, so no earlier result moves.

Turned the three detect options I had been putting off into defaults:
position drift 0.25 (12-07 to 12-10), heading drift 1.0 (12-14) and
wheel scale sd 0.05 (12-17). The threshold now follows the GNSS rate of
the log, 13.5 / 17.0 / 18.25 at 1 / 5 / 10 Hz, straight in log(rate) in
between. Each had been measured with the others off, so
experiments/detect_options.py runs them together, nothing tuned
(24 min on 4 cores, run in two parts):

```
clean at 10 Hz with
radius +2 %                   | 1.15/h (19, 17 h)
radius -5 %                   | 1.15/h (19, 17 h)
no magnetometer               | 0.61/h (10, 17 h)
2 uT hard iron                | 1.15/h (19, 17 h)
slip 20 %, 2 s a minute       | 221.48/h (3660, 17 h)
2.06 m GNSS wander, modelled  | 1.15/h (19, 17 h)
same, taken as 2.12 m white   | 856.46/h (14153, 17 h)
found with the wander modelled (delay s): drag-across 0.05 | drag-across 0.1 | drag-along 0.05 | jump 5
0.25 (227.7) | 0.33 (277.7) | 0.13 (179.4) | 1.00 (0.2)
GNSS  | threshold | clean/h (alarms, h) | found (delay s): drag-across 0.05 | drag-across 0.1 | drag-along 0.05 | jump 5
10 Hz | 18.25 | 1.08 (89, 83) | 0.98 (25.6) | 1.00 (12.7) | 1.00 (23.9) | 1.00 (0.6)
 5 Hz | 17.00 | 1.07 (88, 83) | 0.97 (31.4) | 1.00 (16.6) | 0.98 (31.4) | 1.00 (1.0)
 2 Hz | 15.01 | 0.93 (76, 82) | 0.95 (50.5) | 1.00 (25.5) | 0.96 (47.5) | 1.00 (2.5)
 1 Hz | 13.50 | 0.98 (80, 82) | 0.95 (76.0) | 1.00 (35.0) | 0.98 (63.0) | 1.00 (5.0)
```

- The clean rate holds at every rate, 2 Hz included, where the threshold
  is only interpolated.
- Along 0.05 m/s is back to 1.00 at 10 Hz. With the scale state and
  drift 0.5 it was 0.80 (12-17), so the smaller drift pays for the state.
- 19 alarms in four different rows looked wrong. The radius and hard-iron
  logs have nearly the same alarms at the same times as the plain logs of
  those seeds (also 19), because the filter learns both errors. The
  wander logs alarm on other seeds at other times, so that 19 is chance.
- With the wander modelled nothing changed: 0.25 and 0.33 where false
  alarms alone give 0.16.

The older scripts that ran detect on its defaults now pass the options
they were run with (drift 0.5, threshold 10.5, no scale state). One log
through each gives the same innovations or alarms as before the change.

## 2026-12-26

Edited simulated logs to look like files from other loggers and put them
through detect. The simulator only ever writes the columns detect reads
and starts at t = 0, so the tests had missed three things:

- With Unix times in `t_s` the alarms were right but every row of `--out`
  had the time 1.7667e+09.
- One more column (a fix mode, an hdop with gaps) was refused as "empty
  or non-finite value on line 2".
- A byte order mark, which Excel's "CSV UTF-8" adds, gave "missing
  column(s) t_s".

All three are fixed, and those copies now give the same alarms as the
plain log. UTM-sized coordinates and CRLF line ends were fine already.

Still open: a log with no fix in its first 5 s is refused, although the
filter could start at the first fix.

## 2026-12-27

`detect` now opens the start window at the first fix, so logs that begin
while the receiver is still searching work. Checked on 40 simulated logs of
300 s per row, seeds 1000 to 1039, with the first fixes blanked:

```
GNSS   first fix   refused before   refused now
10 Hz  0 s         0                0
10 Hz  3 s         35               0
10 Hz  20 s        40               0
1 Hz   0 s         0                0
1 Hz   3 s         0                0
1 Hz   20 s        40               0
```

The 3 s row at 10 Hz is worse than I wrote yesterday: the log did not need
to miss all of the first 5 s. With 2 s of fixes left in the window the start
heading sd is over the 0.2 rad limit on most seeds. After a late start a
0.1 m/s sideways drag from 100 s was found on all 40 runs of every row, the
same as with fixes from the start. False alarms are too few in 3.3 h a row
to compare.

Still refused: a vehicle that stands still for the whole window after the
first fix. The simulator never stops, so no test had met it; with 30 s of
zero wheel speed put in front of a log the only message was "Singular
matrix". It now says that the wheel speed is zero. Skipping ahead to the
first movement would be the better answer.

## 2026-12-28

`detect` now waits for a parked vehicle to pull away. Forty simulated logs
of 200 s per row, standing still first (`simulate --parked-s`):

```
GNSS   parked   refused before   refused now
10 Hz  3 s      40               0
10 Hz  60 s     40               0
1 Hz   3 s      9                0
1 Hz   60 s     40               0
```

Two ways to find the start were close on 20 seeds: open the window where
the wheels first turn, or slide it from the first fix until the heading sd
is under the 0.2 rad limit. The second opens up to 2 s before the vehicle
moves at 10 Hz (4.5 s at 1 Hz) and starts on the worst heading it is allowed
to, so I took the first. On its own it still refused one log (seed 23, 3 s
parked, sd 0.201): a vehicle speeding up from rest covers less ground in 5 s,
and the median start heading sd is 0.13 rad. So when the first window is
refused it now slides on by 1 s at a time. That also gets past a short nudge
before the real pull-away.

60 s parked, then the drives of detect_options.py (experiments/parked_start.py,
200 clean and 100 attacked logs per row, drag from 60 s after the pull-away):

```
GNSS  | start found (s) | clean/h (alarms, h) | drag 0.05 found (delay s)
10 Hz | 59.4 to 59.7 | 0.99 (33, 33) | 0.98 (25.3)
 1 Hz | 59.4 to 59.7 | 0.91 (30, 33) | 0.93 (73.9)
```

Logs that start on the move gave 1.08 and 0.98 an hour, and 0.98 (26 s) and
0.95 (76 s), so the poorer start heading does not show 60 s later. Fixes
that come in while the vehicle is parked are not checked. A stop in the
middle of a drive is still not simulated.

## 2026-12-30

Stops in the middle of a drive (`simulate --stops-per-min`). The first
clean logs with a 10 s stop about once a minute alarmed over 350 times an
hour, almost all on the speed column. Standing still is not the problem,
the braking is. The filter expects 0.2 m/s^2 of white acceleration, the
value the simulated drives are made with, and 0.5 m/s^2 held for 4 s
leaves the predicted speed behind the wheels on every one of those rows.

Tried `--accel-std` at 0.2, 0.5, 1.0 and 2.0 against braking at 0.5, 1 and
3 m/s^2 (experiments/stop_and_go.py, 40 logs per row, the 0.5 rows left
out here):

```
GNSS  | braking | accel sd | alarms/h along, across, speed, heading
10 Hz | 0.5 | 0.2 | 5.3, 0.0, 362.0, 0.0
10 Hz | 0.5 | 1.0 | 0.3, 0.0, 0.0, 0.0
10 Hz | 0.5 | 2.0 | 0.3, 0.0, 0.0, 0.0
10 Hz |   1 | 0.2 | 15.3, 0.0, 425.0, 0.0
10 Hz |   1 | 1.0 | 0.3, 0.0, 10.4, 0.0
10 Hz |   1 | 2.0 | 0.3, 0.0, 0.0, 0.0
10 Hz |   3 | 0.2 | 48.6, 0.2, 402.4, 0.0
10 Hz |   3 | 1.0 | 0.6, 0.0, 53.4, 0.0
10 Hz |   3 | 2.0 | 0.6, 0.0, 0.3, 0.0
 1 Hz | 0.5 | 0.2 | 18.0, 1.1, 492.7, 0.0
 1 Hz | 0.5 | 1.0 | 0.8, 0.8, 0.0, 0.0
 1 Hz | 0.5 | 2.0 | 0.8, 0.8, 0.0, 0.0
 1 Hz |   1 | 0.2 | 41.5, 0.8, 564.5, 0.0
 1 Hz |   1 | 1.0 | 0.5, 0.5, 32.8, 0.0
 1 Hz |   1 | 2.0 | 0.5, 0.5, 0.0, 0.0
 1 Hz |   3 | 0.2 | 102.0, 1.7, 495.7, 0.0
 1 Hz |   3 | 1.0 | 0.9, 0.5, 86.1, 0.0
 1 Hz |   3 | 2.0 | 0.8, 0.5, 6.0, 0.0
```

A loose speed state could have cost detection. It does not (200 clean and
100 attacked logs per cell, stops braking at 1 m/s^2):

```
GNSS  | accel sd | stops | clean/h | found (delay s): drag-across 0.05 | drag-along 0.05 | jump 5
10 Hz | 0.2 | no | 0.88 (29, 33 h) | 0.98 (25.6) | 1.00 (23.9) | 1.00 (0.6)
10 Hz | 2.0 | no | 0.94 (31, 33 h) | 0.98 (25.8) | 1.00 (24.2) | 1.00 (0.6)
10 Hz | 2.0 | yes | 0.97 (32, 33 h) | 1.00 (24.9) | 1.00 (24.0) | 1.00 (0.5)
 1 Hz | 0.2 | no | 0.95 (31, 33 h) | 0.95 (76.0) | 0.98 (63.0) | 1.00 (5.0)
 1 Hz | 2.0 | no | 0.92 (30, 33 h) | 0.95 (75.0) | 0.97 (69.0) | 1.00 (5.0)
 1 Hz | 2.0 | yes | 1.01 (33, 33 h) | 0.99 (68.0) | 0.98 (69.0) | 1.00 (5.0)
```

The wheels correct the speed on every row either way, and a drag shows on
the position columns, so there is nothing to lose there. 2.0 is now the
default. All of detect_options.py again with it, nothing else changed:

```
clean at 10 Hz with
radius +2 %                   | 1.21/h (20, 17 h)
radius -5 %                   | 1.15/h (19, 17 h)
no magnetometer               | 0.61/h (10, 17 h)
2 uT hard iron                | 1.21/h (20, 17 h)
slip 20 %, 2 s a minute       | 151.47/h (2503, 17 h)
2.06 m GNSS wander, modelled  | 1.15/h (19, 17 h)
same, taken as 2.12 m white   | 856.70/h (14157, 17 h)
found with the wander modelled (delay s): drag-across 0.05 | drag-across 0.1 | drag-along 0.05 | jump 5
0.23 (228.5) | 0.33 (277.8) | 0.13 (163.7) | 1.00 (0.2)
GNSS  | threshold | clean/h (alarms, h) | found (delay s): drag-across 0.05 | drag-across 0.1 | drag-along 0.05 | jump 5
10 Hz | 18.25 | 1.10 (91, 83) | 0.98 (25.8) | 1.00 (12.7) | 1.00 (24.2) | 1.00 (0.6)
 5 Hz | 17.00 | 1.02 (84, 83) | 0.97 (31.4) | 1.00 (16.6) | 0.98 (31.6) | 1.00 (1.0)
 2 Hz | 15.01 | 1.00 (82, 82) | 0.95 (51.0) | 1.00 (25.5) | 0.96 (47.8) | 1.00 (2.5)
 1 Hz | 13.50 | 0.95 (78, 82) | 0.95 (75.0) | 1.00 (35.0) | 0.97 (69.0) | 1.00 (5.0)
```

Within a few alarms of the table of 12-24. The two that moved: slip alarms
drop from 221 to 151 an hour, and the 1 Hz along drag takes 69 s instead
of 63 s. The older scripts pass `--accel-std 0.2`, the value they were run
with.

Not covered: braking harder than the sd allows (3 m/s^2 with 2.0 at 1 Hz
GNSS gives 6 an hour), and a vehicle that turns on the spot while stopped.
Wheels that read exactly zero at rest, as an encoder does, are fine: 2
alarms in 3.3 h over 20 logs (scratch run).

Later the same day, more edited copies of a simulated log through detect.
Refused before and read now, with the same alarms as the plain log:

- Comment lines (`# run 12`) or a blank line above the header.
- A header behind `# `, which is how `numpy.savetxt` writes one, and quoted
  column names.

Comments and blank lines between the rows were skipped already, but an
error after them named the wrong line: 501 for a bad cell on line 504.
A `#` inside a text column cut the row short and got it refused.

The same edited copies had one with 2 ms of noise on `t_s`, and detect
refused it: steps had to be within 1 % of the median. No logger is that
even. The limit is now 50 %, which still stops at a dropped row.

First try was to let such logs through and keep one step length for all
rows. That gave 3.6 alarms an hour with samples taken up to 5 ms early or
late, and 41 at 20 ms. The gyro rate times the wrong step length is far more
than the gyro noise. So the filter now takes a step length per row, from the
stamps. That is wrong the other way round, when the samples are even and only
the stamps are off (200 clean and 100 attacked logs per row, 33 h clean,
`python experiments/uneven_steps.py`):

```
off by | what is off | filter step | clean/h (alarms) | drag found (delay s)
  0 ms | samples | stamps | 1.09 (36) | 0.98 (25.8)
  5 ms | samples | stamps | 1.03 (34) | 0.97 (24.9)
 20 ms | samples | stamps | 1.00 (33) | 0.97 (24.9)
  5 ms | samples | mean | 3.63 (120) | 0.97 (27.2)
 20 ms | samples | mean | 40.63 (1343) | 0.97 (28.1)
  5 ms | stamps | stamps | 3.96 (131) | 0.98 (25.6)
 20 ms | stamps | stamps | 55.88 (1847) | 0.97 (23.8)
```

In a scratch run of 48 logs with noisy stamps, 45 of the 54 alarms an hour
at 20 ms were on the heading column. `--fixed-step` goes back to one step
length and makes noisy stamps harmless. I see no way to tell the two cases
apart from the stamps alone; running a log both ways and keeping the quieter
one is the practical check.

Still refused: any log with a missing row. The gyro reading for the lost
time is gone, so the heading needs extra process noise over the gap.

## 2026-12-31

Logs with missing rows go through detect now. The lost rows are put back
empty, with the yaw rate on a straight line across the gap, and the filter
predicts through them.

The line alone is no good: the turn it misses goes into the heading as if the
gyro had measured it. The first table is that, for two gaps a minute (40 logs
per row). The second has process noise for the missed turn, measured on
the rest of the same log, and sqrt(m) times the acceleration sd over m rows
(`python experiments/missing_rows.py`):

```
gap   | no spread, alarms/h along, across, speed, heading
0.1 s | 4.1, 17.1, 0.0, 22.7
  1 s | 3.5, 70.1, 0.0, 338.8
  3 s | 36.8, 533.4, 0.0, 1213.0
GNSS  | gap   | clean/h (alarms, h) | found (delay s): drag-across 0.05 | drag-along 0.05 | jump 5
10 Hz |   0 s | 1.09 (36, 33 h) | 0.98 (25.8) | 1.00 (24.2) | 1.00 (0.6)
10 Hz | 0.1 s | 1.15 (38, 33 h) | 0.98 (26.2) | 1.00 (24.6) | 1.00 (0.6)
10 Hz |   1 s | 1.06 (35, 33 h) | 0.98 (27.0) | 0.90 (35.1) | 1.00 (0.6)
10 Hz |   3 s | 1.03 (34, 33 h) | 0.80 (38.1) | 0.84 (37.6) | 0.92 (0.6)
 1 Hz |   0 s | 1.22 (40, 33 h) | 0.95 (75.0) | 0.97 (69.0) | 1.00 (5.0)
 1 Hz | 0.1 s | 1.28 (42, 33 h) | 0.95 (76.0) | 0.97 (70.0) | 1.00 (5.0)
 1 Hz |   1 s | 0.61 (20, 33 h) | 0.89 (75.0) | 0.63 (102.0) | 0.97 (6.0)
 1 Hz |   3 s | 0.43 (14, 33 h) | 0.63 (122.0) | 0.49 (142.0) | 0.74 (5.0)
```

The clean rate stays down, and the bill comes in detection. At 1 Hz the clean
rate even halves with 1 s gaps, probably for the same reason the drags get
lost: each gap loosens position, heading and speed, and the next fixes pull them back in
with small innovations. In the 3 s jump cells (0.92 and 0.74) about one log in
ten has a gap over the start of the jump at 60 s.

The simulated yaw rate is drawn new on every row, which is the worst case for
a straight line. A scratch run on smooth steering (`simulate_in_room` in a
100 m square, 40 logs, 3 s gaps) gave 1.0 alarms/h with the measured noise and
about 2850 without, so the noise is not only there for the white rate.

The 10 s limit is a choice. In another scratch run, 10 and 20 s gaps once a
minute gave no more false alarms than 5 s ones, except one 20 s log refused
for never having enough rows in a stretch to measure the turns on.

## 2027-01-01

Check of the whole repo before 1.0. The command line first:

- `detect --out` to a path that cannot be written ended in a traceback, and
  Python exits with 1 for that, the status that means alarms. Now 2. With
  `--out` set to the log itself it replaced the log with the output; refused
  now.
- `simulate` wrote times with 6 digits, so from 1000 s on a `--jitter-s` log
  had its stamps rounded to 10 ms. Eight clean 2 h logs with 20 ms jitter:
  39 alarms with the rounding, 8 without. uneven_steps.py was not hit, its
  logs are 600 s.

Then 16 lines of the package broken on purpose, one at a time. Three went
unnoticed by the tests: the step length in the gyro offset walk, the sign of
the start correlation between speed and wheel scale, and the penalty left off
the intercept in the logistic fit. Each has a test now.

Reran 13 scripts from a fresh clone: the nine single-core ones, which had not
been run since the filter got its later states, then detector_table,
lidar_alarms, lidar_residuals and wheel_slip. All the numbers are the same as
in the entries above, and the figure comes out byte for byte. Not rerun: the
rest of the December scripts.

The one claim that did not hold was about the simulated drives, "about 2 m/s"
and smooth. 100 runs of 600 s: speed median 2.3 m/s, 5 to 95 % 0.9 to 4.3,
slower than 0.2 m/s somewhere in 7 runs. Near zero speed the heading, taken
from the velocity, can swing round within a step: peak yaw rate 0.4 rad/s in
the median run, over 1.2 in one of ten, 30 in the worst. HOW_IT_WORKS.md has
the spread now. I left the generator alone, since every result uses it.

## 2027-01-02

Went through the sensor models asking what a log from outside would break.
The magnetometer points to magnetic north, the fixes do not, and detect had
no way to be told the angle. HOW_IT_WORKS.md listed "no declination" as an
assumption of the simulator only, but it was one of the detector too.
100 clean logs per row, 16.7 h (`python experiments/declination.py`):

```
declination | told | alarms/h along, across, speed, heading | logs alarmed
      0 deg |  0 | 0.7, 0.5, 0.0, 0.0 | 0.20
      1 deg |  0 | 0.8, 9.2, 0.0, 0.0 | 0.28
      2 deg |  0 | 1.6, 29.0, 0.0, 0.2 | 0.43
      5 deg |  0 | 7.4, 105.7, 0.0, 2.9 | 0.58
     10 deg |  0 | 24.3, 259.1, 0.0, 18.2 | 0.81
     20 deg |  0 | 72.1, 602.4, 0.0, 85.6 | 0.95
     20 deg | 20 | 0.6, 0.7, 0.0, 0.0 | 0.20
     20 deg | 19 | 0.8, 9.4, 0.0, 0.0 | 0.28
```

`--declination-deg` on detect and simulate. Being 1 deg wrong already costs
9 an hour, so the mounting angle of the magnetometer has to be known that
well too. Nearly all the alarms are on the across column and few on the
heading one. My reading: the magnetometer corrects the heading on every row,
so the heading follows it and the fixes land to one side of the track.

Not tried: estimating the angle as a state. It would be one more place for a
sideways drag to hide, and the worst one, since a drag at a steady speed is a
constant angle.
