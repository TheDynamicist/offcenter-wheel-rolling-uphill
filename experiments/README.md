# Predict → Run → Explain

Choose [MATLAB](../offcenter_mass_rolling_uphill.m) or [Python](../offcenter_mass_rolling_uphill.py). Before each run, write down your prediction and one reason for it. Edit **Physical parameters**, save, and run the whole file. Keep `phi0` and `omega0` at zero. The wheel starts from rest with any offset pointing uphill.

Watch `s`, the signed displacement of the geometric center $O$ along the incline. Positive is uphill. Use the simulated time in `time` for measurements. The animation plays at quarter speed.

## 1. What happens when the centers coincide?

Set `r = 0` in either file. Leave the incline at $12^\circ$. Which way will the wheel start rolling? Use the printed angular acceleration and $R = 0.20$ m to find the acceleration of $O$ along the ramp.

<details>
<summary>Check your explanation</summary>

The wheel rolls downhill. With $G$ at $O$, any uphill motion would raise the center of mass. The rolling constraint gives $\ddot{s}=R\alpha$, so the initial acceleration along the ramp is $0.20(-7.55)\approx -1.51$ m/s².

</details>

## 2. How much offset does it take to climb?

Run wheel A with `r = 0.30*R` and wheel B with `r = 0.15*R`. Which wheel climbs? Sketch the vertical line of action of the weight through $G$ for each wheel. Where does it pass relative to the contact point?

<details>
<summary>Check your explanation</summary>

A climbs and B rolls downhill. For this release, the horizontal distance from the contact point to $G$ is $r\cos\theta-R\sin\theta$, positive to the right. A positive distance gives a clockwise moment of the weight and an uphill start. The cutoff is $r/R=\tan 12^\circ\approx 0.213$. At equality the weight passes through the contact point and the wheel is in unstable equilibrium.

Wheel B’s run ends at **3.14 s**. The required friction reaches the static limit $|F|=0.60N$. The wheel is still moving, but the rolling constraint can no longer describe what comes next.

</details>

### Where does wheel A get its kinetic energy?

Restore the default wheel A with `r = 0.30*R`, a 12° ramp and the 0.35 inertia factor. At **0.50 s**, do you expect $O$ and $G$ to be above or below their release heights?

Run the file. In the MATLAB Command Window or the IDLE Shell after closing the plot, read $s$, $\Delta y_O$ and $\Delta y_G$ in millimeters, then $\Delta U$ and kinetic energy in joules.

```matlab
[~, k] = min(abs(time - 0.50));
1000 * [s(k), yO(k) - yO(1), yG(k) - yG(1)]
[potential(k) - potential(1), kinetic(k)]
```

```python
k = np.argmin(np.abs(time - 0.50))
print(1000 * np.array([s[k], yO[k] - yO[0], yG[k] - yG[0]]))
print(potential[k] - potential[0], kinetic[k])
```

<details>
<summary>Check your explanation</summary>

The wheel travels **79.33 mm** uphill along the ramp. Vertically, $O$ rises **16.49 mm** while $G$ falls **7.15 mm**. Gravity acts through $G$, so $\Delta U = mg\,\Delta y_G \approx -0.0701$ J. The wheel started from rest and now has **0.0701 J** of kinetic energy.

</details>

## 3. Will the slower wheel climb as far?

Set `r = 0.50*R` for both runs. Change only the moment of inertia about $G$ between runs.

| Run | MATLAB | Python |
| --- | --- | --- |
| 1 | `IG = 0.35*m*R^2;` | `IG = 0.35*m*R**2` |
| 2 | `IG = 0.50*m*R^2;` | `IG = 0.50*m*R**2` |

Find the **first reversal** by looking for the first change in `omega` from positive to negative. Searching for the greatest sampled displacement with MATLAB’s `max(s)` or Python’s `np.argmax(s)` can select a later climb. After each run, inspect the two samples bracketing the first reversal.

```matlab
k = find(omega < 0, 1);
[time(k-1:k), s(k-1:k)]
```

```python
k = np.flatnonzero(omega < 0)[0]
print(time[k-1:k+1], s[k-1:k+1])
```

<details>
<summary>Check your explanation</summary>

Both wheels travel about **0.485 m** uphill. The first turns between 0.76 and 0.77 s, the second between 0.82 and 0.83 s. At release and at the first turn, the wheel has zero kinetic energy. With no losses, $G$ must return to its release height. The geometry determines where that happens, and the larger inertia delays the trip.

</details>

## 4. Can wheel A climb an 18° ramp?

Restore `r = 0.30*R` and the `0.35` inertia factor. Find the cutoff angle before you run. Test your prediction with `theta = deg2rad(18);` in MATLAB or `theta = np.deg2rad(18.0)` in Python.

<details>
<summary>Check your explanation</summary>

Wheel A starts downhill. Its cutoff angle is $\arctan(0.30)\approx 16.70^\circ$. Try $16^\circ$ and $17^\circ$ and check the sign of the printed initial angular acceleration.

At 18° the simulation reaches the static friction limit at **2.20 s**. The wheel is still rolling downhill when the calculation ends.

</details>
