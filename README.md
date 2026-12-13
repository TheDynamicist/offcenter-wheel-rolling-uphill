# Can gravity make a wheel roll uphill?

**The Dynamicist** · Making Sense of Motion · James Gibert

Release a wheel from rest on a 12° ramp. Its center of mass is 6 cm uphill of its geometric center. **Which way does it roll?** Run either simulation, then move the center of mass to 3 cm and try again.

[MATLAB script](offcenter_mass_rolling_uphill.m) · [Python script](offcenter_mass_rolling_uphill.py) · [Predict → Run → Explain](exercises/README.md) · [Watch the earlier video on the physics](https://youtu.be/9cgg_NbSGuw)

![A stick figure watches a wheel climb. The geometric center O rises along the ramp while the orange center of mass G initially drops.](figures/wheel.png)

Gravity acts through the center of mass $G$ of the whole wheel. Its potential energy is $mg y_G$. When $G$ drops, that energy can become kinetic energy even while the geometric center $O$ climbs.

## Run the simulation

Choose **Code → Download ZIP** on GitHub and unzip the folder. Each program runs independently. Start with the defaults for wheel A, then change one value under **Physical parameters** and run the whole file again.

### MATLAB

Open [offcenter_mass_rolling_uphill.m](offcenter_mass_rolling_uphill.m) in MATLAB and click **Run**. The script uses base MATLAB and `ode45`. For wheel A, use the Command Window to inspect the two samples bracketing its first reversal.

```matlab
k = find(omega < 0, 1);
[time(k-1:k), s(k-1:k)]
```

### Python

Open [offcenter_mass_rolling_uphill.py](offcenter_mass_rolling_uphill.py) in IDLE and press **F5**. The script uses NumPy, SciPy and Matplotlib. Close the figure, then enter these lines in the IDLE Shell to inspect wheel A’s first reversal.

```python
k = np.flatnonzero(omega < 0)[0]
print(time[k-1:k+1], s[k-1:k+1])
```

<details>
<summary>First run or missing Python packages?</summary>

In the IDLE Shell, run the two lines below once. They use the Python installation that runs your copy of IDLE.

```python
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "numpy", "scipy", "matplotlib>=3.6"])
```

Restart IDLE and press **F5** in the script window. For a terminal or virtual environment, run `python -m pip install -r requirements.txt` from the unzipped folder.

</details>

**Check your first run.** With the default settings, $O$ travels about **0.348 m uphill** before reversing at **1.18 s**. At the first turn, `omega` changes from positive to negative. Searching for the greatest saved displacement can pick a later climb. Use the values in `time` to measure motion because the animation plays at quarter speed.

[Try the four experiments, including the energy check at 0.50 s →](exercises/README.md)

<details>
<summary>Compare wheels A and B in one IDLE session</summary>

Start with wheel A’s results in the Shell. F5 normally restarts the Shell, so call `main` directly for wheel B. Save both A arrays because B reaches the static friction limit earlier. Enter the lines one at a time.

```python
timeA = time.copy()
sA = s.copy()
r = 0.15 * R
time, state, p, fig = main(animate=False)
```

Close the figure, then plot each displacement against its own time array.

```python
plt.figure()
plt.plot(timeA, sA, label="Wheel A")
plt.plot(time, s, label="Wheel B")
plt.xlabel("Time [s]")
plt.ylabel("Displacement of O along the incline [m]")
plt.legend()
plt.grid()
plt.show()
```

</details>

<details>
<summary>Translate between MATLAB and Python</summary>

| Operation | MATLAB | Python |
| --- | --- | --- |
| Build a parameter vector | `[m, R, r, IG, g, theta, muStatic]` | `np.array([m, R, r, IG, g, theta, mu_static])` |
| Convert degrees to radians | `deg2rad(12)` | `np.deg2rad(12)` |
| Evaluate a sine | `sin(theta)` | `np.sin(theta)` |
| Square each angular speed | `omega.^2` | `omega**2` |
| Integrate the state equations | `ode45` | `solve_ivp` with `method="RK45"` |
| Read all saved angles | `state(:,1)` | `state[:, 0]` |
| Plot displacement | `plot(time, s)` | `plt.plot(time, s)` followed by `plt.show()` |

</details>

## Follow the Newton–Euler model

The axes stay fixed. $\mathbf{i}'$ points uphill and $\mathbf{j}'$ points away from the ramp. The incline angle is $\theta$. The wheel angle $\phi$ increases clockwise from the position where $OG$ points uphill. The wheel radius is $R$ and the offset $OG$ has length $r$.

![Free-body diagram showing weight at G and the contact forces at P, next to the acceleration diagram with clockwise angular acceleration and fixed ramp axes.](figures/newton-euler.png)

1. **Draw the free-body and acceleration diagrams.** Show the weight at $G$ and the friction and normal forces at the contact point. On a separate diagram, show the acceleration of $G$ and the angular acceleration $\alpha$. The scripts call the two components along $x'$ and $y'$ `aG_i` and `aG_j`.
2. **Apply Newton–Euler kinetics.** Resolve the two force balances along the fixed axes and take moments about $G$. Choose friction $F$ positive uphill and moments positive clockwise.
3. **Write the kinematics.** Rolling without slip gives $s=R(\phi-\phi_0)$, the signed displacement of $O$ along the incline from release. Thus $\mathbf{a}_O=\ddot{s}\,\mathbf{i}'=R\alpha\,\mathbf{i}'$. Use rigid-body acceleration to connect $O$ to $G$.
4. **Reduce to the equation of motion.** Substitute the acceleration components into the force balances and eliminate $F$ and $N$ from the moment balance. Both scripts do this in `wheel_dynamics`.

$$
B = I_G + m(R^2+r^2-2Rr\sin\phi)
$$

$$
B\alpha = mg\left[r\cos(\theta-\phi)-R\sin\theta\right] + mRr\cos\phi\,\omega^2
$$

Both solvers advance the same two states, $\dot{\phi}=\omega$ and $\dot{\omega}=\alpha$. Each row of `state` contains the angle and angular velocity at one saved time. In Python, `solution.y.T` puts the output of `solve_ivp` (RK45) in this order.

**Model limits.** The wheel is rigid and the ramp is fixed. The model neglects drag and rolling resistance. The calculation stops if the normal force reaches zero or the required friction reaches the static limit. Sliding and flight require different equations.

## Credits

James Gibert developed this teaching example for **The Dynamicist** with AI assistance. Both illustrations come from the channel’s Manim animation. The uphill tires in [Honda’s *Cog*](https://www.honda.co.uk/engineroom/cog/) inspired the question. The mechanics problem draws on the Spring 2016 Dynamics Area Exam, Problem 2.

## License

Copyright © 2026 James Gibert. The [MIT License](LICENSE) covers the MATLAB and Python source files. Keep the copyright and license notices with copies of the code. The lesson text, exercises, artwork and channel branding are excluded from this license.
