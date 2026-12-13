"""The Dynamicist | Can gravity make a wheel roll uphill?
Copyright (c) 2026 James Gibert | Developed with AI assistance
SPDX-License-Identifier: MIT

In IDLE, press F5 to run wheel A. Close the figure, then try these in the Shell.
    s[:5]                       # Displacement of O over the first five samples
    sDDot[0]                    # Initial acceleration of O along the ramp
    s.max()                     # Greatest saved displacement on any climb

For wheel A, the first negative omega marks the sample just after the
first reversal. A later climb can have the largest saved displacement.
    k = np.flatnonzero(omega < 0)[0]
    print(time[k-1:k+1], s[k-1:k+1])

F5 normally restarts the Shell. To compare A and B in the same session,
save both arrays below. The wheels can reach the rolling limit at different
times. Enter each line in the Shell and close the second figure to continue.
    timeA = time.copy()
    sA = s.copy()
    r = 0.15 * R
    time, state, p, fig = main(animate=False)
    plt.figure()
    plt.plot(timeA, sA, label="Wheel A")
    plt.plot(time, s, label="Wheel B")
    plt.xlabel("Time [s]")
    plt.ylabel("Displacement of O along the incline [m]")
    plt.legend()
    plt.grid()
    plt.show()

Change the inputs below to test a prediction. For the four-step derivation,
read wheel_dynamics. The only packages needed are NumPy, SciPy and Matplotlib.

O is the geometric center. G is the center of mass of the entire wheel.
The wheel rolls without slipping on a straight, fixed ramp. We neglect drag
and rolling resistance. Can O rise while G falls?
"""

import numpy as np                     # Vectors and numerical calculations
import matplotlib.pyplot as plt        # Graphs and animation
from scipy.integrate import solve_ivp   # Integrate the equations of motion


# Physical parameters
m = 1.0                     # Mass of the wheel [kg]
R = 0.20                    # Rolling radius [m]
r = 0.30 * R                # Distance from O to G [m]
IG = 0.35 * m * R**2        # Mass moment of inertia about G [kg m^2]
g = 9.81                    # Gravitational acceleration [m/s^2]
theta = np.deg2rad(12.0)    # Incline angle, converted to radians
mu_static = 0.60            # Coefficient of static friction

# Initial conditions
# Measure phi clockwise from the position where OG points uphill.
phi0 = 0.0                  # Initial wheel angle [rad]
omega0 = 0.0                # Initial angular velocity [rad/s]

# Simulation settings
final_time = 3.2            # Duration [s]
output_step = 0.01          # Maximum interval between saved values [s]
animate = True              # Use False for a still wheel and complete graphs
playback_speed = 0.25       # Quarter speed affects only the animation

# Predict -> Run -> Explain
# Start each experiment from rest with phi0 = 0. Predict before you run.
# Balanced wheel    Set r = 0. Which way does O accelerate?
# Offset            Compare r = 0.30 * R and 0.15 * R at 12 degrees.
# Energy            For wheel A at 0.50 s, compare yO and yG with their
#                   release heights. How much kinetic energy did it gain?
#                   k = np.argmin(np.abs(time - 0.50))
#                   print(s[k], yO[k] - yO[0], yG[k] - yG[0])
#                   print(potential[k] - potential[0], kinetic[k])
# Inertia           Set r = 0.50 * R. Use 0.35 and 0.50 for the factor in IG.
#                   Compare the first reversals using the Shell example above.
# Steeper ramp      Restore r = 0.30 * R and IG = 0.35 * m * R**2.
#                   Will the wheel climb with theta = np.deg2rad(18.0)?
# In a real wheel, moving ballast can change both r and IG.


def main(animate=True, save_figure=None, show=True):
    """Run the lesson and return time, state, the parameter vector and the figure."""
    # ----------------------------------------------------------------------
    # IDLE workspace
    # "global" keeps these results available by name after the plot closes.
    # Each run replaces them. Copy any arrays you want to compare first.
    # ----------------------------------------------------------------------
    global p, initial_state, requested_time, fig, alpha0, F0, N0
    global time, state, phi, omega, alpha, s, sDot, sDDot
    global F, N, aG_i, aG_j, xO, yO, xG, yG, vG_i, vG_j
    global kinetic, potential, totalEnergy, momentError, energyError
    global event_time, event_state, event_number

    # Build the vectors each run so edits in the Shell take effect.
    # The parameters stay constant. The state evolves with time.
    p = np.array([m, R, r, IG, g, theta, mu_static])
    initial_state = np.array([phi0, omega0])

    # Solve the equations of motion
    if final_time <= 0 or output_step <= 0 or playback_speed <= 0:
        raise ValueError("Time settings and playback speed must be positive.")
    intervals = int(np.ceil(final_time / output_step))
    requested_time = np.linspace(0.0, final_time, intervals + 1)
    time, state, event_time, event_state, event_number = simulate_wheel(
        initial_state, requested_time, p
    )

    # Read the solution. Python counts columns from zero.
    phi = state[:, 0]
    omega = state[:, 1]
    alpha, F, N = wheel_dynamics(phi, omega, p)
    aG_i, aG_j = acceleration_of_G(phi, omega, alpha, p)
    alpha0, F0, N0 = alpha[0], F[0], N[0]

    # Motion of O along the incline, measured from release and positive uphill.
    s = R * (phi - phi0)       # Signed displacement [m]
    sDot = R * omega           # Velocity component along i' [m/s]
    sDDot = R * alpha          # Acceleration component along i' [m/s^2]

    # Horizontal x and vertical y measured from the initial point of contact.
    xO = s * np.cos(theta) - R * np.sin(theta)
    yO = s * np.sin(theta) + R * np.cos(theta)
    xG = xO + r * np.cos(theta - phi)
    yG = yO + r * np.sin(theta - phi)

    # Check the model. The moment balance about G should give zero.
    momentError = r * np.cos(phi) * N - (R - r * np.sin(phi)) * F - IG * alpha

    # Only G's height enters the gravitational potential energy.
    vG_i = sDot - r * np.sin(phi) * omega
    vG_j = -r * np.cos(phi) * omega
    kinetic = 0.5 * m * (vG_i**2 + vG_j**2) + 0.5 * IG * omega**2
    potential = m * g * yG
    totalEnergy = kinetic + potential
    energyError = np.max(np.abs(totalEnergy - totalEnergy[0])) / (m * g * R)

    print(f"Initial clockwise angular acceleration = {alpha0:+.4f} rad/s^2")
    print(f"Initial acceleration of O = {sDDot[0]:+.4f} m/s^2 (uphill positive)")
    if phi0 == 0 and omega0 == 0:
        print("An uphill start requires r/R > tan(theta).")
        print(f"Here r/R = {r/R:.3f} and tan(theta) = {np.tan(theta):.3f}.")
    print(f"Largest uphill displacement of O = {s.max():.4f} m")
    print(f"Maximum moment imbalance about G = {np.max(np.abs(momentError)):.2e} N m")
    print(f"Maximum energy drift / (m*g*R) = {energyError:.2e}")
    print(f"Minimum normal force = {N.min():.4f} N")
    if np.all(N > 0):
        required_mu = np.max(np.abs(F) / N)
        print(f"Largest required |F|/N = {required_mu:.4f}, available = {mu_static:.4f}")
    if event_time.size:
        if event_number[0] == 1:
            print(f"At {time[-1]:.4f} s the normal force reached zero.")
        else:
            print(f"At {time[-1]:.4f} s friction reached its static limit.")
        print("The rolling model ends here. Sliding or flight needs a new model.")

    # Plot and animate the solution
    fig = animate_wheel(
        time, phi, p, s, sDot, (xO, yO), (xG, yG), kinetic, potential,
        animate, playback_speed, show
    )
    if save_figure is not None:
        fig.savefig(save_figure, dpi=160)
    if show and plt.fignum_exists(fig.number):
        plt.show()
    return time, state, p, fig


# Newton-Euler model | The four steps
def wheel_dynamics(phi, omega, p):
    """Find angular acceleration and both contact forces at a given state."""
    m, R, r, IG, g, theta, mu_static = p

    # STEP 1. Draw the free-body and acceleration diagrams
    # Fix i' uphill and j' perpendicular to the ramp, pointing away from it.
    # Take clockwise rotation as positive. P is the rim point now in contact.
    #
    # Free-body diagram         Acceleration diagram
    #   Weight m*g down at G      aG_i along i' at G
    #   Friction F uphill at P    aG_j along j' at G
    #   Normal N outward at P     alpha clockwise
    # The arrows set the positive directions. A negative F points downhill.

    # STEP 2. Apply Newton-Euler kinetics
    # Along i'    F - m*g*sin(theta) = m*aG_i
    # Along j'    N - m*g*cos(theta) = m*aG_j
    # About G     r*cos(phi)*N - (R - r*sin(phi))*F = IG*alpha
    # Weight passes through G, so its moment about G is zero.

    # STEP 3. Write the rolling and rigid-body kinematics
    # No slip gives s = R*(phi - phi0), sDot = R*omega, sDDot = R*alpha.
    # At contact the rim point P has zero velocity and aP = R*omega**2*j'.
    # From P to O, aO = aP + R*alpha*i' - R*omega**2*j'.
    # The two j' terms cancel, leaving aO = sDDot*i'.
    #
    # From O to G, rOG = r*cos(phi)*i' - r*sin(phi)*j'.
    # Apply aG = aO + alphaVector x rOG + omegaVector x (omegaVector x rOG).
    # Both angular vectors point into the page for positive rotation.
    #   aG_i = sDDot - r*sin(phi)*alpha - r*cos(phi)*omega**2
    #   aG_j =       - r*cos(phi)*alpha + r*sin(phi)*omega**2

    # STEP 4. Reduce to one equation of motion
    # Solve the force balances for F and N and insert them into the
    # moment balance about G. This eliminates both contact forces.
    #
    #   r*cos(phi)*m*(aG_j + g*cos(theta))
    #     - (R - r*sin(phi))*m*(aG_i + g*sin(theta)) = IG*alpha
    #
    # Substitute Step 3 and collect the terms in alpha. Their coefficient
    # B depends on the wheel angle and is always positive.
    #
    # B*alpha = m*g*[r*cos(theta - phi) - R*sin(theta)]
    #           + m*R*r*cos(phi)*omega**2
    #
    # Evaluate the reduced equation first. NumPy applies these operations
    # to a single state during integration or to all saved states at once.
    B = IG + m * (R**2 + r**2 - 2 * R * r * np.sin(phi))
    gravity_term = m * g * (r * np.cos(theta - phi) - R * np.sin(theta))
    motion_term = m * R * r * np.cos(phi) * omega**2
    alpha = (gravity_term + motion_term) / B

    # With alpha known, return to Step 3 for the acceleration of G.
    aG_i, aG_j = acceleration_of_G(phi, omega, alpha, p)

    # Return to Step 2 for the contact forces needed to maintain rolling.
    F = m * aG_i + m * g * np.sin(theta)
    N = m * aG_j + m * g * np.cos(theta)
    return alpha, F, N


def acceleration_of_G(phi, omega, alpha, p):
    """Resolve the rigid-body acceleration along the fixed primed axes."""
    m, R, r, IG, g, theta, mu_static = p
    sDDot = R * alpha

    # Along i', all three terms contribute.
    aG_i = (
        sDDot                         # Translation of O
        - r * np.sin(phi) * alpha     # Angular acceleration
        - r * np.cos(phi) * omega**2  # Centripetal acceleration
    )

    # Along j', O has zero acceleration on a straight ramp.
    aG_j = (
        -r * np.cos(phi) * alpha      # Angular acceleration
        + r * np.sin(phi) * omega**2  # Centripetal acceleration
    )
    return aG_i, aG_j


# State equations for SciPy
def wheel_ode(time, state, p):
    """The state is [phi, omega]. Its time derivative is [omega, alpha]."""
    phi, omega = state
    alpha, F, N = wheel_dynamics(phi, omega, p)
    return np.array([omega, alpha])


def simulate_wheel(initial_state, requested_time, p):
    """Integrate to the first rolling limit. Each output row is [phi, omega]."""
    p = np.asarray(p, dtype=float)
    initial_state = np.asarray(initial_state, dtype=float)
    requested_time = np.asarray(requested_time, dtype=float)
    check_inputs(initial_state, requested_time, p)

    # Like MATLAB's ode45, RK45 chooses its internal time steps.
    # t_eval specifies when to save results. The comma in args=(p,) makes
    # a one-item tuple. SciPy passes the entire parameter vector as one
    # extra argument to wheel_ode and both rolling-limit functions.
    m, R, r, IG, g, theta, mu_static = p
    interval = (requested_time[0], requested_time[-1])
    limits = (normal_contact_limit, static_friction_limit)
    solution = solve_ivp(
        wheel_ode, interval, initial_state,
        method="RK45", t_eval=requested_time,
        args=(p,), events=limits,
        rtol=1e-9, atol=1e-11,
        max_step=0.01 * np.sqrt(R / g)
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    time = solution.t
    state = solution.y.T     # Transpose once so each row is one saved instant.

    # A limit may fall between requested times. Include the exact stopping
    # state once. Event 1 is lift-off and event 2 is the static friction limit.
    event_time = np.empty(0)
    event_state = np.empty((0, 2))
    event_number = np.empty(0, dtype=int)
    for index, times in enumerate(solution.t_events):
        if times.size:
            event_time = times[:1]
            event_state = solution.y_events[index][:1]
            event_number = np.array([index + 1])
            before_limit = time < event_time[0]
            time = np.append(time[before_limit], event_time)
            state = np.vstack((state[before_limit], event_state))
            break

    return time, state, event_time, event_state, event_number


# Limits of rolling without slipping
def normal_contact_limit(time, state, p):
    """The ramp can push on the wheel only while N is positive."""
    phi, omega = state
    alpha, F, N = wheel_dynamics(phi, omega, p)
    return N


def static_friction_limit(time, state, p):
    """How much static friction is still available?"""
    m, R, r, IG, g, theta, mu_static = p
    phi, omega = state
    alpha, F, N = wheel_dynamics(phi, omega, p)
    return mu_static * N - abs(F)


# Stop when either quantity decreases to zero.
normal_contact_limit.terminal = True
normal_contact_limit.direction = -1
static_friction_limit.terminal = True
static_friction_limit.direction = -1


def check_inputs(initial_state, requested_time, p):
    """Check the wheel geometry, time samples and initial contact forces."""
    if p.shape != (7,) or not np.all(np.isfinite(p)):
        raise ValueError("Supply seven finite physical parameters in p.")
    if initial_state.shape != (2,) or not np.all(np.isfinite(initial_state)):
        raise ValueError("Supply two finite initial values [phi0, omega0].")
    if (requested_time.ndim != 1 or requested_time.size < 2
            or not np.all(np.isfinite(requested_time))
            or requested_time[0] != 0 or np.any(np.diff(requested_time) <= 0)):
        raise ValueError("Requested times must start at zero and increase.")

    m, R, r, IG, g, theta, mu_static = p
    if m <= 0 or R <= 0 or g <= 0 or IG <= 0 or not 0 <= r < R:
        raise ValueError("Require m, R, g, IG > 0 and 0 <= r < R.")
    # Parallel-axis theorem. All the mass must fit inside the rim.
    if IG + m * r**2 > m * R**2 * (1 + 1e-12):
        raise ValueError("Inertia about O exceeds m*R**2.")
    if not 0 <= theta < np.pi / 2 or mu_static < 0:
        raise ValueError("Require 0 <= theta < pi/2 and mu_static >= 0.")

    phi0, omega0 = initial_state
    alpha0, F0, N0 = wheel_dynamics(phi0, omega0, p)
    if N0 <= 0 or abs(F0) > mu_static * N0:
        raise ValueError("The wheel cannot roll without slip at release.")


def animate_wheel(time, phi, p, s, sDot, O, G, kinetic, potential,
                  animate, playback_speed, show):
    """Draw the wheel and two graphs using the solution already computed."""
    m, R, r, IG, g, theta, mu_static = p
    xO, yO = O
    xG, yG = G
    total_energy = kinetic + potential

    blue = (0.10, 0.35, 0.70)
    orange = (0.85, 0.35, 0.05)
    green = (0.10, 0.55, 0.30)
    fig = plt.figure("Off-center mass rolling uphill", figsize=(11, 7.6),
                     facecolor="white", layout="constrained", clear=True)
    ax_wheel = fig.add_subplot(2, 2, (1, 2))
    ax_height = fig.add_subplot(2, 2, 3)
    ax_energy = fig.add_subplot(2, 2, 4)

    # Draw the wheel to scale.
    x_limits = np.array([np.min(xO) - 1.5 * R, np.max(xO) + 1.5 * R])
    y_limits = [np.min(x_limits * np.tan(theta)) - 0.3 * R,
                np.max(yO) + 1.5 * R]
    ax_wheel.plot(x_limits, x_limits * np.tan(theta), "k-", linewidth=2)
    ax_wheel.set(xlim=x_limits, ylim=y_limits,
                 xlabel="Horizontal position [m]", ylabel="Vertical position [m]")
    ax_wheel.set_aspect("equal", adjustable="box")
    ax_wheel.grid(True)
    circle_angle = np.linspace(0, 2 * np.pi, 121)
    wheel, = ax_wheel.plot([], [], color=blue, linewidth=2.5)
    spoke, = ax_wheel.plot([], [], color=blue, linewidth=1)
    mass_path, = ax_wheel.plot([], [], ":", color=orange, linewidth=1.5)
    center_O, = ax_wheel.plot([], [], "o", color=blue, label="O: geometric center")
    center_G, = ax_wheel.plot([], [], "o", color=orange, markersize=9,
                              label="G: whole-body center of mass")
    contact, = ax_wheel.plot([], [], "ko", markersize=4)
    weight = ax_wheel.quiver(xG[0], yG[0], 0, -0.55 * R,
                             angles="xy", scale_units="xy", scale=1,
                             color=orange, label="Weight direction")
    label_O = ax_wheel.text(0, 0, "O", color=blue, fontweight="bold", ha="right")
    label_G = ax_wheel.text(0, 0, "G", color=orange, fontweight="bold")
    if r == 0:
        label_O.set(text="O=G", ha="center", va="center", fontsize=8)
        label_G.set_visible(False)
    ax_wheel.legend(handles=[center_O, center_G, weight],
                    loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)

    # Compare the vertical motion of O and G.
    ax_height.plot(time, yO - yO[0], color=blue, label="Geometric center O")
    # When O and G coincide, dashes let students see both curves.
    style = "--" if r == 0 else "-"
    ax_height.plot(time, yG - yG[0], style, color=orange, label="Center of mass G")
    height_O, = ax_height.plot([], [], "o", color=blue)
    height_G, = ax_height.plot([], [], "o", color=orange)
    ax_height.set(xlabel="Time [s]", ylabel="Vertical change from release [m]",
                  title="Vertical motion of O and G")
    ax_height.grid(True)
    ax_height.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                     ncol=2, fontsize=9)

    # Compare gains in kinetic energy with losses in potential energy.
    ax_energy.plot(time, kinetic, color=blue, label="Kinetic T")
    ax_energy.plot(time, potential - potential[0], color=orange,
                   label="Potential U-U(0)")
    ax_energy.plot(time, total_energy - total_energy[0], "--", color=green,
                   label="Total E-E(0)")
    energy_K, = ax_energy.plot([], [], "o", color=blue)
    energy_U, = ax_energy.plot([], [], "o", color=orange)
    ax_energy.set(xlabel="Time [s]", ylabel="Energy [J]",
                  title="Mechanical energy check")
    ax_energy.grid(True)
    ax_energy.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                     ncol=3, fontsize=9, columnspacing=1)

    # Play the saved motion.
    # Only the drawing is slowed. Close the figure to stop playback.
    # A static run keeps the release geometry beside the full history plots.
    if show:
        plt.show(block=False)
    frames = range(len(time)) if animate and show else range(1)
    for k in frames:
        if not plt.fignum_exists(fig.number):
            break
        wheel.set_data(xO[k] + R * np.cos(circle_angle),
                       yO[k] + R * np.sin(circle_angle))
        spoke.set_data([xO[k], xO[k] + R * np.cos(theta - phi[k])],
                       [yO[k], yO[k] + R * np.sin(theta - phi[k])])
        mass_path.set_data(xG[:k+1], yG[:k+1])
        center_O.set_data([xO[k]], [yO[k]])
        center_G.set_data([xG[k]], [yG[k]])
        contact.set_data([s[k] * np.cos(theta)], [s[k] * np.sin(theta)])
        weight.set_offsets([[xG[k], yG[k]]])
        if r == 0:
            label_O.set_position((xO[k], yO[k] + 0.53 * R))
        else:
            label_O.set_position((xO[k] - 0.14 * R, yO[k] + 0.14 * R))
            label_G.set_position((xG[k] + 0.10 * R, yG[k] + 0.14 * R))
        height_O.set_data([time[k]], [yO[k] - yO[0]])
        height_G.set_data([time[k]], [yG[k] - yG[0]])
        energy_K.set_data([time[k]], [kinetic[k]])
        energy_U.set_data([time[k]], [potential[k] - potential[0]])
        ax_wheel.set_title(
            f"t = {time[k]:.2f} s   |   s = {s[k]:+.3f} m"
            f"   |   ds/dt = {sDot[k]:+.3f} m/s", fontsize=11
        )
        if animate and show:
            fig.canvas.draw_idle()
            if k < len(time) - 1:
                plt.pause((time[k+1] - time[k]) / playback_speed)
    return fig


# F5 runs the lesson. Importing this file lets you use its functions separately.
if __name__ == "__main__":
    main(animate=animate)
