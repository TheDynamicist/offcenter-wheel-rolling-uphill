%% The Dynamicist | Can gravity make a wheel roll uphill?
% Copyright (c) 2026 James Gibert | Developed with AI assistance
% SPDX-License-Identifier: MIT
%
% Run this whole file in MATLAB. Change the inputs below to test a prediction.
% To follow the chalkboard derivation, find the function wheel_dynamics.
%
% O is the geometric center. G is the center of mass of the entire wheel.
% The wheel is rigid and rolls without slipping on a fixed, straight ramp.
% We neglect drag and rolling resistance. Can O rise while G falls?

%% Physical parameters
m        = 1.0;           % Mass of the wheel [kg]
R        = 0.20;          % Rolling radius [m]
r        = 0.30*R;        % Distance from O to G [m]
IG       = 0.35*m*R^2;    % Mass moment of inertia about G [kg m^2]
g        = 9.81;          % Gravitational acceleration [m/s^2]
theta    = deg2rad(12);   % Incline angle, converted to radians
muStatic = 0.60;          % Coefficient of static friction

% The parameter vector p stays constant throughout a run.
p = [m, R, r, IG, g, theta, muStatic];

%% Initial conditions
% Measure phi clockwise from the position where OG points uphill.
% The state contains the wheel angle phi and its time derivative omega.
phi0   = 0;               % Initial angle [rad]
omega0 = 0;               % Initial angular velocity [rad/s]
initialState = [phi0; omega0];

%% Simulation settings
finalTime     = 3.2;      % Duration [s]
outputStep    = 0.01;     % Maximum interval between saved values [s]
animate       = true;     % Use false for a still wheel and complete graphs
playbackSpeed = 0.25;     % Quarter speed affects only the animation

check_inputs(p, finalTime, outputStep, playbackSpeed);
[alpha0, F0, N0] = wheel_dynamics(phi0, omega0, p);
assert(N0 > 0 && abs(F0) <= muStatic*N0, ...
       'The wheel cannot maintain rolling contact without slip at release.');

%% Solve the equations of motion
% wheel_ode returns the rates [omega; alpha] for the state [phi; omega].
% ode45 chooses its internal steps. We choose when to save the solution.
requestedTime = linspace(0, finalTime, ceil(finalTime/outputStep) + 1);
options = odeset('RelTol', 1e-9, 'AbsTol', 1e-11, ...
                 'MaxStep', 0.01*sqrt(R/g), ...
                 'Events', @(t,state) rolling_limits(t,state,p));

[time, state, eventTime, eventState, eventNumber] = ode45( ...
    @(t,state) wheel_ode(t,state,p), requestedTime, initialState, options);

% Stop at the first loss of contact or limit of static friction.
if ~isempty(eventTime)
    [time, state] = stop_at_limit(time, state, eventTime, eventState, eventNumber);
end

%% Read the solution in the MATLAB Workspace
% Each row of state describes the wheel at one saved time.
phi   = state(:,1);
omega = state(:,2);
[alpha, F, N, aG_i, aG_j] = wheel_dynamics(phi, omega, p);

% Motion of O along the ramp, measured from release and positive uphill.
s     = R*(phi - phi0);   % Signed displacement [m]
sDot  = R*omega;          % Velocity component along i' [m/s]
sDDot = R*alpha;          % Acceleration component along i' [m/s^2]

% Horizontal x and vertical y measured from the initial point of contact.
xO = s*cos(theta) - R*sin(theta);
yO = s*sin(theta) + R*cos(theta);
xG = xO + r*cos(theta - phi);
yG = yO + r*sin(theta - phi);

%% Check the model
% Substitute F and N back into the moment balance about G. Expect zero.
momentError = r*cos(phi).*N - (R - r*sin(phi)).*F - IG*alpha;

% Only G's height enters the gravitational potential energy.
vG_i = sDot - r*sin(phi).*omega;
vG_j = -r*cos(phi).*omega;
kinetic     = 0.5*m*(vG_i.^2 + vG_j.^2) + 0.5*IG*omega.^2;
potential   = m*g*yG;
totalEnergy = kinetic + potential;
energyError = max(abs(totalEnergy - totalEnergy(1)))/(m*g*R);

fprintf('\nInitial clockwise angular acceleration = %+.4f rad/s^2\n', alpha0);
fprintf('Initial acceleration of O = %+.4f m/s^2 (uphill positive)\n', sDDot(1));
if phi0 == 0 && omega0 == 0
    fprintf('Uphill start requires r/R > tan(theta). Compare %.3f with %.3f.\n', ...
            r/R, tan(theta));
end
fprintf('Largest uphill displacement of O = %.4f m\n', max(s));
fprintf('Maximum moment imbalance about G = %.2e N m\n', max(abs(momentError)));
fprintf('Maximum energy drift / (m*g*R) = %.2e\n', energyError);
fprintf('Minimum normal force = %.4f N\n', min(N));
if all(N > 0)
    fprintf('Largest required |F|/N = %.4f, available = %.4f\n', ...
            max(abs(F)./N), muStatic);
end

%% Plot and animate the solution
fig = animate_wheel(time, phi, p, s, sDot, [xO, yO], [xG, yG], ...
                    kinetic, potential, animate, playbackSpeed);

%% Predict -> Run -> Explain
% Start each experiment from rest with phi0 = 0. Predict before you run.
% Balanced wheel    Set r = 0. Which way does O accelerate?
% Offset            Compare r = 0.30*R and 0.15*R at 12 degrees. Why the change?
% Inertia           Set r = 0.50*R. Try IG = 0.35*m*R^2 and 0.50*m*R^2.
%                   Compare s and time when omega first changes sign.
% Steeper ramp      Restore r = 0.30*R and IG = 0.35*m*R^2. Will the wheel
%                   climb if you set theta = deg2rad(18)?
% To compare runs, save a result (e.g. sA = s) in the Command Window.
% For a real wheel, moving ballast can change both r and IG.

%% Newton-Euler model | The four steps
function [alpha, F, N, aG_i, aG_j] = wheel_dynamics(phi, omega, p)
    % Use the same symbols as the diagrams. The friction limit uses p(7).
    m = p(1);   R = p(2);   r = p(3);
    IG = p(4);  g = p(5);   theta = p(6);

    % STEP 1. Draw the free-body and acceleration diagrams
    % Fix i' uphill and j' perpendicular to the ramp, pointing away from it.
    % Take clockwise rotation as positive. P is the rim point now in contact.
    %
    % Free-body diagram         Acceleration diagram
    %   Weight m*g down at G      aG_i along i' at G
    %   Friction F uphill at P    aG_j along j' at G
    %   Normal N outward at P     alpha clockwise
    % The arrows set the positive directions. A negative F points downhill.

    % STEP 2. Apply Newton-Euler kinetics
    % Along i'    F - m*g*sin(theta) = m*aG_i
    % Along j'    N - m*g*cos(theta) = m*aG_j
    % About G     r*cos(phi)*N - (R - r*sin(phi))*F = IG*alpha
    % Weight passes through G, so its moment about G is zero.

    % STEP 3. Write the rolling and rigid-body kinematics
    % No slip gives s = R*(phi - phi0), sDot = R*omega, sDDot = R*alpha.
    % At contact the rim point P has zero velocity and aP = R*omega^2*j'.
    % From P to O, aO = aP + R*alpha*i' - R*omega^2*j'.
    % The two j' terms cancel, leaving aO = sDDot*i'.
    %
    % From O to G, rOG = r*cos(phi)*i' - r*sin(phi)*j'.
    % Apply aG = aO + alphaVector x rOG + omegaVector x (omegaVector x rOG).
    % Both angular vectors point into the page for positive rotation.
    %   aG_i = sDDot - r*sin(phi)*alpha - r*cos(phi)*omega^2
    %   aG_j =       - r*cos(phi)*alpha + r*sin(phi)*omega^2

    % STEP 4. Reduce to one equation of motion
    % Solve the force balances for F and N and insert them into the
    % moment balance about G. This eliminates both contact forces.
    %
    %   r*cos(phi)*m*(aG_j + g*cos(theta))
    %     - (R - r*sin(phi))*m*(aG_i + g*sin(theta)) = IG*alpha
    %
    % Substitute Step 3 and collect the terms in alpha. Their coefficient
    % B depends on the wheel angle and is always positive.
    %
    % B*alpha = m*g*[r*cos(theta - phi) - R*sin(theta)]
    %           + m*R*r*cos(phi)*omega^2
    %
    % Evaluate the reduced equation first. The dots in .*, .^ and ./
    % apply the same calculation to each saved instant in a column.
    B           = IG + m*(R^2 + r^2 - 2*R*r*sin(phi));
    gravityTerm = m*g*(r*cos(theta - phi) - R*sin(theta));
    motionTerm  = m*R*r*cos(phi).*omega.^2;
    alpha       = (gravityTerm + motionTerm)./B;

    % With alpha known, return to Step 3 for the acceleration of G.
    sDDot = R*alpha;
    aG_i  = sDDot - r*sin(phi).*alpha - r*cos(phi).*omega.^2;
    aG_j  =       - r*cos(phi).*alpha + r*sin(phi).*omega.^2;

    % Return to Step 2 for the contact forces needed to maintain rolling.
    F = m*aG_i + m*g*sin(theta);
    N = m*aG_j + m*g*cos(theta);
end

%% State equations for ode45
function stateDerivative = wheel_ode(~, state, p)
    % The rates depend on the current state. Time does not appear explicitly.
    phi   = state(1);
    omega = state(2);
    alpha = wheel_dynamics(phi, omega, p);   % Only the first output is needed.
    stateDerivative = [omega; alpha];
end

%% Limits of rolling without slipping
function [value, isterminal, direction] = rolling_limits(~, state, p)
    [~, F, N] = wheel_dynamics(state(1), state(2), p);
    muStatic = p(7);

    % Rolling requires N > 0 and abs(F) <= muStatic*N.
    value      = [N; muStatic*N - abs(F)];
    isterminal = [1; 1];      % Stop at either limit.
    direction  = [-1; -1];    % Detect a margin decreasing to zero.
end

function [time, state] = stop_at_limit(time, state, eventTime, eventState, eventNumber)
    % ode45 can continue past an event in its first internal step.
    % Keep the samples before the first event and the event itself.
    beforeLimit = time < eventTime(1);
    time  = [time(beforeLimit); eventTime(1)];
    state = [state(beforeLimit,:); eventState(1,:)];

    if eventNumber(1) == 1
        fprintf('At %.4f s the normal force reached zero.\n', time(end));
    else
        fprintf('At %.4f s friction reached its static limit.\n', time(end));
    end
    fprintf('The rolling model ends here. Sliding or flight needs a new model.\n');
end

%% Check the physical inputs
function check_inputs(p, finalTime, outputStep, playbackSpeed)
    m = p(1);   R = p(2);   r = p(3);
    IG = p(4);  g = p(5);   theta = p(6);   muStatic = p(7);

    assert(m > 0 && R > 0 && g > 0, 'm, R and g must be positive.');
    assert(r >= 0 && r < R && IG > 0, 'Require 0 <= r < R and IG > 0.');
    % Parallel-axis theorem. All the mass must fit inside the rim.
    assert(IG + m*r^2 <= m*R^2*(1 + 1e-12), 'Inertia about O exceeds m*R^2.');
    assert(theta >= 0 && theta < pi/2 && muStatic >= 0, ...
           'Require 0 <= theta < pi/2 and muStatic >= 0.');
    assert(finalTime > 0 && outputStep > 0 && playbackSpeed > 0, ...
           'Time settings and playback speed must be positive.');
end

%% Wheel animation, heights and energy
function fig = animate_wheel(time, phi, p, s, sDot, O, G, ...
                             kinetic, potential, animate, playbackSpeed)
    % O and G each have two columns, horizontal position and vertical height.
    R = p(2);
    r = p(3);
    theta = p(6);
    xO = O(:,1);
    yO = O(:,2);
    xG = G(:,1);
    yG = G(:,2);
    totalEnergy = kinetic + potential;

    blue = [0.10 0.35 0.70];
    orange = [0.85 0.35 0.05];
    green = [0.10 0.55 0.30];

    fig = figure('Name', 'Off-center mass rolling uphill', ...
        'NumberTitle', 'off', 'Color', 'w', 'Position', [80 80 1100 760]);

    % Draw the ramp and wheel to scale.
    axWheel = subplot(2,2,[1 2]);
    hold on; axis equal; grid on;
    xLimits = [min(xO)-1.5*R, max(xO)+1.5*R];
    yLimits = [min(xLimits*tan(theta))-0.3*R, max(yO)+1.5*R];
    plot(xLimits, xLimits*tan(theta), 'k-', 'LineWidth', 2);
    xlim(xLimits); ylim(yLimits);
    xlabel('Horizontal position [m]'); ylabel('Vertical position [m]');

    circleAngle = linspace(0, 2*pi, 121);
    wheel = plot(nan, nan, 'Color', blue, 'LineWidth', 2.5);
    spoke = plot(nan, nan, '-', 'Color', blue, 'LineWidth', 1);
    massPath = plot(nan, nan, ':', 'Color', orange, 'LineWidth', 1.5);
    centerO = plot(nan, nan, 'o', 'Color', blue, 'MarkerFaceColor', blue);
    centerG = plot(nan, nan, 'o', 'Color', orange, ...
        'MarkerFaceColor', orange, 'MarkerSize', 9);
    contact = plot(nan, nan, 'ko', 'MarkerFaceColor', 'k', 'MarkerSize', 4);
    weight = quiver(0, 0, 0, -0.55*R, 0, 'Color', orange, 'LineWidth', 1.5);
    labelO = text(0, 0, 'O', 'Color', blue, 'FontWeight', 'bold');
    labelG = text(0, 0, 'G', 'Color', orange, 'FontWeight', 'bold');
    if r == 0
        % The two centers coincide for a balanced wheel.
        set(labelO, 'String', 'O = G', 'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom');
        set(labelG, 'Visible', 'off');
    end
    legend([centerO, centerG, weight], ...
        {'O: geometric center', 'G: whole-body center of mass', 'Weight direction'}, ...
        'Location', 'northwest');

    % Compare the vertical motion of O and G.
    subplot(2,2,3);
    plot(time, yO-yO(1), 'Color', blue, 'LineWidth', 1.6); hold on;
    plot(time, yG-yG(1), 'Color', orange, 'LineWidth', 1.6);
    heightO = plot(time(1), 0, 'o', 'Color', blue, 'MarkerFaceColor', blue);
    heightG = plot(time(1), 0, 'o', 'Color', orange, 'MarkerFaceColor', orange);
    grid on; xlabel('Time [s]'); ylabel('Vertical change from release [m]');
    title('Vertical motion of O and G');
    legend('Geometric center O', 'Center of mass G', ...
        'Location', 'southoutside', 'Orientation', 'horizontal');

    % Compare gains in kinetic energy with losses in potential energy.
    subplot(2,2,4);
    plot(time, kinetic, 'Color', blue, 'LineWidth', 1.6); hold on;
    plot(time, potential-potential(1), 'Color', orange, 'LineWidth', 1.6);
    plot(time, totalEnergy-totalEnergy(1), '--', 'Color', green, 'LineWidth', 1.6);
    energyK = plot(time(1), kinetic(1), 'o', 'Color', blue, 'MarkerFaceColor', blue);
    energyU = plot(time(1), 0, 'o', 'Color', orange, 'MarkerFaceColor', orange);
    grid on; xlabel('Time [s]'); ylabel('Energy [J]');
    title('Mechanical energy check');
    legend('Kinetic T', 'Potential U-U(0)', 'Total E-E(0)', ...
        'Location', 'southoutside', 'Orientation', 'horizontal');

    % Play the saved motion.
    % Only the drawing is slowed down. The computed time and dynamics do not change.
    % Close this figure to stop playback. All numerical results stay in Workspace.
    frames = 1:length(time);
    if ~animate
        frames = 1;     % Show the release geometry beside the full plots.
    end

    for k = frames
        if ~isgraphics(fig)
            break
        end
        set(wheel, 'XData', xO(k)+R*cos(circleAngle), ...
            'YData', yO(k)+R*sin(circleAngle));
        set(spoke, 'XData', [xO(k), xO(k)+R*cos(theta-phi(k))], ...
            'YData', [yO(k), yO(k)+R*sin(theta-phi(k))]);
        set(massPath, 'XData', xG(1:k), 'YData', yG(1:k));
        set(centerO, 'XData', xO(k), 'YData', yO(k));
        set(centerG, 'XData', xG(k), 'YData', yG(k));
        set(contact, 'XData', s(k)*cos(theta), 'YData', s(k)*sin(theta));
        set(weight, 'XData', xG(k), 'YData', yG(k));
        if r == 0
            set(labelO, 'Position', [xO(k), yO(k)+0.32*R, 0]);
        else
            set(labelO, 'Position', [xO(k)-0.14*R, yO(k)+0.14*R, 0]);
            set(labelG, 'Position', [xG(k)+0.10*R, yG(k)+0.14*R, 0]);
        end
        set(heightO, 'XData', time(k), 'YData', yO(k)-yO(1));
        set(heightG, 'XData', time(k), 'YData', yG(k)-yG(1));
        set(energyK, 'XData', time(k), 'YData', kinetic(k));
        set(energyU, 'XData', time(k), 'YData', potential(k)-potential(1));
        title(axWheel, sprintf('t = %.2f s   |   s = %+.3f m   |   ds/dt = %+.3f m/s', ...
            time(k), s(k), sDot(k)));
        drawnow;
        if animate && k < length(time)
            pause((time(k+1)-time(k))/playbackSpeed);
        end
    end
end
