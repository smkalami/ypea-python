dt = 0.01;  % simulation time step (s)
times = 0:dt:20;

% the plant 1 / (s + 1)^3 as x' = A x + B u, with output y = x3
A = [
    -1.0 0.0 0.0
    1.0 -1.0 0.0
    0.0 1.0 -1.0
    ];
B = [1.0 0.0 0.0];

problem = ypea.Problem( ...
    vars=ypea.Real("gains", shape=3, lb=0, ub=20), ...
    objective=@(sol) tuning_objective(sol.gains, A, B, times, dt), ...
    outputs=2, ...
    vectorized=true, ...
    name="PID");
result = ypea.LSHADE(max_nfe=3000).solve(problem, seed=1);
disp(result.summary())
fprintf("Kp, Ki, Kd: %s\n", mat2str(round(result.best.solution.gains, 3)))

function [itae, limits] = tuning_objective(gains, A, B, times, dt)
kp = gains(:, 1);
ki = gains(:, 2);
kd = gains(:, 3);
% unstable gains may overflow: their value is then infinite or NaN
[y, u] = simulate(kp, ki, kd, A, B, times, dt);
itae = sum(times .* abs(1.0 - y), 2) * dt;
overshoot = max(y, [], 2) - 1.0;
largest_control = max(abs(u), [], 2);
limits = [
    overshoot - 0.05, ...  % at most 5 percent overshoot
    largest_control - 10.0  % the actuator gives at most +-10
    ];
end

function [outputs, controls] = simulate(kp, ki, kd, A, B, times, dt)
% Step responses of a batch of PID controllers, one row per controller.
n = numel(kp);
x = zeros(n, 3);  % plant states
integral = zeros(n, 1);
outputs = zeros(n, numel(times));
controls = zeros(n, numel(times));
for k = 1:numel(times)
    y = x(:, 3);
    err = 1.0 - y;  % the set point is 1
    slope = x(:, 2) - x(:, 3);  % dy/dt of this plant
    u = kp .* err + ki .* integral - kd .* slope;
    outputs(:, k) = y;
    controls(:, k) = u;
    integral = integral + err * dt;
    x = x + dt * (x * A' + u * B);
end
end
