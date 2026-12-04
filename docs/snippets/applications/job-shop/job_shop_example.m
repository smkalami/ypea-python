% ft06: each row is one job, as pairs of (machine, processing time) in the order the job needs them
ft06 = [
    2 1  0 3  1 6  3 7  5 3  4 6
    1 8  2 5  4 10 5 10 0 10 3 4
    2 5  3 4  5 8  0 9  1 1  4 7
    1 5  0 5  2 5  3 3  4 8  5 9
    2 9  1 3  4 5  5 4  0 3  3 1
    1 3  3 3  5 9  0 10 4 4  2 1
    ];
machines = ft06(:, 1:2:end) + 1;  % the data number machines from 0
times = ft06(:, 2:2:end);
[n_jobs, n_machines] = size(machines);

problem = ypea.Problem( ...
    vars=ypea.Permutation("order", n=n_jobs * n_machines), ...
    objective=@(sol) makespan(sol.order, machines, times), ...
    name="ft06", ...
    optimum=55);
result = ypea.ILS(max_nfe=20000).solve(problem, seed=1);
disp(result.summary())

function span = makespan(order, machines, times)
[n_jobs, n_machines] = size(machines);
job_ready = zeros(1, n_jobs);
next_op = ones(1, n_jobs);
busy = cell(1, n_machines);  % for each machine, its [start end] intervals in time order
for m = 1:n_machines
    busy{m} = zeros(0, 2);
end

for item = order
    job = mod(item - 1, n_jobs) + 1;
    op = next_op(job);
    machine = machines(job, op);
    time = times(job, op);

    start = job_ready(job);
    intervals = busy{machine};
    position = size(intervals, 1) + 1;
    for i = 1:size(intervals, 1)
        if start + time <= intervals(i, 1)  % it fits in the idle gap before this interval
            position = i;
            break
        end
        start = max(start, intervals(i, 2));
    end

    busy{machine} = [intervals(1:position - 1, :); start, start + time; intervals(position:end, :)];
    job_ready(job) = start + time;
    next_op(job) = op + 1;
end
span = max(job_ready);
end
