% Solomon C101, the depot (row 0) and the first 25 customers:
% number, x, y, demand, ready time, due date, service time
c101 = [
     0  40  50   0    0  1236   0
     1  45  68  10  912   967  90
     2  45  70  30  825   870  90
     3  42  66  10   65   146  90
     4  42  68  10  727   782  90
     5  42  65  10   15    67  90
     6  40  69  20  621   702  90
     7  40  66  20  170   225  90
     8  38  68  20  255   324  90
     9  38  70  10  534   605  90
    10  35  66  10  357   410  90
    11  35  69  10  448   505  90
    12  25  85  20  652   721  90
    13  22  75  30   30    92  90
    14  22  85  10  567   620  90
    15  20  80  40  384   429  90
    16  20  85  40  475   528  90
    17  18  75  20   99   148  90
    18  15  75  20  179   254  90
    19  15  80  10  278   345  90
    20  30  50  10   10    73  90
    21  30  52  20  914   965  90
    22  28  52  20  812   883  90
    23  28  55  10  732   777  90
    24  25  50  10   65   144  90
    25  25  52  40  169   224  90
    ];

% row k + 1 holds customer k, and row 1 the depot
customers = struct();
customers.capacity = 200;
xy = c101(:, 2:3);
customers.distance = sqrt((xy(:, 1) - xy(:, 1)').^2 + (xy(:, 2) - xy(:, 2)').^2);
customers.demand = c101(:, 4);
customers.ready = c101(:, 5);
customers.due = c101(:, 6);
customers.service = c101(:, 7);

% the ants prefer a next customer that is close: 1 / distance
between = customers.distance(2:end, 2:end);
between(logical(eye(25))) = Inf;  % a customer never follows itself
closeness = 1 ./ between;

problem = ypea.Problem( ...
    vars=ypea.Permutation("order", n=25), ...
    objective=@(sol) split_tour(sol.order, customers), ...
    outputs=1, ...  % split_tour also returns the routes
    name="C101-25");
alg = ypea.MMAS(heuristic=struct("order", closeness), max_nfe=20000);
result = alg.solve(problem, seed=1);
disp(result.summary())

[total, routes] = split_tour(result.best.solution.order, customers);
for k = 1:numel(routes)
    disp(mat2str(routes{k}))
end

function [total, routes] = split_tour(order, customers)
% Cut the giant tour into routes with the shortest total distance.
n = numel(order);
best = [0, Inf(1, n)];  % best(j + 1): the shortest distance that serves the first j customers
cut = ones(1, n + 1);  % cut(j + 1): where the last route of best(j + 1) starts
for i = 1:n  % a route that starts with the i-th customer of the tour
    load = 0;
    time = 0;
    route_length = 0;
    previous = 1;  % the depot
    for j = i:n
        customer = order(j) + 1;  % the row of this customer
        load = load + customers.demand(customer);
        start = max(time + customers.distance(previous, customer), customers.ready(customer));
        if load > customers.capacity || start > customers.due(customer)
            break  % more customers only make the route later and fuller
        end
        time = start + customers.service(customer);
        route_length = route_length + customers.distance(previous, customer);
        previous = customer;
        if time + customers.distance(customer, 1) > customers.due(1)
            break  % back at the depot too late
        end
        candidate = best(i) + route_length + customers.distance(customer, 1);
        if candidate < best(j + 1)
            best(j + 1) = candidate;
            cut(j + 1) = i;
        end
    end
end

routes = {};
j = n;
while j > 0
    i = cut(j + 1);
    routes = [{order(i:j)}, routes];
    j = i - 1;
end
total = best(n + 1);
end
