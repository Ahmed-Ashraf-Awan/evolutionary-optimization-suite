function fitness = evaluate_fitness(pop, obj_func, minimize)
    if nargin < 3
        minimize = true;
    end
    fitness = zeros(size(pop, 1), 1);
    for i = 1:size(pop, 1)
        fitness(i) = obj_func(pop(i, :));
    end
    if minimize
        fitness = -fitness;  % Convert to maximization problem
    end
end