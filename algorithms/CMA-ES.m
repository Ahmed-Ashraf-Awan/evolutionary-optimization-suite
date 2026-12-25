function [best_solution, convergence] = CMA_ES(input)
    % INPUT/OUTPUT: Same as Standard_GA
    
    n_var = size(input.bounds, 1);
    mean = mean(input.bounds, 2);
    sigma = 0.3 * (input.bounds(:,2) - input.bounds(:,1));
    lambda = input.pop_size;
    
    % Initialize covariance matrix
    C = eye(n_var);
    
    for gen = 1:input.max_gen
        % Sample population
        pop = mvnrnd(mean', C, lambda) .* sigma' + mean';
        pop = max(min(pop, input.bounds(:,2)'), input.bounds(:,1)');
        
        % Evaluate fitness
        fitness = evaluate_fitness(pop, input.obj_func);
        
        % Update mean and covariance
        [~, idx] = sort(fitness);
        mean = mean(pop(idx(1:floor(lambda/2)), :));
        C = cov(pop(idx(1:floor(lambda/2)), :)) + 1e-6 * eye(n_var);
        
        % Track convergence
        [best_fitness, idx] = min(fitness);
        best_solution = pop(idx, :);
        convergence(gen) = best_fitness;
    end
end