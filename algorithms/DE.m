function [best_solution, convergence] = DE(input)
    % INPUT/OUTPUT: Same as Standard_GA
    
    pop = initialize_population(input.pop_size, input.bounds);
    convergence = zeros(input.max_gen, 1);
    F = 0.5;  % Mutation scale
    CR = 0.9; % Crossover rate
    
    for gen = 1:input.max_gen
        fitness = evaluate_fitness(pop, input.obj_func);
        
        for i = 1:input.pop_size
            % Mutation: rand/1
            candidates = randperm(input.pop_size, 3);
            mutant = pop(candidates(1), :) + F * (pop(candidates(2), :) - pop(candidates(3), :));
            mutant = max(min(mutant, input.bounds(:,2)'), input.bounds(:,1)');
            
            % Crossover: binomial
            trial = pop(i, :);
            for j = 1:size(input.bounds, 1)
                if rand() <= CR || j == randi(size(input.bounds, 1))
                    trial(j) = mutant(j);
                end
            end
            
            % Selection
            trial_fitness = evaluate_fitness(trial, input.obj_func);
            if trial_fitness < fitness(i)
                pop(i, :) = trial;
                fitness(i) = trial_fitness;
            end
        end
        
        [best_fitness, idx] = min(fitness);
        best_solution = pop(idx, :);
        convergence(gen) = best_fitness;
    end
end