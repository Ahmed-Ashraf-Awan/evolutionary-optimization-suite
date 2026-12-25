function [best_solution, convergence] = Standard_GA(input)
    % INPUT:
    %   input.obj_func   : Objective function handle
    %   input.bounds     : Variable bounds [n_var x 2]
    %   input.pop_size   : Population size (default: 1000)
    %   input.max_gen    : Generations (default: 1000)
    % OUTPUT:
    %   best_solution    : Best solution found
    %   convergence      : Best fitness per generation

    % Fixed parameters
    crossover_rate = 0.8;
    mutation_rate = 0.1;
    
    % Initialize
    pop = initialize_population(input.pop_size, input.bounds);
    convergence = zeros(input.max_gen, 1);
    
    for gen = 1:input.max_gen
        % Evaluate fitness
        fitness = evaluate_fitness(pop, input.obj_func);
        
        % Tournament selection
        parents = zeros(input.pop_size, size(input.bounds, 1));
        for i = 1:input.pop_size
            candidates = randperm(input.pop_size, 2);
            [~, idx] = min(fitness(candidates));
            parents(i, :) = pop(candidates(idx), :);
        end
        
        % Crossover (SBX)
        offspring = zeros(size(pop));
        for i = 1:2:input.pop_size
            if rand() <= crossover_rate
                [offspring(i,:), offspring(i+1,:)] = sbx_crossover(...
                    parents(i,:), parents(i+1,:), 20, input.bounds);
            else
                offspring(i:i+1,:) = parents(i:i+1,:);
            end
        end
        
        % Mutation (Polynomial)
        for i = 1:input.pop_size
            offspring(i,:) = polynomial_mutation(...
                offspring(i,:), mutation_rate, 20, input.bounds);
        end
        
        % Update population
        pop = offspring;
        
        % Track convergence
        [best_fitness, idx] = min(fitness);
        best_solution = pop(idx, :);
        convergence(gen) = best_fitness;
    end
end