function [best_solution, convergence] = NSGA_II(input)
    % INPUT/OUTPUT: Same as Standard_GA
    % Multi-objective adaptation (simplified for single-objective)
    
    pop = initialize_population(input.pop_size, input.bounds);
    convergence = zeros(input.max_gen, 1);
    
    for gen = 1:input.max_gen
        fitness = evaluate_fitness(pop, input.obj_func);
        
        % Non-dominated sorting and crowding distance
        fronts = non_dominated_sort(fitness);
        pop = crowding_distance_assignment(pop, fronts);
        
        % Tournament selection based on Pareto rank
        parents = tournament_select_nsga2(pop, fronts);
        
        % Crossover and mutation (same as Standard_GA)
        offspring = sbx_crossover(parents, 0.9, 20, input.bounds);
        offspring = polynomial_mutation(offspring, 0.1, 20, input.bounds);
        
        % Combine and select
        combined_pop = [pop; offspring];
        pop = environmental_selection(combined_pop, input.pop_size);
        
        [best_fitness, idx] = min(fitness);
        best_solution = pop(idx, :);
        convergence(gen) = best_fitness;
    end
end