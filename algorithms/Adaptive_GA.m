input.obj_func = @(x) 20 + sum(x.^2 - 10*cos(2*pi*x));
input.bounds = [-5.12, 5.12; -5.12, 5.12];
input.pop_size = 1000;
input.max_gen = 1000;

function [best_solution, convergence] = Adaptive_GA(input)
    % INPUT:
    %   input.obj_func   : Function handle (e.g., @rastrigin)
    %   input.bounds     : [n_var x 2] variable bounds
    %   input.pop_size   : Population size (default: 1000)
    %   input.max_gen    : Generations (default: 1000)
    % OUTPUT:
    %   best_solution    : Optimal solution found
    %   convergence      : Best fitness per generation

    % Initialize
    pop = initialize_population(input.pop_size, input.bounds);
    sigma_max = 0;
    K = 0;
    convergence = zeros(input.max_gen, 1);

    for gen = 1:input.max_gen
        % Evaluate fitness and diversity
        fitness = evaluate_fitness(pop, input.obj_func);
        sigma = std(pop);
        sigma_avg = mean(sigma);

        % Adaptive parameters (Eq. 1-2 in report)
        if gen == 1
            K = 0.1 * sigma_avg;
        end
        if gen <= 10
            sigma_max = max(sigma_max, sigma_avg);
        end
        num_selections = round(input.pop_size * (1 - sigma_avg/(sigma_avg + K)));
        mutation_rate = input.base_mutation * (1 - sigma_avg/sigma_max);

        % Multi-criteria selection
        [parents_trunc, parents_tourn, parents_roul] = select_parents(pop, fitness, ...);

        % Generate offspring
        new_pop = generate_offspring(parents_trunc, parents_tourn, parents_roul, ...);

        % Population management
        pop = manage_population(new_pop, input.pop_size, input.bounds);

        % Track results
        [best_fitness, idx] = min(fitness);
        best_solution = pop(idx, :);
        convergence(gen) = best_fitness;
    end
end