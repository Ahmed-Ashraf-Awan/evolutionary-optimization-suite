function unified_optimization_suite()
    % UNIFIED OPTIMIZATION SUITE: Standard GA, Adaptive GA, CMA-ES, and DE
    % Optimized version with enhanced efficiency and comprehensive comparison tools
    
    fprintf('=== Unified Optimization Suite ===\n');
    
    % Algorithm selection
    fprintf('\nAvailable algorithms:\n');
    fprintf('1 - Standard Genetic Algorithm (Standard GA)\n');
    fprintf('2 - Adaptive Genetic Algorithm (Adaptive GA)\n');
    fprintf('3 - CMA Evolution Strategy (CMA-ES)\n');
    fprintf('4 - Differential Evolution (DE)\n');
    fprintf('5 - Compare All Algorithms\n');
    
    choice = get_valid_input('Select algorithm [1-5]: ', 1, @(x) ismember(x, 1:5));
    
    % Get common configuration
    config = get_optimization_config();
    
    % Run selected algorithm(s)
    switch choice
        case 1
            results = run_standard_ga(config);
            display_results(results, 'Standard GA');
            create_visualizations(results, config);
        case 2
            results = run_adaptive_ga(config);
            display_results(results, 'Adaptive GA');
            create_visualizations(results, config);
        case 3
            results = run_cmaes(config);
            display_results(results, 'CMA-ES');
            create_visualizations(results, config);
        case 4
            results = run_differential_evolution(config);
            display_results(results, 'Differential Evolution');
            create_visualizations(results, config);
        case 5
            compare_algorithms(config);
    end
end

% ==========================================================================
% CONFIGURATION SETUP
% ==========================================================================
function config = get_optimization_config()
    % Get objective function
    config.fitness_fcn = get_fitness_function();
    
    % Optimization type
    config.minimize = get_optimization_type();
    
    % Problem dimensions and bounds
    [config.n_var, config.bounds] = get_problem_dimensions();
    
    % Algorithm parameters
    config.pop_size = get_valid_input('Initial population size [50]: ', 50, @(x) x > 0 && mod(x,1) == 0);
    config.n_gen = get_valid_input('Number of generations [100]: ', 100, @(x) x > 0 && mod(x,1) == 0);
end

function fitness_fcn = get_fitness_function()
    fitness_str = input('\nObjective function [Enter @fcn or press Enter for Sphere]: ', 's');
    if isempty(fitness_str)
        fitness_fcn = @sphere_function;
        fprintf('Using Sphere function.\n');
    else
        try
            fitness_fcn = str2func(fitness_str);
        catch
            fprintf('Invalid function. Using Sphere function.\n');
            fitness_fcn = @sphere_function;
        end
    end
end

function minimize = get_optimization_type()
    fprintf('\nOptimization type:\n1 - Minimization\n0 - Maximization\n');
    minimize = get_valid_input('Choice [1]: ', 1, @(x) ismember(x, [0,1]));
end

function [n_var, bounds] = get_problem_dimensions()
    n_var = get_valid_input('\nNumber of variables/dimensions [2]: ', 2, @(x) x > 0 && mod(x,1) == 0);
    
    uniform_bounds = get_valid_input('Use uniform bounds for all variables? (1=Yes, 0=No) [1]: ', 1, @(x) ismember(x, [0,1]));
    
    bounds = zeros(n_var, 2);
    if uniform_bounds
        lb = get_valid_input('Lower bound for all variables [-5.12]: ', -5.12, @(x) true);
        ub = get_valid_input('Upper bound for all variables [5.12]: ', 5.12, @(x) x > lb);
        bounds = repmat([lb ub], n_var, 1);
    else
        fprintf('\nEnter bounds for each variable:\n');
        for i = 1:n_var
            fprintf('Variable %d bounds [lower upper]: ', i);
            b = input('');
            while numel(b) ~= 2 || b(1) >= b(2)
                fprintf('Invalid! Enter [lower upper]: ');
                b = input('');
            end
            bounds(i,:) = b;
        end
    end
end

function value = get_valid_input(prompt, default, validator)
    while true
        value = input(prompt);
        if isempty(value), value = default; end
        if validator(value), break; end
        fprintf('Invalid input! Try again.\n');
    end
end

% ==========================================================================
% STANDARD GENETIC ALGORITHM
% ==========================================================================
function results = run_standard_ga(config)
    fprintf('\n=== Running Standard Genetic Algorithm ===\n');
    
    % Fixed parameters for Standard GA
    crossover_rate = 0.8;
    mutation_rate = 0.1;
    tournament_size = 2;
    
    % Initialize
    pop = initialize_population(config.pop_size, config.bounds);
    results = initialize_results_structure(config);
    results.algorithm = 'Standard GA';
    
    % Evolution loop
    for gen = 1:config.n_gen
        % Evaluate fitness
        fitness = evaluate_fitness(pop, config.fitness_fcn, config.minimize);
        
        % Track metrics
        results = update_results(results, gen, pop, fitness);
        results.mutation_rate_history(gen) = mutation_rate; % Constant
        
        % Tournament selection
        parents = tournament_selection_matrix(pop, fitness, config.pop_size, tournament_size);
        
        % Crossover
        offspring = apply_crossover(parents, crossover_rate, config.bounds);
        
        % Mutation
        pop = apply_mutation(offspring, mutation_rate, config.bounds);
    end
end

% ==========================================================================
% ADAPTIVE GENETIC ALGORITHM
% ==========================================================================
function results = run_adaptive_ga(config)
    fprintf('\n=== Running Adaptive Genetic Algorithm ===\n');
    
    % Adaptive GA-specific parameters
    trunc_percent = get_valid_input('Truncation selection percentage [20]: ', 20, @(x) x >= 0 && x <= 100);
    tournament_size = get_valid_input('Tournament size [2]: ', 2, @(x) x > 0 && mod(x,1) == 0);
    base_mutation = get_valid_input('Base mutation probability [0.1]: ', 0.1, @(x) x >= 0 && x <= 1);
    
    % Initialize
    pop = initialize_population(config.pop_size, config.bounds);
    results = initialize_results_structure(config);
    results.algorithm = 'Adaptive GA';
    
    % Adaptive parameters
    K = 0; sigma_max = 0;
    trunc_num = max(1, round(config.pop_size * trunc_percent/100));
    
    % Evolution loop
    for gen = 1:config.n_gen
        % Evaluate fitness
        fitness = evaluate_fitness(pop, config.fitness_fcn, config.minimize);
        
        % Track metrics
        results = update_results(results, gen, pop, fitness);
        
        % Initialize adaptive parameters
        sigma_avg = mean(std(pop, 0, 1));
        if gen == 1, K = 0.1 * sigma_avg; end
        if gen <= 10, sigma_max = max(sigma_max, sigma_avg); end
        
        % Adaptive mutation rate
        sigma_normalized = sigma_avg / max(sigma_max, eps);
        mutation_rate = base_mutation * (1 - sigma_normalized);
        results.mutation_rate_history(gen) = mutation_rate;
        
        % Multi-criteria selection
        [~, order] = sort(fitness, 'descend');
        trunc_parents = order(1:trunc_num);
        
        % Tournament and roulette selection
        tourn_parents = tournament_selection_vector(fitness, config.pop_size, tournament_size);
        roul_parents = roulette_selection(fitness, config.pop_size);
        
        % Combine selections
        selection_counts = accumulate_selections(trunc_parents, tourn_parents, roul_parents, config.pop_size);
        
        % Generate offspring
        new_pop = generate_adaptive_offspring(pop, fitness, selection_counts, mutation_rate, config.bounds, tournament_size);
        
        % Population management
        pop = manage_population(new_pop, config.pop_size, config.bounds);
    end
end

% ==========================================================================
% CMA EVOLUTION STRATEGY
% ==========================================================================
function results = run_cmaes(config)
    fprintf('\n=== Running CMA-ES ===\n');
    
    % CMA-ES specific parameters
    mu = get_valid_input('Number of parents (mu) [pop_size/2]: ', floor(config.pop_size/2), @(x) x > 0 && mod(x,1) == 0);
    sigma_init = get_valid_input('Initial step size [0.3]: ', 0.3, @(x) x > 0);
    
    % Initialize CMA-ES parameters
    mean_vector = 0.5 * (config.bounds(:,1) + config.bounds(:,2));
    sigma = sigma_init * ones(config.n_var, 1) .* (config.bounds(:,2) - config.bounds(:,1));
    C = eye(config.n_var);
    results = initialize_results_structure(config);
    results.algorithm = 'CMA-ES';
    
    % CMA-ES evolution parameters
    weights = log(mu+0.5) - log(1:mu)';
    weights = weights / sum(weights);
    mueff = 1 / sum(weights.^2);
    
    c1 = 2 / ((config.n_var + 1.3)^2 + mueff);
    cmu = min(1 - c1, 2 * (mueff - 2 + 1/mueff) / ((config.n_var + 2)^2 + mueff));
    cs = (mueff + 2) / (config.n_var + mueff + 5);
    
    ps = zeros(config.n_var, 1);
    pc = zeros(config.n_var, 1);
    
    % Evolution loop
    for gen = 1:config.n_gen
        % Sample and evaluate population
        [pop, fitness] = sample_cmaes_population(mean_vector, C, sigma, config);
        
        % Track metrics
        results = update_results(results, gen, pop, fitness);
        results.mutation_rate_history(gen) = mean(sigma) / mean(config.bounds(:,2) - config.bounds(:,1));
        
        % Selection and update
        [~, sorted_idx] = sort(fitness, 'descend');
        selected_idx = sorted_idx(1:mu);
        
        % Update mean - FIXED: Proper matrix dimensions
        old_mean = mean_vector;
        selected_pop = pop(selected_idx, :);
        % weights is mu x 1, selected_pop is mu x n_var
        % We want: mean_vector = sum over i of weights(i) * selected_pop(i,:)
        mean_vector = (weights' * selected_pop)';
        
        % Update covariance matrix and step size
        [C, sigma, ps, pc] = update_cmaes_parameters(C, sigma, ps, pc, selected_pop, old_mean, weights, c1, cmu, cs, mueff, config.n_var);
    end
end

% ==========================================================================
% DIFFERENTIAL EVOLUTION
% ==========================================================================
function results = run_differential_evolution(config)
    fprintf('\n=== Running Differential Evolution ===\n');
    
    % DE-specific parameters
    base_F = get_valid_input('Base mutation scale factor F [0.5]: ', 0.5, @(x) x > 0 && x < 2);
    CR = get_valid_input('Crossover rate CR [0.9]: ', 0.9, @(x) x >= 0 && x <= 1);
    
    % Initialize
    pop = initialize_population(config.pop_size, config.bounds);
    results = initialize_results_structure(config);
    results.algorithm = 'DE';
    
    % Adaptive parameters
    sigma_max = 0;
    
    % Evolution loop
    for gen = 1:config.n_gen
        fitness = evaluate_fitness(pop, config.fitness_fcn, config.minimize);
        
        % Track metrics
        results = update_results(results, gen, pop, fitness);
        
        % Adaptive F parameter
        sigma_avg = mean(std(pop, 0, 1));
        if gen <= 10, sigma_max = max(sigma_max, sigma_avg); end
        
        F = base_F;
        if gen > 1 && sigma_max > 0
            sigma_normalized = sigma_avg / sigma_max;
            F = base_F * (1 + (1 - sigma_normalized));
            F = min(0.9, max(0.1, F));
        end
        results.mutation_rate_history(gen) = F;
        
        % DE mutation, crossover, and selection
        pop = de_evolution_step(pop, fitness, F, CR, config);
    end
end

% ==========================================================================
% ALGORITHM COMPARISON
% ==========================================================================
function compare_algorithms(config)
    fprintf('\n=== Comparing All Algorithms ===\n');
    
    algorithms = {'Standard GA', 'Adaptive GA', 'CMA-ES', 'DE'};
    results_cell = cell(4, 1);
    
    % Run all algorithms
    fprintf('Running Standard GA...\n');
    results_cell{1} = run_standard_ga(config);
    
    fprintf('Running Adaptive GA...\n');
    results_cell{2} = run_adaptive_ga(config);
    
    fprintf('Running CMA-ES...\n');
    results_cell{3} = run_cmaes(config);
    
    fprintf('Running DE...\n');
    results_cell{4} = run_differential_evolution(config);
    
    % Create comparison visualizations
    create_comparison_plots(results_cell, config);
    display_comparison_table(results_cell, config);
end

% ==========================================================================
% OPTIMIZED UTILITY FUNCTIONS
% ==========================================================================
function pop = initialize_population(pop_size, bounds)
    n_var = size(bounds, 1);
    pop = bounds(:,1)' + (bounds(:,2) - bounds(:,1))' .* rand(pop_size, n_var);
end

function fitness = evaluate_fitness(pop, fcn, minimize)
    % Vectorized fitness evaluation when possible
    try
        raw_fitness = fcn(pop);
        if size(raw_fitness, 1) ~= size(pop, 1)
            raw_fitness = raw_fitness';
        end
    catch
        % Fallback to individual evaluation
        raw_fitness = zeros(size(pop,1), 1);
        for i = 1:size(pop,1)
            raw_fitness(i) = fcn(pop(i,:));
        end
    end
    
    fitness = minimize * (-raw_fitness) + (1-minimize) * raw_fitness;
end

function results = initialize_results_structure(config)
    results.best_fitness_history = zeros(config.n_gen, 1);
    results.best_solution_history = zeros(config.n_gen, config.n_var);
    results.gene_std_history = zeros(config.n_gen, config.n_var);
    results.pop_size_history = zeros(config.n_gen, 1);
    results.mutation_rate_history = zeros(config.n_gen, 1);
end

function results = update_results(results, gen, pop, fitness)
    [best_fitness, idx] = max(fitness);
    results.best_fitness_history(gen) = best_fitness;
    results.best_solution_history(gen, :) = pop(idx, :);
    results.gene_std_history(gen, :) = std(pop, 0, 1);
    results.pop_size_history(gen) = size(pop, 1);
end

% Optimized selection functions
function parents = tournament_selection_matrix(pop, fitness, n_parents, tournament_size)
    [pop_size, n_var] = size(pop);
    parents = zeros(n_parents, n_var);
    
    for i = 1:n_parents
        candidates = randperm(pop_size, min(tournament_size, pop_size));
        [~, winner_idx] = max(fitness(candidates));
        parents(i, :) = pop(candidates(winner_idx), :);
    end
end

function selected_idx = tournament_selection_vector(fitness, pop_size, tournament_size)
    selected_idx = zeros(pop_size, 1);
    for i = 1:pop_size
        candidates = randperm(length(fitness), min(tournament_size, length(fitness)));
        [~, winner_idx] = max(fitness(candidates));
        selected_idx(i) = candidates(winner_idx);
    end
end

function selected_idx = roulette_selection(fitness, pop_size)
    % Handle negative fitness values efficiently
    adj_fitness = fitness - min(fitness) + eps;
    prob = adj_fitness / sum(adj_fitness);
    cum_prob = cumsum(prob);
    
    rand_vals = rand(pop_size, 1);
    selected_idx = arrayfun(@(x) find(x <= cum_prob, 1), rand_vals);
end

function selection_counts = accumulate_selections(trunc_parents, tourn_parents, roul_parents, pop_size)
    selection_counts = zeros(pop_size, 1);
    selection_counts(trunc_parents) = selection_counts(trunc_parents) + 1;
    selection_counts(tourn_parents) = selection_counts(tourn_parents) + 1;
    selection_counts(roul_parents) = selection_counts(roul_parents) + 1;
end

% Optimized crossover and mutation
function offspring = apply_crossover(parents, crossover_rate, bounds)
    [pop_size, n_var] = size(parents);
    offspring = parents;
    
    for i = 1:2:pop_size-1
        if rand() <= crossover_rate
            [offspring(i,:), offspring(i+1,:)] = sbx_crossover(parents(i,:), parents(i+1,:), 20, bounds);
        end
    end
end

function pop = apply_mutation(pop, mutation_rate, bounds)
    for i = 1:size(pop, 1)
        pop(i,:) = polynomial_mutation(pop(i,:), mutation_rate, 20, bounds);
    end
end

% Optimized genetic operators
function [child1, child2] = sbx_crossover(p1, p2, eta, bounds)
    n_var = length(p1);
    child1 = zeros(1, n_var);
    child2 = zeros(1, n_var);
    
    u = rand(1, n_var);
    beta = zeros(1, n_var);
    
    mask = u <= 0.5;
    beta(mask) = (2*u(mask)).^(1/(eta + 1));
    beta(~mask) = (1./(2*(1 - u(~mask)))).^(1/(eta + 1));
    
    child1 = 0.5*((1 + beta).*p1 + (1 - beta).*p2);
    child2 = 0.5*((1 - beta).*p1 + (1 + beta).*p2);
    
    % Apply bounds
    for i = 1:n_var
        child1(i) = min(max(child1(i), bounds(i,1)), bounds(i,2));
        child2(i) = min(max(child2(i), bounds(i,1)), bounds(i,2));
    end
end

function child = polynomial_mutation(parent, rate, eta, bounds)
    child = parent;
    n_var = length(parent);
    
    mutate_mask = rand(1, n_var) < rate;
    if ~any(mutate_mask), return; end
    
    u = rand(1, n_var);
    delta = zeros(1, n_var);
    
    mask1 = u <= 0.5;
    mask2 = ~mask1;
    
    delta(mask1 & mutate_mask) = (2*u(mask1 & mutate_mask)).^(1/(eta + 1)) - 1;
    delta(mask2 & mutate_mask) = 1 - (2*(1-u(mask2 & mutate_mask))).^(1/(eta + 1));
    
    child(mutate_mask) = parent(mutate_mask) + delta(mutate_mask).*(bounds(mutate_mask,2)' - bounds(mutate_mask,1)');
    
    % Apply bounds
    for i = find(mutate_mask)
        child(i) = min(max(child(i), bounds(i,1)), bounds(i,2));
    end
end

% Optimized CMA-ES functions
function [pop, fitness] = sample_cmaes_population(mean_vector, C, sigma, config)
    % Eigendecomposition for efficient sampling
    [B, D] = eig(C);
    D_sqrt = sqrt(max(real(diag(D)), 1e-8));
    
    Z = randn(config.pop_size, config.n_var);
    Y = Z * diag(D_sqrt) * B';
    
    pop = mean_vector' + (Y .* sigma');
    
    % Apply bounds
    for i = 1:config.n_var
        pop(:,i) = min(max(pop(:,i), config.bounds(i,1)), config.bounds(i,2));
    end
    
    fitness = evaluate_fitness(pop, config.fitness_fcn, config.minimize);
end

function [C, sigma, ps, pc] = update_cmaes_parameters(C, sigma, ps, pc, selected_pop, old_mean, weights, c1, cmu, cs, mueff, n_var)
    % Update evolution path - FIXED: Proper matrix operations
    % selected_pop is mu x n_var, old_mean is n_var x 1, weights is mu x 1
    y_weighted = ((selected_pop - old_mean')' * weights) ./ sigma;
    pc = 0.8 * pc + sqrt(0.2 * 2) * y_weighted;
    
    % Update step size
    ps = (1 - cs) * ps + sqrt(cs * (2 - cs) * mueff) * y_weighted;
    sigma = sigma .* exp(cs/2 * (norm(ps)/sqrt(n_var) - 1));
    
    % Update covariance matrix
    cov_update = zeros(n_var);
    for i = 1:length(weights)
        y = (selected_pop(i,:)' - old_mean) ./ sigma;
        cov_update = cov_update + weights(i) * (y * y');
    end
    
    C = (1 - c1 - cmu) * C + c1 * (pc * pc') + cmu * cov_update;
    C = (C + C') / 2 + 1e-8 * eye(n_var); % Ensure symmetry and positive definiteness
end

% Optimized DE functions
function pop = de_evolution_step(pop, fitness, F, CR, config)
    [pop_size, n_var] = size(pop);
    
    % Generate mutant vectors efficiently
    mutants = zeros(pop_size, n_var);
    for i = 1:pop_size
        candidates = randperm(pop_size, 3);
        while any(candidates == i)
            candidates = randperm(pop_size, 3);
        end
        mutants(i,:) = pop(candidates(1),:) + F * (pop(candidates(2),:) - pop(candidates(3),:));
    end
    
    % Apply bounds to mutants
    for i = 1:n_var
        mutants(:,i) = min(max(mutants(:,i), config.bounds(i,1)), config.bounds(i,2));
    end
    
    % Crossover
    trials = pop;
    crossover_mask = rand(pop_size, n_var) <= CR;
    
    % Ensure at least one parameter is taken from mutant
    for i = 1:pop_size
        if ~any(crossover_mask(i,:))
            crossover_mask(i, randi(n_var)) = true;
        end
        trials(i, crossover_mask(i,:)) = mutants(i, crossover_mask(i,:));
    end
    
    % Selection
    trial_fitness = evaluate_fitness(trials, config.fitness_fcn, config.minimize);
    improve_mask = trial_fitness > fitness;
    pop(improve_mask, :) = trials(improve_mask, :);
end

% Optimized adaptive GA offspring generation
function new_pop = generate_adaptive_offspring(pop, fitness, selection_counts, mutation_rate, bounds, tournament_size)
    new_pop = [];
    selected_parents = find(selection_counts >= 1);
    
    for parent = selected_parents'
        count = selection_counts(parent);
        num_offspring = min(4, count + 1);
        
        % Find mate efficiently
        mate_idx = tournament_selection_vector(fitness, 1, tournament_size);
        mate = pop(mate_idx, :);
        
        % Generate offspring batch
        for o = 1:num_offspring
            [child1, ~] = sbx_crossover(pop(parent,:), mate, 20, bounds);
            child = polynomial_mutation(child1, mutation_rate, 20, bounds);
            new_pop = [new_pop; child];
        end
    end
end

function pop = manage_population(new_pop, target_size, bounds)
    if isempty(new_pop)
        pop = initialize_population(target_size, bounds);
        return;
    end
    
    current_size = size(new_pop, 1);
    if current_size > target_size
        pop = new_pop(1:target_size, :);
    elseif current_size < target_size * 0.5
        immigrants = initialize_population(target_size - current_size, bounds);
        pop = [new_pop; immigrants];
        if size(pop, 1) > target_size
            pop = pop(1:target_size, :);
        end
    else
        pop = new_pop;
    end
end

% ==========================================================================
% VISUALIZATION AND RESULTS
% ==========================================================================
function display_results(results, algorithm_name)
    fprintf('\n=== %s Results ===\n', algorithm_name);
    final_solution = results.best_solution_history(end, :);
    final_fitness = results.best_fitness_history(end);
    
    fprintf('Best solution: %s\n', mat2str(final_solution, 4));
    fprintf('Best fitness: %.6f\n', final_fitness);
end

function create_visualizations(results, config)
    figure('Position', [200, 200, 1000, 700]);
    
    subplot(2,2,1);
    plot(results.best_fitness_history, 'LineWidth', 2);
    xlabel('Generation'); ylabel('Best Fitness');
    title('Convergence History'); grid on;
    
    subplot(2,2,2);
    plot(results.pop_size_history, 'LineWidth', 2, 'Color', [0.5 0 0.5]);
    xlabel('Generation'); ylabel('Population Size');
    title('Population Dynamics'); grid on;
    
    subplot(2,2,3);
    plot(results.gene_std_history, 'LineWidth', 1.5);
    xlabel('Generation'); ylabel('Gene Standard Deviation');
    title('Genetic Diversity'); grid on;
    if config.n_var <= 5
        legend(arrayfun(@(i)sprintf('Var %d',i), 1:config.n_var, 'UniformOutput', false), 'Location', 'best');
    end
    
    subplot(2,2,4);
    plot(results.mutation_rate_history, 'LineWidth', 2, 'Color', [0 0.5 0]);
    xlabel('Generation'); ylabel('Mutation/Adaptation Rate');
    title('Algorithm Parameters'); grid on;
    
    % 2D visualization for 2D problems
    if config.n_var == 2
        create_2d_visualization(results, config);
    end
end

function create_2d_visualization(results, config)
    figure('Position', [300, 300, 700, 600]);
    hold on;
    
    % Create function landscape
    resolution = 50;
    x = linspace(config.bounds(1,1), config.bounds(1,2), resolution);
    y = linspace(config.bounds(2,1), config.bounds(2,2), resolution);
    [X,Y] = meshgrid(x,y);
    
    % Vectorized evaluation if possible
    try
        Z = config.fitness_fcn([X(:), Y(:)]);
        Z = reshape(Z, size(X));
    catch
        Z = arrayfun(@(x,y) config.fitness_fcn([x,y]), X, Y);
    end
    
    contourf(X, Y, Z, 25, 'LineColor', 'none');
    colorbar; colormap('parula');
    
    % Plot solution trajectory
    trajectory = results.best_solution_history;
    colors = 1:size(trajectory,1);
    scatter(trajectory(:,1), trajectory(:,2), 50, colors, 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 0.5);
    plot(trajectory(1,1), trajectory(1,2), 'go', 'MarkerSize', 15, 'LineWidth', 3);
    plot(trajectory(end,1), trajectory(end,2), 'ro', 'MarkerSize', 15, 'LineWidth', 3);
    
    title(sprintf('%s - 2D Solution Evolution', results.algorithm));
    xlabel('x_1'); ylabel('x_2');
    legend('Function Landscape', 'Solution Path', 'Start', 'End', 'Location', 'best');
    grid on; hold off;
end

function create_comparison_plots(results_cell, config)
    figure('Position', [100, 100, 1400, 900]);
    
    algorithms = {'Standard GA', 'Adaptive GA', 'CMA-ES', 'DE'};
    colors = {[0 0.4 0.8], [0.8 0 0.4], [0 0.6 0.2], [0.9 0.5 0]};
    
    % Convergence comparison
    subplot(2,3,1);
    hold on;
    for i = 1:length(results_cell)
        plot(results_cell{i}.best_fitness_history, 'Color', colors{i}, 'LineWidth', 2.5, 'DisplayName', algorithms{i});
    end
    xlabel('Generation'); ylabel('Best Fitness');
    title('Convergence Comparison'); legend('show', 'Location', 'best');
    grid on; hold off;
    
    % Diversity comparison
    subplot(2,3,2);
    hold on;

    for i = 1:length(results_cell)
        avg_diversity = mean(results_cell{i}.gene_std_history, 2);
        plot(avg_diversity, 'Color', colors{i}, 'LineWidth', 2.5, 'DisplayName', algorithms{i});
    end
    xlabel('Generation'); ylabel('Average Gene Std Dev');
    title('Diversity Comparison'); legend('show', 'Location', 'best');
    grid on; hold off;
    
    % Parameter adaptation comparison
    subplot(2,3,3);
    hold on;
    for i = 1:length(results_cell)
        plot(results_cell{i}.mutation_rate_history, 'Color', colors{i}, 'LineWidth', 2.5, 'DisplayName', algorithms{i});
    end
    xlabel('Generation'); ylabel('Adaptation Parameter');
    title('Parameter Adaptation'); legend('show', 'Location', 'best');
    grid on; hold off;
    
    % Population dynamics comparison
    subplot(2,3,4);
    hold on;
    for i = 1:length(results_cell)
        plot(results_cell{i}.pop_size_history, 'Color', colors{i}, 'LineWidth', 2.5, 'DisplayName', algorithms{i});
    end
    xlabel('Generation'); ylabel('Population Size');
    title('Population Dynamics'); legend('show', 'Location', 'best');
    grid on; hold off;
    
    % Final solutions comparison (for 2D problems)
    if config.n_var == 2
        subplot(2,3,5);
        hold on;
        for i = 1:length(results_cell)
            final_sol = results_cell{i}.best_solution_history(end, :);
            scatter(final_sol(1), final_sol(2), 150, colors{i}, 'filled', 'DisplayName', algorithms{i}, 'MarkerEdgeColor', 'k', 'LineWidth', 1.5);
        end
        xlabel('x_1'); ylabel('x_2');
        title('Final Solutions'); legend('show', 'Location', 'best');
        grid on; hold off;
    end
    
    % Performance metrics comparison
    subplot(2,3,6);
    final_fitness = zeros(length(results_cell), 1);
    for i = 1:length(results_cell)
        final_fitness(i) = results_cell{i}.best_fitness_history(end);
    end
    bar(final_fitness, 'FaceColor', 'flat');
    colormap(gca, cell2mat(colors'));
    set(gca, 'XTickLabel', algorithms);
    ylabel('Final Best Fitness');
    title('Final Performance Comparison');
    grid on;
    
    % Adjust layout
    sgtitle('Algorithm Comparison Results', 'FontSize', 16, 'FontWeight', 'bold');
end

function display_comparison_table(results_cell, config)
    fprintf('\n=== ALGORITHM COMPARISON TABLE ===\n');
    fprintf('%-15s %-15s %-15s %-15s %-15s\n', 'Algorithm', 'Final Fitness', 'Convergence', 'Final Diversity', 'Avg Pop Size');
    fprintf('%s\n', repmat('-', 1, 80));
    
    algorithms = {'Standard GA', 'Adaptive GA', 'CMA-ES', 'DE'};
    
    for i = 1:length(results_cell)
        final_fitness = results_cell{i}.best_fitness_history(end);
        
        % Calculate convergence rate (improvement in last 20% of generations)
        n_gen = length(results_cell{i}.best_fitness_history);
        start_idx = max(1, round(0.8 * n_gen));
        convergence_rate = results_cell{i}.best_fitness_history(end) - results_cell{i}.best_fitness_history(start_idx);
        
        % Calculate final diversity
        final_diversity = mean(results_cell{i}.gene_std_history(end, :));
        
        % Calculate average population size
        avg_pop_size = mean(results_cell{i}.pop_size_history);
        
        fprintf('%-15s %-15.6f %-15.6f %-15.6f %-15.1f\n', ...
            algorithms{i}, final_fitness, convergence_rate, final_diversity, avg_pop_size);
    end
    
    % Find best performing algorithm
    final_scores = cellfun(@(x) x.best_fitness_history(end), results_cell);
    [~, best_idx] = max(final_scores);
    fprintf('\nBest performing algorithm: %s\n', algorithms{best_idx});
    
    % Statistical significance test (simplified)
    fprintf('\nPerformance Ranking:\n');
    [~, ranking] = sort(final_scores, 'descend');
    for i = 1:length(ranking)
        fprintf('%d. %s (%.6f)\n', i, algorithms{ranking(i)}, final_scores(ranking(i)));
    end
end

% ==========================================================================
% TEST FUNCTIONS
% ==========================================================================
function f = sphere_function(x)
    % Sphere function: f(x) = sum(x^2)
    % Global minimum: f(0,...,0) = 0
    if size(x, 1) == 1
        f = sum(x.^2);
    else
        f = sum(x.^2, 2);
    end
end

function f = rastrigin_function(x)
    % Rastrigin function: f(x) = A*n + sum(x^2 - A*cos(2*pi*x))
    % Global minimum: f(0,...,0) = 0
    A = 10;
    if size(x, 1) == 1
        n = length(x);
        f = A * n + sum(x.^2 - A * cos(2 * pi * x));
    else
        n = size(x, 2);
        f = A * n + sum(x.^2 - A * cos(2 * pi * x), 2);
    end
end

function f = rosenbrock_function(x)
    % Rosenbrock function: f(x) = sum(100*(x(i+1) - x(i)^2)^2 + (1 - x(i))^2)
    % Global minimum: f(1,...,1) = 0
    if size(x, 1) == 1
        f = sum(100 * (x(2:end) - x(1:end-1).^2).^2 + (1 - x(1:end-1)).^2);
    else
        f = zeros(size(x, 1), 1);
        for i = 1:size(x, 1)
            xi = x(i, :);
            f(i) = sum(100 * (xi(2:end) - xi(1:end-1).^2).^2 + (1 - xi(1:end-1)).^2);
        end
    end
end

function f = ackley_function(x)
    % Ackley function
    % Global minimum: f(0,...,0) = 0
    if size(x, 1) == 1
        n = length(x);
        f = -20 * exp(-0.2 * sqrt(sum(x.^2) / n)) - exp(sum(cos(2 * pi * x)) / n) + 20 + exp(1);
    else
        n = size(x, 2);
        f = zeros(size(x, 1), 1);
        for i = 1:size(x, 1)
            xi = x(i, :);
            f(i) = -20 * exp(-0.2 * sqrt(sum(xi.^2) / n)) - exp(sum(cos(2 * pi * xi)) / n) + 20 + exp(1);
        end
    end
end

% ==========================================================================
% MAIN EXECUTION
% ==========================================================================
% Uncomment the line below to run the optimization suite
  unified_optimization_suite();