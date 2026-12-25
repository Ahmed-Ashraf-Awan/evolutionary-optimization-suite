function [best_solution, convergence] = PSO(input)
    % INPUT/OUTPUT: Same as Standard_GA
    
    n_var = size(input.bounds, 1);
    particles = initialize_population(input.pop_size, input.bounds);
    velocities = zeros(input.pop_size, n_var);
    personal_best = particles;
    personal_best_fitness = evaluate_fitness(particles, input.obj_func);
    
    [global_best_fitness, idx] = min(personal_best_fitness);
    global_best = particles(idx, :);
    convergence = zeros(input.max_gen, 1);
    
    % PSO parameters
    w = 0.729;  % Inertia
    c1 = 1.494; % Cognitive
    c2 = 1.494; % Social
    
    for gen = 1:input.max_gen
        % Update velocities
        r1 = rand(input.pop_size, n_var);
        r2 = rand(input.pop_size, n_var);
        velocities = w * velocities + ...
            c1 * r1 .* (personal_best - particles) + ...
            c2 * r2 .* (global_best - particles);
        
        % Update positions
        particles = particles + velocities;
        particles = max(min(particles, input.bounds(:,2)'), input.bounds(:,1)');
        
        % Evaluate and update bests
        fitness = evaluate_fitness(particles, input.obj_func);
        improved = fitness < personal_best_fitness;
        personal_best(improved, :) = particles(improved, :);
        personal_best_fitness(improved) = fitness(improved);
        
        [current_best, idx] = min(personal_best_fitness);
        if current_best < global_best_fitness
            global_best = personal_best(idx, :);
            global_best_fitness = current_best;
        end
        
        convergence(gen) = global_best_fitness;
    end
    
    best_solution = global_best;
end