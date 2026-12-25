function pop = initialize_population(pop_size, bounds)
    n_var = size(bounds, 1);
    pop = rand(pop_size, n_var) .* (bounds(:,2)' - bounds(:,1)') + bounds(:,1)';
end