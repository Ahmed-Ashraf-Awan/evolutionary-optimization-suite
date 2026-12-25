function plot_results(history)
    figure;
    subplot(2,2,1);
    plot(history.fitness, 'LineWidth', 2);
    title('Convergence');
    xlabel('Generation');
    ylabel('Best Fitness');
    
    subplot(2,2,2);
    plot(history.diversity, 'LineWidth', 2);
    title('Diversity (SD)');
    xlabel('Generation');
    ylabel('Standard Deviation');
    
    subplot(2,2,3);
    plot(history.mutation_rate, 'LineWidth', 2);
    title('Mutation Rate');
    xlabel('Generation');
    ylabel('Rate');
    
    subplot(2,2,4);
    plot(history.pop_size, 'LineWidth', 2);
    title('Population Size');
    xlabel('Generation');
    ylabel('Size');
end