function [child1, child2] = sbx_crossover(p1, p2, eta, bounds)
    child1 = zeros(size(p1));
    child2 = zeros(size(p2));
    for i = 1:length(p1)
        if rand() <= 0.5
            u = rand();
            if u <= 0.5
                beta = (2*u)^(1/(eta+1));
            else
                beta = (1/(2*(1-u)))^(1/(eta+1));
            end
            child1(i) = 0.5*((1+beta)*p1(i) + (1-beta)*p2(i));
            child2(i) = 0.5*((1-beta)*p1(i) + (1+beta)*p2(i));
        else
            child1(i) = p1(i);
            child2(i) = p2(i);
        end
        % Apply bounds
        child1(i) = min(max(child1(i), bounds(i,1)), bounds(i,2));
        child2(i) = min(max(child2(i), bounds(i,1)), bounds(i,2));
    end
end