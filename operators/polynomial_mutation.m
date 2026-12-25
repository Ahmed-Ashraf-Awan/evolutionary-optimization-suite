function child = polynomial_mutation(parent, rate, eta, bounds)
    child = parent;
    for i = 1:length(parent)
        if rand() < rate
            delta = (2*rand())^(1/(eta+1)) - 1;
            if rand() < 0.5
                delta = -delta;
            end
            child(i) = parent(i) + delta*(bounds(i,2) - bounds(i,1));
            child(i) = min(max(child(i), bounds(i,1)), bounds(i,2));
        end
    end
end