# Evolutionary optimization suite (MATLAB)

Six population-based optimizers behind one interface, with a comparison
harness. Written for a graduate Engineering Optimization course.

The point of the exercise was the **adaptive** GA: a genetic algorithm whose
mutation strength decays as the population converges, compared head-to-head
against standard baselines on multimodal test functions.

## Quick start

```matlab
unified_optimization_suite
```

Interactive: pick an algorithm (or *Compare All*), set population size,
generations and bounds, and it runs the search and plots convergence.

To call an algorithm directly, every one takes the same `input` struct:

```matlab
input.obj_func = @(x) 20 + sum(x.^2 - 10*cos(2*pi*x));   % Rastrigin
input.bounds   = [-5.12, 5.12; -5.12, 5.12];
input.pop_size = 1000;
input.max_gen  = 1000;

[best, convergence] = Adaptive_GA(input);
plot_results(convergence);
```

`best_solution` is the best point found; `convergence` is best fitness per
generation.

## Algorithms

| File | Algorithm |
|---|---|
| `algorithms/Adaptive_GA.m` | Genetic algorithm with adaptive mutation strength |
| `algorithms/Standard_GA.m` | Baseline genetic algorithm |
| `algorithms/CMA-ES.m` | Covariance matrix adaptation evolution strategy |
| `algorithms/DE.m` | Differential evolution |
| `algorithms/PSO.m` | Particle swarm optimisation |
| `algorithms/NSGA-II.m` | Non-dominated sorting GA (multi-objective) |

## Operators

| File | Role |
|---|---|
| `operators/sbx_crossover.m` | Simulated binary crossover |
| `operators/polynomial_mutation.m` | Polynomial mutation |
| `operators/initialize_population.m` | Uniform sampling within bounds |
| `operators/evaluate_fitness.m` | Vectorised objective evaluation |
| `operators/plot_results.m` | Convergence plot |

Shared operators mean the comparison measures the *search strategy*, not
differences in how each implementation happens to mutate or recombine.

## Notes

The suite is self-contained — it carries its own copies of the algorithms, so
it runs without the `algorithms/` and `operators/` folders on the path. Those
are the modular versions, useful for calling one optimiser from your own code.

Written and tested in MATLAB; no toolboxes beyond base MATLAB and Statistics
(`mvnrnd`, used by CMA-ES).

## Licence

MIT — see [LICENSE](LICENSE).
