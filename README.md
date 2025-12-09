# Majority Rule on Hypergraphs

A Julia package for investigating majority rule dynamics on hypergraphs.

## Overview

This project implements:
- **Hypergraph construction** with tunable size and degree distributions
- **Discrete-time majority rule dynamics**: nodes adopt the majority state within randomly selected hyperedges
- **Analysis tools** for consensus time, metastable states, and exit probabilities
- **Seeding strategies** comparison (random, degree-based, strength-based, edge-greedy)

## Installation

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

## Project Structure

```
Hypergraphs/
├── src/
│   ├── Hypergraphs.jl      # Main module
│   ├── hypergraph.jl       # Hypergraph type and construction
│   ├── majority_rule.jl    # Majority rule dynamics
│   ├── analysis.jl         # Analysis tools
│   └── visualization.jl    # Plotting utilities
├── scripts/
│   ├── main.jl                      # Basic experiments
│   ├── exit_probability.jl          # Exit probability analysis
│   └── exit_probability_growing.jl  # Growing hypergraph analysis
├── output/                 # Generated figures and results
└── Project.toml           # Dependencies
```

## Usage

### Quick Start

```julia
push!(LOAD_PATH, "src")
using Hypergraphs

# Create a hypergraph
H = create_uniform_hypergraph(100, 200, 5; seed=42)

# Run majority rule simulation
sim = MajorityRuleSimulation(H; store_history=true)
initialize_states!(sim; p_positive=0.5)
reached, steps = run_simulation!(sim, 10000)

println("Consensus reached: $reached after $steps steps")
```

### Hypergraph Construction

```julia
# Uniform random hypergraph
H = create_uniform_hypergraph(num_nodes, num_edges, edge_size)

# Power-law edge size distribution
H = create_power_law_hypergraph(num_nodes, num_edges; size_exponent=2.5)

# Growing hypergraph model
H = create_growing_hypergraph(num_nodes, p)  # p ∈ [0,1] controls clustering
```

### Graph Projection

```julia
# Create weighted projection (weight = shared hyperedges)
G = project_to_weighted_graph(H)

# Access weights
w = get_weight(G, node_i, node_j)
strengths = get_weighted_degrees(G)
```

### Running Scripts

```bash
# Basic experiments
julia --project=. scripts/main.jl

# Exit probability analysis
julia --project=. scripts/exit_probability.jl

# Growing hypergraph analysis
julia --project=. scripts/exit_probability_growing.jl
```

## Key Results

### Effect of Hyperedge Size
Larger hyperedges lead to faster consensus (more nodes updated per step).

### Seeding Strategies
Strategic seeding of high-degree/strength nodes significantly increases exit probability compared to random seeding.

### Growing Hypergraph Model
- **p = 0** (clustered): Fast consensus, high degree heterogeneity
- **p = 1** (tree-like): Metastable states, slow/no consensus

## Dependencies

- Julia 1.9+
- Distributions.jl
- StatsBase.jl
- Plots.jl
- JSON.jl
- ProgressMeter.jl

## License

MIT License

