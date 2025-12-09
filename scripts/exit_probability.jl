"""
Exit Probability Analysis for Majority Rule on Hypergraphs

Compare the exit probability (probability to reach +1 consensus) under different
initial seeding strategies:
1. Random: x% of nodes chosen uniformly at random
2. Degree: x% of nodes with highest hypergraph degree
3. Strength: x% of nodes with highest weighted degree in projection
4. Edge-greedy: Select nodes via highest-weight edges in projection
"""

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

using Hypergraphs
using Plots
using Statistics
using Dates
using JSON
using Random

# Create output directory
const OUTPUT_DIR = joinpath(@__DIR__, "..", "output")
mkpath(OUTPUT_DIR)

#=============================================================================
# Seeding Strategies
=============================================================================#

"""
    seed_random(H, fraction; rng=Random.default_rng()) -> Dict{Int, Int}

Seed x% of nodes with +1 chosen uniformly at random.
"""
function seed_random(H::Hypergraph, fraction::Float64; rng=Random.default_rng())
    nodes = collect(H.nodes)
    n = length(nodes)
    num_positive = round(Int, fraction * n)
    
    # Shuffle and select first num_positive
    shuffled = shuffle(rng, nodes)
    positive_nodes = Set(shuffled[1:num_positive])
    
    states = Dict{Int, Int}()
    for node in nodes
        states[node] = node in positive_nodes ? 1 : -1
    end
    
    return states
end

"""
    seed_by_degree(H, fraction) -> Dict{Int, Int}

Seed x% of nodes with +1, choosing those with highest hypergraph degree.
"""
function seed_by_degree(H::Hypergraph, fraction::Float64)
    nodes = collect(H.nodes)
    n = length(nodes)
    num_positive = round(Int, fraction * n)
    
    # Get degrees and sort nodes by degree (descending)
    degrees = get_node_degrees(H)
    sorted_nodes = sort(nodes, by=node -> degrees[node], rev=true)
    
    positive_nodes = Set(sorted_nodes[1:num_positive])
    
    states = Dict{Int, Int}()
    for node in nodes
        states[node] = node in positive_nodes ? 1 : -1
    end
    
    return states
end

"""
    seed_by_strength(H, G, fraction) -> Dict{Int, Int}

Seed x% of nodes with +1, choosing those with highest strength (weighted degree in projection).
"""
function seed_by_strength(H::Hypergraph, G::WeightedGraph, fraction::Float64)
    nodes = collect(H.nodes)
    n = length(nodes)
    num_positive = round(Int, fraction * n)
    
    # Get weighted degrees (strength) and sort nodes
    strengths = get_weighted_degrees(G)
    sorted_nodes = sort(nodes, by=node -> strengths[node], rev=true)
    
    positive_nodes = Set(sorted_nodes[1:num_positive])
    
    states = Dict{Int, Int}()
    for node in nodes
        states[node] = node in positive_nodes ? 1 : -1
    end
    
    return states
end

"""
    seed_by_edge_greedy(H, G, fraction) -> Dict{Int, Int}

Seed x% of nodes with +1 using edge-greedy strategy:
- Rank projection edges by weight (descending)
- Iteratively pick highest-weight unused edge
- Assign +1 to both endpoints (if not already assigned)
- Stop when x% of nodes are in +1 state
"""
function seed_by_edge_greedy(H::Hypergraph, G::WeightedGraph, fraction::Float64)
    nodes = collect(H.nodes)
    n = length(nodes)
    num_positive = round(Int, fraction * n)
    
    # Sort edges by weight (descending)
    sorted_edges = sort(collect(G.edges), by=x -> x[2], rev=true)
    
    positive_nodes = Set{Int}()
    
    for ((u, v), weight) in sorted_edges
        # Add both endpoints if not already selected
        if u ∉ positive_nodes
            push!(positive_nodes, u)
        end
        if v ∉ positive_nodes
            push!(positive_nodes, v)
        end
        
        # Stop when we have enough positive nodes
        if length(positive_nodes) >= num_positive
            break
        end
    end
    
    states = Dict{Int, Int}()
    for node in nodes
        states[node] = node in positive_nodes ? 1 : -1
    end
    
    return states
end

#=============================================================================
# Exit Probability Measurement
=============================================================================#

"""
    measure_exit_probability(H, initial_states, num_runs, max_steps) -> Float64

Run multiple simulations and return the fraction that end in +1 consensus.
"""
function measure_exit_probability(
    H::Hypergraph,
    initial_states::Dict{Int, Int},
    num_runs::Int,
    max_steps::Int
)
    positive_exits = 0
    
    for run in 1:num_runs
        sim = MajorityRuleSimulation(H; seed=run)
        initialize_states!(sim, initial_states)
        
        reached, _ = run_simulation!(sim, max_steps)
        
        if reached && get_magnetization(sim) > 0
            positive_exits += 1
        end
    end
    
    return positive_exits / num_runs
end

"""
    run_exit_probability_experiment(H, G, fractions, num_runs, max_steps) -> Dict

Run exit probability experiment for all strategies across different fractions.
"""
function run_exit_probability_experiment(
    H::Hypergraph,
    G::WeightedGraph,
    fractions::Vector{Float64},
    num_runs::Int,
    max_steps::Int;
    verbose::Bool = true
)
    results = Dict(
        :fractions => fractions,
        :random => Float64[],
        :degree => Float64[],
        :strength => Float64[],
        :edge_greedy => Float64[]
    )
    
    for (i, frac) in enumerate(fractions)
        verbose && println("Processing fraction $(round(frac*100, digits=1))% ($i/$(length(fractions)))...")
        
        # Strategy 1: Random seeding (average over multiple random seeds)
        random_probs = Float64[]
        for seed in 1:10  # Average over 10 different random initializations
            rng = Random.MersenneTwister(seed * 1000)
            states = seed_random(H, frac; rng=rng)
            prob = measure_exit_probability(H, states, num_runs, max_steps)
            push!(random_probs, prob)
        end
        push!(results[:random], mean(random_probs))
        
        # Strategy 2: Degree-based seeding
        states_degree = seed_by_degree(H, frac)
        prob_degree = measure_exit_probability(H, states_degree, num_runs, max_steps)
        push!(results[:degree], prob_degree)
        
        # Strategy 3: Strength-based seeding
        states_strength = seed_by_strength(H, G, frac)
        prob_strength = measure_exit_probability(H, states_strength, num_runs, max_steps)
        push!(results[:strength], prob_strength)
        
        # Strategy 4: Edge-greedy seeding
        states_edge = seed_by_edge_greedy(H, G, frac)
        prob_edge = measure_exit_probability(H, states_edge, num_runs, max_steps)
        push!(results[:edge_greedy], prob_edge)
        
        if verbose
            println("  Random:      $(round(results[:random][end], digits=3))")
            println("  Degree:      $(round(results[:degree][end], digits=3))")
            println("  Strength:    $(round(results[:strength][end], digits=3))")
            println("  Edge-greedy: $(round(results[:edge_greedy][end], digits=3))")
        end
    end
    
    return results
end

#=============================================================================
# Visualization
=============================================================================#

"""
    plot_exit_probability(results; kwargs...)

Plot exit probability curves for all strategies.
"""
function plot_exit_probability(results::Dict; kwargs...)
    fractions = results[:fractions] .* 100  # Convert to percentage
    
    p = plot(
        fractions, results[:random];
        label = "Random",
        xlabel = "Initial fraction of +1 nodes (%)",
        ylabel = "Exit probability (P(+1 consensus))",
        title = "Exit Probability by Seeding Strategy",
        linewidth = 2,
        marker = :circle,
        markersize = 5,
        legend = :bottomright,
        ylims = (0, 1.05),
        kwargs...
    )
    
    plot!(p, fractions, results[:degree];
        label = "Highest degree",
        linewidth = 2,
        marker = :square,
        markersize = 5
    )
    
    plot!(p, fractions, results[:strength];
        label = "Highest strength",
        linewidth = 2,
        marker = :diamond,
        markersize = 5
    )
    
    plot!(p, fractions, results[:edge_greedy];
        label = "Edge-greedy",
        linewidth = 2,
        marker = :utriangle,
        markersize = 5
    )
    
    # Add reference line at 0.5
    hline!(p, [0.5], linestyle=:dash, color=:gray, alpha=0.5, label="")
    
    return p
end

"""
    plot_edge_weight_distribution(G; kwargs...)

Plot the distribution of edge weights in the weighted graph projection.
"""
function plot_edge_weight_distribution(G::WeightedGraph; kwargs...)
    weights = collect(values(G.edges))
    
    # Get unique weights and their counts
    weight_counts = Dict{Int, Int}()
    for w in weights
        weight_counts[w] = get(weight_counts, w, 0) + 1
    end
    
    p = histogram(weights;
        xlabel = "Edge weight",
        ylabel = "Count",
        title = "Distribution of Edge Weights in Projection",
        legend = false,
        alpha = 0.7,
        bins = maximum(weights) - minimum(weights) + 1,
        color = :steelblue,
        kwargs...
    )
    
    # Add statistics annotation
    annotate!(p, 
        maximum(weights) * 0.95, 
        maximum(values(weight_counts)) * 0.9,
        text("Mean: $(round(mean(weights), digits=2))\nMax: $(maximum(weights))\nEdges: $(length(weights))", 
             :right, 8)
    )
    
    return p
end

#=============================================================================
# Main Experiment
=============================================================================#

println("="^70)
println("Exit Probability Analysis")
println("="^70)
println()

# Parameters
params = Dict(
    "num_nodes" => 100,
    "num_edges" => 300,
    "edge_size" => 3,
    "hypergraph_seed" => 42,
    "fractions" => collect(0.1:0.05:0.9),
    "num_runs_per_fraction" => 100,
    "max_steps" => 50000
)

println("Parameters:")
println("  Nodes: $(params["num_nodes"])")
println("  Hyperedges: $(params["num_edges"])")
println("  Hyperedge size: $(params["edge_size"])")
println("  Fractions tested: $(length(params["fractions"]))")
println("  Runs per configuration: $(params["num_runs_per_fraction"])")
println()

# Create hypergraph
println("Creating hypergraph...")
H = create_uniform_hypergraph(
    params["num_nodes"],
    params["num_edges"],
    params["edge_size"];
    seed=params["hypergraph_seed"]
)
println("  Hypergraph: $(num_nodes(H)) nodes, $(num_hyperedges(H)) hyperedges")

# Create projection
println("Creating weighted graph projection...")
G = project_to_weighted_graph(H)
println("  Projection: $(num_nodes(G)) nodes, $(num_edges(G)) edges")
println("  Total weight: $(sum(values(G.edges)))")

# Show degree/strength statistics
degrees = get_node_degrees(H)
strengths = get_weighted_degrees(G)
println("\nHypergraph degree statistics:")
println("  Mean: $(round(mean(values(degrees)), digits=2))")
println("  Min/Max: $(minimum(values(degrees)))/$(maximum(values(degrees)))")
println("\nProjection strength statistics:")
println("  Mean: $(round(mean(values(strengths)), digits=2))")
println("  Min/Max: $(minimum(values(strengths)))/$(maximum(values(strengths)))")

# Run experiment
println("\n" * "="^70)
println("Running exit probability experiment...")
println("="^70)

results = run_exit_probability_experiment(
    H, G,
    params["fractions"],
    params["num_runs_per_fraction"],
    params["max_steps"];
    verbose=true
)

# Plot results
println("\n" * "="^70)
println("Generating plots...")
println("="^70)

p = plot_exit_probability(results)
savefig(p, joinpath(OUTPUT_DIR, "exit_probability.png"))
println("Saved plot to output/exit_probability.png")

# Plot edge weight distribution
p_weights = plot_edge_weight_distribution(G)
savefig(p_weights, joinpath(OUTPUT_DIR, "edge_weight_distribution.png"))
println("Saved edge weight distribution to output/edge_weight_distribution.png")

# Save results to JSON
experiment_log = Dict(
    "timestamp" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS"),
    "parameters" => params,
    "results" => Dict(
        "fractions" => results[:fractions],
        "random" => results[:random],
        "degree" => results[:degree],
        "strength" => results[:strength],
        "edge_greedy" => results[:edge_greedy]
    ),
    "hypergraph_stats" => Dict(
        "num_nodes" => num_nodes(H),
        "num_hyperedges" => num_hyperedges(H),
        "mean_degree" => mean(values(degrees)),
        "max_degree" => maximum(values(degrees))
    ),
    "projection_stats" => Dict(
        "num_edges" => num_edges(G),
        "total_weight" => sum(values(G.edges)),
        "mean_strength" => mean(values(strengths)),
        "max_strength" => maximum(values(strengths))
    )
)

open(joinpath(OUTPUT_DIR, "exit_probability_results.json"), "w") do f
    JSON.print(f, experiment_log, 2)
end
println("Saved results to output/exit_probability_results.json")

# Summary table
println("\n" * "="^70)
println("Summary: Exit probability at different initial fractions")
println("="^70)
println()
println("Fraction(%) | Random  | Degree  | Strength | Edge-greedy")
println("-"^60)
for i in 1:length(results[:fractions])
    frac = round(results[:fractions][i] * 100, digits=0)
    r = round(results[:random][i], digits=3)
    d = round(results[:degree][i], digits=3)
    s = round(results[:strength][i], digits=3)
    e = round(results[:edge_greedy][i], digits=3)
    println("    $(lpad(Int(frac), 2))      |  $r  |  $d  |   $s   |    $e")
end

println("\n" * "="^70)
println("Experiment completed!")
println("="^70)

