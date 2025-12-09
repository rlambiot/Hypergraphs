"""
Exit Probability Analysis for Growing Hypergraph Model

Compare exit probability across different growth parameter p values:
- p = 0.0: Fully clustered (2 old nodes + 1 new)
- p = 0.25, 0.5, 0.75: Intermediate
- p = 1.0: Fully tree-like (1 old node + 2 new)

For each p, compare four seeding strategies:
1. Random
2. Highest degree
3. Highest strength
4. Edge-greedy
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
# Seeding Strategies (same as exit_probability.jl)
=============================================================================#

function seed_random(H::Hypergraph, fraction::Float64; rng=Random.default_rng())
    nodes = collect(H.nodes)
    n = length(nodes)
    num_positive = round(Int, fraction * n)
    shuffled = shuffle(rng, nodes)
    positive_nodes = Set(shuffled[1:num_positive])
    states = Dict{Int, Int}()
    for node in nodes
        states[node] = node in positive_nodes ? 1 : -1
    end
    return states
end

function seed_by_degree(H::Hypergraph, fraction::Float64)
    nodes = collect(H.nodes)
    n = length(nodes)
    num_positive = round(Int, fraction * n)
    degrees = get_node_degrees(H)
    sorted_nodes = sort(nodes, by=node -> degrees[node], rev=true)
    positive_nodes = Set(sorted_nodes[1:num_positive])
    states = Dict{Int, Int}()
    for node in nodes
        states[node] = node in positive_nodes ? 1 : -1
    end
    return states
end

function seed_by_strength(H::Hypergraph, G::WeightedGraph, fraction::Float64)
    nodes = collect(H.nodes)
    n = length(nodes)
    num_positive = round(Int, fraction * n)
    strengths = get_weighted_degrees(G)
    sorted_nodes = sort(nodes, by=node -> strengths[node], rev=true)
    positive_nodes = Set(sorted_nodes[1:num_positive])
    states = Dict{Int, Int}()
    for node in nodes
        states[node] = node in positive_nodes ? 1 : -1
    end
    return states
end

function seed_by_edge_greedy(H::Hypergraph, G::WeightedGraph, fraction::Float64)
    nodes = collect(H.nodes)
    n = length(nodes)
    num_positive = round(Int, fraction * n)
    sorted_edges = sort(collect(G.edges), by=x -> x[2], rev=true)
    positive_nodes = Set{Int}()
    for ((u, v), weight) in sorted_edges
        if u ∉ positive_nodes
            push!(positive_nodes, u)
        end
        if v ∉ positive_nodes
            push!(positive_nodes, v)
        end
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
Measure exit probability and positive magnetization probability.

Returns (exit_prob, pos_mag_prob, convergence_rate):
- exit_prob: P(+1 consensus | consensus reached)
- pos_mag_prob: P(final magnetization > 0) regardless of consensus
- convergence_rate: fraction of runs that reached consensus
"""
function measure_exit_probability(
    H::Hypergraph,
    initial_states::Dict{Int, Int},
    num_runs::Int,
    max_steps::Int
)
    positive_exits = 0
    positive_mag = 0
    reached_count = 0
    
    for run in 1:num_runs
        sim = MajorityRuleSimulation(H; seed=run)
        initialize_states!(sim, initial_states)
        reached, _ = run_simulation!(sim, max_steps)
        
        final_mag = get_magnetization(sim)
        
        if final_mag > 0
            positive_mag += 1
        end
        
        if reached
            reached_count += 1
            if final_mag > 0
                positive_exits += 1
            end
        end
    end
    
    exit_prob = reached_count > 0 ? positive_exits / reached_count : NaN
    pos_mag_prob = positive_mag / num_runs
    convergence_rate = reached_count / num_runs
    
    return exit_prob, pos_mag_prob, convergence_rate
end

function run_exit_probability_experiment(
    H::Hypergraph,
    G::WeightedGraph,
    fractions::Vector{Float64},
    num_runs::Int,
    max_steps::Int;
    verbose::Bool = true
)
    # Store both exit probability (given consensus) and positive magnetization probability
    results = Dict(
        :fractions => fractions,
        :random_exit => Float64[],
        :random_posmag => Float64[],
        :random_conv => Float64[],
        :degree_exit => Float64[],
        :degree_posmag => Float64[],
        :degree_conv => Float64[],
        :strength_exit => Float64[],
        :strength_posmag => Float64[],
        :strength_conv => Float64[],
        :edge_greedy_exit => Float64[],
        :edge_greedy_posmag => Float64[],
        :edge_greedy_conv => Float64[]
    )
    
    for (i, frac) in enumerate(fractions)
        verbose && print("  Fraction $(round(frac*100, digits=0))%... ")
        
        # Random seeding (average over multiple random seeds)
        random_exits = Float64[]
        random_posmags = Float64[]
        random_convs = Float64[]
        for seed in 1:5
            rng = Random.MersenneTwister(seed * 1000)
            states = seed_random(H, frac; rng=rng)
            exit_p, posmag_p, conv_r = measure_exit_probability(H, states, num_runs, max_steps)
            push!(random_exits, exit_p)
            push!(random_posmags, posmag_p)
            push!(random_convs, conv_r)
        end
        push!(results[:random_exit], mean(filter(!isnan, random_exits)))
        push!(results[:random_posmag], mean(random_posmags))
        push!(results[:random_conv], mean(random_convs))
        
        # Degree-based seeding
        states_degree = seed_by_degree(H, frac)
        exit_p, posmag_p, conv_r = measure_exit_probability(H, states_degree, num_runs, max_steps)
        push!(results[:degree_exit], exit_p)
        push!(results[:degree_posmag], posmag_p)
        push!(results[:degree_conv], conv_r)
        
        # Strength-based seeding
        states_strength = seed_by_strength(H, G, frac)
        exit_p, posmag_p, conv_r = measure_exit_probability(H, states_strength, num_runs, max_steps)
        push!(results[:strength_exit], exit_p)
        push!(results[:strength_posmag], posmag_p)
        push!(results[:strength_conv], conv_r)
        
        # Edge-greedy seeding
        states_edge = seed_by_edge_greedy(H, G, frac)
        exit_p, posmag_p, conv_r = measure_exit_probability(H, states_edge, num_runs, max_steps)
        push!(results[:edge_greedy_exit], exit_p)
        push!(results[:edge_greedy_posmag], posmag_p)
        push!(results[:edge_greedy_conv], conv_r)
        
        verbose && println("done (conv=$(round(mean(random_convs)*100, digits=0))%)")
    end
    
    return results
end

#=============================================================================
# Main Experiment
=============================================================================#

println("="^70)
println("Exit Probability Analysis for Growing Hypergraph Model")
println("="^70)
println()

# Parameters
p_values = [0.0, 0.1, 0.2, 0.3, 0.4]
params = Dict(
    "num_nodes" => 100,
    "p_values" => p_values,
    "hypergraph_seed" => 42,
    "fractions" => collect(0.1:0.05:0.9),
    "num_runs_per_fraction" => 50,
    "max_steps" => 50000
)

println("Parameters:")
println("  Target nodes: $(params["num_nodes"])")
println("  p values: $(params["p_values"])")
println("  Fractions tested: $(length(params["fractions"]))")
println("  Runs per configuration: $(params["num_runs_per_fraction"])")
println()

# Store results for all p values
all_results = Dict{Float64, Dict}()
hypergraph_stats = Dict{Float64, Dict}()

for p in p_values
    println("="^70)
    println("Processing p = $p")
    println("="^70)
    
    # Create growing hypergraph
    H = create_growing_hypergraph(params["num_nodes"], p; seed=params["hypergraph_seed"])
    G = project_to_weighted_graph(H)
    
    # Compute statistics
    degrees = get_node_degrees(H)
    strengths = get_weighted_degrees(G)
    weights = collect(values(G.edges))
    
    println("  Hypergraph: $(num_nodes(H)) nodes, $(num_hyperedges(H)) hyperedges")
    println("  Projection: $(num_edges(G)) edges, total weight $(sum(weights))")
    println("  Degree: mean=$(round(mean(values(degrees)), digits=2)), max=$(maximum(values(degrees)))")
    println("  Strength: mean=$(round(mean(values(strengths)), digits=2)), max=$(maximum(values(strengths)))")
    println("  Edge weights: mean=$(round(mean(weights), digits=2)), max=$(maximum(weights))")
    
    hypergraph_stats[p] = Dict(
        "num_nodes" => num_nodes(H),
        "num_hyperedges" => num_hyperedges(H),
        "num_projection_edges" => num_edges(G),
        "mean_degree" => mean(values(degrees)),
        "max_degree" => maximum(values(degrees)),
        "mean_strength" => mean(values(strengths)),
        "max_strength" => maximum(values(strengths)),
        "mean_edge_weight" => mean(weights),
        "max_edge_weight" => maximum(weights)
    )
    
    # Run exit probability experiment
    println("\n  Running exit probability experiment...")
    results = run_exit_probability_experiment(
        H, G,
        params["fractions"],
        params["num_runs_per_fraction"],
        params["max_steps"];
        verbose=true
    )
    
    all_results[p] = results
    println()
end

#=============================================================================
# Generate Plots
=============================================================================#

println("="^70)
println("Generating plots...")
println("="^70)

# Color palette for different p values
colors = [:blue, :green, :orange, :red, :purple]
p_labels = ["p=0 (clustered)", "p=0.25", "p=0.5", "p=0.75", "p=1 (tree-like)"]

# =============================================================================
# Plots using P(positive magnetization) - works even without consensus
# =============================================================================

# Plot 1: P(positive mag) for RANDOM seeding across different p
p1 = plot(
    title = "P(+1 final): Random Seeding",
    xlabel = "Initial fraction of +1 nodes (%)",
    ylabel = "P(final magnetization > 0)",
    legend = :bottomright,
    ylims = (0, 1.05)
)
for (i, p) in enumerate(p_values)
    plot!(p1, all_results[p][:fractions] .* 100, all_results[p][:random_posmag];
        label = p_labels[i], color = colors[i], linewidth = 2, marker = :circle, markersize = 4)
end
hline!(p1, [0.5], linestyle=:dash, color=:gray, alpha=0.5, label="")
savefig(p1, joinpath(OUTPUT_DIR, "exit_prob_growing_random.png"))
println("Saved: exit_prob_growing_random.png")

# Plot 2: P(positive mag) for DEGREE seeding across different p
p2 = plot(
    title = "P(+1 final): Highest Degree Seeding",
    xlabel = "Initial fraction of +1 nodes (%)",
    ylabel = "P(final magnetization > 0)",
    legend = :bottomright,
    ylims = (0, 1.05)
)
for (i, p) in enumerate(p_values)
    plot!(p2, all_results[p][:fractions] .* 100, all_results[p][:degree_posmag];
        label = p_labels[i], color = colors[i], linewidth = 2, marker = :square, markersize = 4)
end
hline!(p2, [0.5], linestyle=:dash, color=:gray, alpha=0.5, label="")
savefig(p2, joinpath(OUTPUT_DIR, "exit_prob_growing_degree.png"))
println("Saved: exit_prob_growing_degree.png")

# Plot 3: P(positive mag) for STRENGTH seeding across different p
p3 = plot(
    title = "P(+1 final): Highest Strength Seeding",
    xlabel = "Initial fraction of +1 nodes (%)",
    ylabel = "P(final magnetization > 0)",
    legend = :bottomright,
    ylims = (0, 1.05)
)
for (i, p) in enumerate(p_values)
    plot!(p3, all_results[p][:fractions] .* 100, all_results[p][:strength_posmag];
        label = p_labels[i], color = colors[i], linewidth = 2, marker = :diamond, markersize = 4)
end
hline!(p3, [0.5], linestyle=:dash, color=:gray, alpha=0.5, label="")
savefig(p3, joinpath(OUTPUT_DIR, "exit_prob_growing_strength.png"))
println("Saved: exit_prob_growing_strength.png")

# Plot 4: P(positive mag) for EDGE-GREEDY seeding across different p
p4 = plot(
    title = "P(+1 final): Edge-Greedy Seeding",
    xlabel = "Initial fraction of +1 nodes (%)",
    ylabel = "P(final magnetization > 0)",
    legend = :bottomright,
    ylims = (0, 1.05)
)
for (i, p) in enumerate(p_values)
    plot!(p4, all_results[p][:fractions] .* 100, all_results[p][:edge_greedy_posmag];
        label = p_labels[i], color = colors[i], linewidth = 2, marker = :utriangle, markersize = 4)
end
hline!(p4, [0.5], linestyle=:dash, color=:gray, alpha=0.5, label="")
savefig(p4, joinpath(OUTPUT_DIR, "exit_prob_growing_edge_greedy.png"))
println("Saved: exit_prob_growing_edge_greedy.png")

# Plot 5: Combined plot (2x2 grid)
p_combined = plot(p1, p2, p3, p4, layout=(2, 2), size=(1000, 800))
savefig(p_combined, joinpath(OUTPUT_DIR, "exit_prob_growing_combined.png"))
println("Saved: exit_prob_growing_combined.png")

# Plot 6: For each p, compare all strategies
for (i, p) in enumerate(p_values)
    p_strat = plot(
        title = "Strategy Comparison (p=$p)",
        xlabel = "Initial fraction of +1 nodes (%)",
        ylabel = "P(final magnetization > 0)",
        legend = :bottomright,
        ylims = (0, 1.05)
    )
    fracs = all_results[p][:fractions] .* 100
    plot!(p_strat, fracs, all_results[p][:random_posmag]; label="Random", linewidth=2, marker=:circle)
    plot!(p_strat, fracs, all_results[p][:degree_posmag]; label="Degree", linewidth=2, marker=:square)
    plot!(p_strat, fracs, all_results[p][:strength_posmag]; label="Strength", linewidth=2, marker=:diamond)
    plot!(p_strat, fracs, all_results[p][:edge_greedy_posmag]; label="Edge-greedy", linewidth=2, marker=:utriangle)
    hline!(p_strat, [0.5], linestyle=:dash, color=:gray, alpha=0.5, label="")
    
    filename = "exit_prob_growing_p$(replace(string(p), "." => "_")).png"
    savefig(p_strat, joinpath(OUTPUT_DIR, filename))
    println("Saved: $filename")
end

# Plot 7: Convergence rate by p value
p_conv = plot(
    title = "Convergence Rate by Growth Parameter",
    xlabel = "Initial fraction of +1 nodes (%)",
    ylabel = "Fraction reaching consensus",
    legend = :topright,
    ylims = (0, 1.05)
)
for (i, p) in enumerate(p_values)
    plot!(p_conv, all_results[p][:fractions] .* 100, all_results[p][:random_conv];
        label = p_labels[i], color = colors[i], linewidth = 2, marker = :circle, markersize = 4)
end
savefig(p_conv, joinpath(OUTPUT_DIR, "convergence_rate_growing.png"))
println("Saved: convergence_rate_growing.png")

# Plot 7: Edge weight distributions for different p
p_weights = plot(
    title = "Edge Weight Distribution by Growth Parameter",
    xlabel = "Edge weight",
    ylabel = "Count",
    legend = :topright
)
for (i, p) in enumerate(p_values)
    H = create_growing_hypergraph(params["num_nodes"], p; seed=params["hypergraph_seed"])
    G = project_to_weighted_graph(H)
    weights = collect(values(G.edges))
    histogram!(p_weights, weights; 
        label = p_labels[i], 
        alpha = 0.5, 
        color = colors[i],
        bins = range(0.5, maximum(weights) + 0.5, step=1)
    )
end
savefig(p_weights, joinpath(OUTPUT_DIR, "edge_weight_dist_growing.png"))
println("Saved: edge_weight_dist_growing.png")

#=============================================================================
# Save Results
=============================================================================#

# Convert results to JSON-serializable format
results_for_json = Dict{String, Any}()
for p in p_values
    results_for_json[string(p)] = Dict(
        "fractions" => all_results[p][:fractions],
        "random_posmag" => all_results[p][:random_posmag],
        "random_conv" => all_results[p][:random_conv],
        "degree_posmag" => all_results[p][:degree_posmag],
        "degree_conv" => all_results[p][:degree_conv],
        "strength_posmag" => all_results[p][:strength_posmag],
        "strength_conv" => all_results[p][:strength_conv],
        "edge_greedy_posmag" => all_results[p][:edge_greedy_posmag],
        "edge_greedy_conv" => all_results[p][:edge_greedy_conv]
    )
end

stats_for_json = Dict{String, Any}()
for p in p_values
    stats_for_json[string(p)] = hypergraph_stats[p]
end

experiment_log = Dict(
    "timestamp" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS"),
    "parameters" => params,
    "hypergraph_stats" => stats_for_json,
    "results" => results_for_json
)

open(joinpath(OUTPUT_DIR, "exit_prob_growing_results.json"), "w") do f
    JSON.print(f, experiment_log, 2)
end
println("\nSaved results to output/exit_prob_growing_results.json")

#=============================================================================
# Summary Tables
=============================================================================#

println("\n" * "="^70)
println("Summary: Hypergraph Statistics by p")
println("="^70)
println()
println("   p    | Nodes | Edges | Proj.Edges | MaxDeg | MaxStr | MaxWgt")
println("-"^70)
for p in p_values
    s = hypergraph_stats[p]
    println("  $(lpad(p, 4)) |  $(lpad(s["num_nodes"], 3))  |  $(lpad(s["num_hyperedges"], 3))  |    $(lpad(s["num_projection_edges"], 3))     |   $(lpad(s["max_degree"], 2))   |   $(lpad(s["max_strength"], 2))   |   $(lpad(s["max_edge_weight"], 2))")
end

println("\n" * "="^70)
println("Summary: P(positive magnetization) at 50% initial fraction")
println("="^70)
println()
println("   p    | Random | Degree | Strength | Edge-greedy | Conv.Rate")
println("-"^65)
frac_50_idx = findfirst(x -> x ≈ 0.5, params["fractions"])
for p in p_values
    r = all_results[p]
    conv = round(r[:random_conv][frac_50_idx] * 100, digits=0)
    println("  $(lpad(p, 4)) |  $(lpad(round(r[:random_posmag][frac_50_idx], digits=2), 4))  |  $(lpad(round(r[:degree_posmag][frac_50_idx], digits=2), 4))  |   $(lpad(round(r[:strength_posmag][frac_50_idx], digits=2), 4))   |    $(lpad(round(r[:edge_greedy_posmag][frac_50_idx], digits=2), 4))     |   $(lpad(Int(conv), 3))%")
end

println("\nNote: Conv.Rate = fraction of runs reaching full consensus")

println("\n" * "="^70)
println("Experiment completed!")
println("="^70)

