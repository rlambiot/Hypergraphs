"""
Example usage and experiments for majority rule on hypergraphs.
"""

# Add the src directory to the load path
push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

using Hypergraphs
using Plots
using Statistics
using Dates
using JSON

# Create output directory
const OUTPUT_DIR = joinpath(@__DIR__, "..", "output")
mkpath(OUTPUT_DIR)
println("Output directory: $OUTPUT_DIR\n")

# Initialize experiment log
const EXPERIMENT_LOG = Dict{String, Any}(
    "timestamp" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS"),
    "experiments" => Dict{String, Any}()
)

"""
    log_experiment!(name, params, results)

Log an experiment with its parameters and results.
"""
function log_experiment!(name::String, params::Dict, results::Dict)
    EXPERIMENT_LOG["experiments"][name] = Dict(
        "parameters" => params,
        "results" => results
    )
end

"""
    save_experiment_log()

Save the experiment log to a JSON file.
"""
function save_experiment_log()
    log_file = joinpath(OUTPUT_DIR, "experiment_log.json")
    open(log_file, "w") do f
        JSON.print(f, EXPERIMENT_LOG, 2)
    end
    println("\nExperiment log saved to output/experiment_log.json")
end

#=============================================================================
# Example 1: Basic Simulation
=============================================================================#

println("="^60)
println("Example 1: Basic Majority Rule Simulation")
println("="^60)

# Parameters
ex1_params = Dict(
    "num_nodes" => 100,
    "num_edges" => 200,
    "edge_size" => 5,
    "hypergraph_seed" => 42,
    "simulation_seed" => 123,
    "p_positive" => 0.5,
    "max_steps" => 10000
)

# Create a uniform hypergraph
H = create_uniform_hypergraph(
    ex1_params["num_nodes"], 
    ex1_params["num_edges"], 
    ex1_params["edge_size"]; 
    seed=ex1_params["hypergraph_seed"]
)
println("Created hypergraph with $(num_nodes(H)) nodes and $(num_hyperedges(H)) hyperedges")

# Run a single simulation
sim = MajorityRuleSimulation(H; store_history=true, seed=ex1_params["simulation_seed"])
initialize_states!(sim; p_positive=ex1_params["p_positive"])

initial_mag = get_magnetization(sim)
println("Initial magnetization: $(round(initial_mag, digits=4))")

reached, steps = run_simulation!(sim, ex1_params["max_steps"]; verbose=true)

if reached
    println("Consensus reached at step $steps")
else
    println("No consensus after $(ex1_params["max_steps"]) steps")
end

# Log results
log_experiment!("1_basic_simulation", ex1_params, Dict(
    "initial_magnetization" => initial_mag,
    "consensus_reached" => reached,
    "consensus_time" => reached ? steps : nothing,
    "final_magnetization" => get_magnetization(sim)
))

# Plot the dynamics
p = plot_dynamics(sim)
savefig(p, joinpath(OUTPUT_DIR, "dynamics_example.png"))
println("Saved dynamics plot to output/dynamics_example.png")

#=============================================================================
# Example 2: Ensemble Analysis
=============================================================================#

println("\n" * "="^60)
println("Example 2: Ensemble Analysis")
println("="^60)

# Parameters
ex2_params = Dict(
    "num_nodes" => 200,
    "num_edges" => 500,
    "edge_size" => 5,
    "hypergraph_seed" => 42,
    "p_positive" => 0.5,
    "max_steps" => 50000,
    "num_runs" => 100
)

# Create a larger hypergraph
H = create_uniform_hypergraph(
    ex2_params["num_nodes"],
    ex2_params["num_edges"],
    ex2_params["edge_size"];
    seed=ex2_params["hypergraph_seed"]
)

# Run ensemble
results = run_ensemble(H, ex2_params["num_runs"], ex2_params["max_steps"]; 
                       p_positive=ex2_params["p_positive"])
stats = compute_statistics(results)

println("Ensemble results ($(ex2_params["num_runs"]) runs):")
println("  Convergence rate: $(round(stats[:convergence_rate] * 100, digits=1))%")
if haskey(stats, :mean_consensus_time)
    println("  Mean consensus time: $(round(stats[:mean_consensus_time], digits=1))")
    println("  Std consensus time: $(round(stats[:std_consensus_time], digits=1))")
end

# Log results
log_experiment!("2_ensemble_analysis", ex2_params, Dict(
    "convergence_rate" => stats[:convergence_rate],
    "mean_consensus_time" => get(stats, :mean_consensus_time, nothing),
    "std_consensus_time" => get(stats, :std_consensus_time, nothing),
    "median_consensus_time" => get(stats, :median_consensus_time, nothing),
    "mean_final_magnetization" => stats[:mean_final_magnetization]
))

# Plot distribution
if stats[:convergence_rate] > 0
    p = plot_consensus_time_distribution(results)
    savefig(p, joinpath(OUTPUT_DIR, "consensus_time_dist.png"))
    println("Saved consensus time distribution to output/consensus_time_dist.png")
end

#=============================================================================
# Example 3: Effect of Hyperedge Size
=============================================================================#

println("\n" * "="^60)
println("Example 3: Effect of Hyperedge Size")
println("="^60)

# Parameters
ex3_params = Dict(
    "num_nodes" => 100,
    "num_edges" => 200,
    "edge_sizes" => [3, 5, 7, 9, 11],
    "hypergraph_seed" => 42,
    "p_positive" => 0.5,
    "max_steps" => 20000,
    "num_runs" => 50
)

edge_sizes = ex3_params["edge_sizes"]
mean_times = Float64[]
std_times = Float64[]

for k in edge_sizes
    local H = create_uniform_hypergraph(
        ex3_params["num_nodes"], 
        ex3_params["num_edges"], 
        k; 
        seed=ex3_params["hypergraph_seed"]
    )
    local results = run_ensemble(H, ex3_params["num_runs"], ex3_params["max_steps"]; 
                                  show_progress=false)
    local stats = compute_statistics(results)
    
    t = get(stats, :mean_consensus_time, NaN)
    s = get(stats, :std_consensus_time, NaN)
    push!(mean_times, t)
    push!(std_times, s)
    println("  Edge size $k: τ = $(round(t, digits=1)) ± $(round(s, digits=1))")
end

# Log results
log_experiment!("3_edge_size_effect", ex3_params, Dict(
    "edge_sizes" => edge_sizes,
    "mean_consensus_times" => mean_times,
    "std_consensus_times" => std_times
))

p = plot(edge_sizes, mean_times;
    xlabel = "Hyperedge size",
    ylabel = "Mean consensus time",
    title = "Effect of Hyperedge Size",
    marker = :circle,
    markersize = 8,
    linewidth = 2,
    legend = false
)
savefig(p, joinpath(OUTPUT_DIR, "edge_size_effect.png"))
println("Saved edge size effect plot to output/edge_size_effect.png")

#=============================================================================
# Example 4: Metastable State Detection
=============================================================================#

println("\n" * "="^60)
println("Example 4: Metastable State Detection")
println("="^60)

# Parameters
ex4_params = Dict(
    "num_nodes" => 100,
    "num_edges" => 50,
    "edge_size" => 3,
    "hypergraph_seed" => 42,
    "max_steps" => 10000,
    "window_size" => 200,
    "threshold" => 0.05,
    "num_runs" => 20
)

# Create a hypergraph that might exhibit metastable behavior
# (sparse connections can lead to fragmentation)
H = create_uniform_hypergraph(
    ex4_params["num_nodes"],
    ex4_params["num_edges"],
    ex4_params["edge_size"];
    seed=ex4_params["hypergraph_seed"]
)

metastable = detect_metastable_states(H, ex4_params["max_steps"]; 
    window_size=ex4_params["window_size"], 
    threshold=ex4_params["threshold"], 
    num_runs=ex4_params["num_runs"]
)

if metastable[:metastable_detected]
    println("Metastable states detected!")
    println("  Number of metastable plateaus: $(length(metastable[:plateau_magnetizations]))")
    println("  Mean plateau duration: $(round(mean(metastable[:plateau_durations]), digits=1))")
else
    println("No clear metastable states detected")
    println("  All detected plateaus: $(length(metastable[:all_plateaus]))")
end

# Log results
log_experiment!("4_metastable_detection", ex4_params, Dict(
    "metastable_detected" => metastable[:metastable_detected],
    "num_metastable_plateaus" => length(metastable[:plateau_magnetizations]),
    "plateau_magnetizations" => metastable[:plateau_magnetizations],
    "plateau_durations" => metastable[:plateau_durations],
    "mean_plateau_duration" => isempty(metastable[:plateau_durations]) ? nothing : mean(metastable[:plateau_durations])
))

#=============================================================================
# Example 5: Power-Law Hyperedge Size Distribution
=============================================================================#

println("\n" * "="^60)
println("Example 5: Power-Law Hyperedge Size Distribution")
println("="^60)

# Parameters
ex5_params = Dict(
    "num_nodes" => 200,
    "num_edges" => 400,
    "uniform_edge_size" => 5,
    "powerlaw_min_size" => 2,
    "powerlaw_max_size" => 15,
    "powerlaw_exponent" => 2.5,
    "hypergraph_seed" => 42,
    "p_positive" => 0.5,
    "max_steps" => 30000,
    "num_runs" => 50
)

H_powerlaw = create_power_law_hypergraph(
    ex5_params["num_nodes"],
    ex5_params["num_edges"]; 
    min_size=ex5_params["powerlaw_min_size"],
    max_size=ex5_params["powerlaw_max_size"],
    size_exponent=ex5_params["powerlaw_exponent"],
    seed=ex5_params["hypergraph_seed"]
)

println("Power-law hypergraph statistics:")
sizes = get_hyperedge_sizes(H_powerlaw)
println("  Mean hyperedge size: $(round(mean(sizes), digits=2))")
println("  Size range: $(minimum(sizes)) - $(maximum(sizes))")

# Compare dynamics
results_uniform = run_ensemble(
    create_uniform_hypergraph(
        ex5_params["num_nodes"],
        ex5_params["num_edges"],
        ex5_params["uniform_edge_size"];
        seed=ex5_params["hypergraph_seed"]
    ),
    ex5_params["num_runs"],
    ex5_params["max_steps"];
    show_progress=false
)
results_powerlaw = run_ensemble(H_powerlaw, ex5_params["num_runs"], ex5_params["max_steps"]; 
                                 show_progress=false)

stats_uniform = compute_statistics(results_uniform)
stats_powerlaw = compute_statistics(results_powerlaw)

println("\nComparison:")
println("  Uniform: τ = $(round(get(stats_uniform, :mean_consensus_time, NaN), digits=1))")
println("  Power-law: τ = $(round(get(stats_powerlaw, :mean_consensus_time, NaN), digits=1))")

# Log results
log_experiment!("5_powerlaw_comparison", ex5_params, Dict(
    "powerlaw_mean_edge_size" => mean(sizes),
    "powerlaw_edge_size_range" => [minimum(sizes), maximum(sizes)],
    "uniform_mean_consensus_time" => get(stats_uniform, :mean_consensus_time, nothing),
    "uniform_convergence_rate" => stats_uniform[:convergence_rate],
    "powerlaw_mean_consensus_time" => get(stats_powerlaw, :mean_consensus_time, nothing),
    "powerlaw_convergence_rate" => stats_powerlaw[:convergence_rate]
))

#=============================================================================
# Example 6: Scaling Analysis
=============================================================================#

println("\n" * "="^60)
println("Example 6: Scaling Analysis")
println("="^60)

# Parameters
ex6_params = Dict(
    "num_nodes_range" => [50, 100, 150, 200, 300],
    "edges_per_node_ratio" => 2.0,
    "edge_size" => 5,
    "num_runs" => 30,
    "max_steps_factor" => 500
)

scaling_results = scaling_analysis(
    ex6_params["num_nodes_range"],
    ex6_params["edges_per_node_ratio"],
    ex6_params["edge_size"],
    ex6_params["num_runs"],
    ex6_params["max_steps_factor"]
)

# Log results
log_experiment!("6_scaling_analysis", ex6_params, Dict(
    "num_nodes" => scaling_results[:num_nodes],
    "mean_consensus_times" => scaling_results[:mean_time],
    "std_consensus_times" => scaling_results[:std_time],
    "convergence_rates" => scaling_results[:convergence_rate]
))

p = plot_scaling(scaling_results)
savefig(p, joinpath(OUTPUT_DIR, "scaling_analysis.png"))
println("Saved scaling plot to output/scaling_analysis.png")

#=============================================================================
# Example 7: Randomization Comparison
=============================================================================#

println("\n" * "="^60)
println("Example 7: Randomization Effects")
println("="^60)

# Parameters
ex7_params = Dict(
    "num_nodes" => 100,
    "num_edges" => 200,
    "edge_size" => 5,
    "hypergraph_seed" => 42,
    "randomization_seed" => 42,
    "p_positive" => 0.5,
    "max_steps" => 20000,
    "num_runs" => 50
)

# Original hypergraph
H_original = create_preferential_attachment_hypergraph(
    ex7_params["num_nodes"],
    ex7_params["num_edges"],
    ex7_params["edge_size"];
    seed=ex7_params["hypergraph_seed"]
)

# Randomized version (preserves size distribution only)
H_random = copy(H_original)
randomize_hyperedges!(H_random; seed=ex7_params["randomization_seed"])

results_orig = run_ensemble(H_original, ex7_params["num_runs"], ex7_params["max_steps"]; 
                            show_progress=false)
results_rand = run_ensemble(H_random, ex7_params["num_runs"], ex7_params["max_steps"]; 
                            show_progress=false)

stats_orig = compute_statistics(results_orig)
stats_rand = compute_statistics(results_rand)

println("Original (preferential attachment):")
println("  Mean τ: $(round(get(stats_orig, :mean_consensus_time, NaN), digits=1))")
println("  Convergence rate: $(round(stats_orig[:convergence_rate] * 100, digits=1))%")
println("Randomized:")
println("  Mean τ: $(round(get(stats_rand, :mean_consensus_time, NaN), digits=1))")
println("  Convergence rate: $(round(stats_rand[:convergence_rate] * 100, digits=1))%")

# Log results
log_experiment!("7_randomization_effects", ex7_params, Dict(
    "original_mean_consensus_time" => get(stats_orig, :mean_consensus_time, nothing),
    "original_convergence_rate" => stats_orig[:convergence_rate],
    "randomized_mean_consensus_time" => get(stats_rand, :mean_consensus_time, nothing),
    "randomized_convergence_rate" => stats_rand[:convergence_rate]
))

#=============================================================================
# Save experiment log and finish
=============================================================================#

save_experiment_log()

println("\n" * "="^60)
println("All examples completed!")
println("="^60)
