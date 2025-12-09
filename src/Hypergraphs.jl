module Hypergraphs

using Random
using Distributions
using StatsBase
using JSON
using ProgressMeter: Progress, next!
using Statistics

# Include submodules
include("hypergraph.jl")
include("majority_rule.jl")
include("analysis.jl")
include("visualization.jl")

# Export main types and functions
export Hypergraph
export num_nodes, num_hyperedges, get_node_degrees, get_hyperedge_sizes
export add_node!, add_hyperedge!, get_neighbors

# Construction
export create_uniform_hypergraph, create_power_law_hypergraph
export create_configuration_model, create_preferential_attachment_hypergraph
export create_growing_hypergraph, create_growing_hypergraph_by_edges

# Import/Export
export import_from_json, export_to_json, import_from_edge_list

# Randomization
export randomize_hyperedges!, randomize_stub_matching!

# Graph projection
export WeightedGraph, project_to_weighted_graph
export num_edges, get_weight, get_weighted_degree, get_weighted_degrees
export get_unweighted_degree, to_adjacency_matrix, export_weighted_graph_to_json

# Majority rule
export MajorityRuleSimulation, initialize_states!, step!, run_simulation!
export is_consensus, get_magnetization, get_state_counts, get_magnetization_history

# Analysis
export measure_consensus_time, detect_metastable_states
export run_ensemble, compute_statistics, scaling_analysis
export find_plateaus

# Visualization
export plot_dynamics, plot_consensus_time_distribution, plot_magnetization_trajectory
export plot_scaling, plot_hypergraph_stats

end # module

