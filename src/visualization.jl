"""
Visualization utilities for majority rule simulations.
"""

using Plots

"""
    plot_dynamics(sim::MajorityRuleSimulation; kwargs...)

Plot the magnetization trajectory from a simulation with stored history.
"""
function plot_dynamics(sim::MajorityRuleSimulation; kwargs...)
    if isempty(sim.history)
        error("No history stored. Create simulation with store_history=true")
    end
    
    mag_history = get_magnetization_history(sim)
    
    p = plot(0:length(mag_history)-1, mag_history;
        xlabel = "Time step",
        ylabel = "Magnetization",
        title = "Majority Rule Dynamics",
        legend = false,
        linewidth = 2,
        ylims = (-1.1, 1.1),
        kwargs...
    )
    
    hline!(p, [0], linestyle=:dash, color=:gray, alpha=0.5)
    
    return p
end

"""
    plot_consensus_time_distribution(results::Dict; kwargs...)

Plot histogram of consensus times from ensemble results.
"""
function plot_consensus_time_distribution(results::Dict; kwargs...)
    times = filter(!isnothing, results[:consensus_times])
    
    if isempty(times)
        error("No consensus times recorded")
    end
    
    p = histogram(times;
        xlabel = "Consensus time",
        ylabel = "Frequency",
        title = "Consensus Time Distribution",
        legend = false,
        alpha = 0.7,
        kwargs...
    )
    
    vline!(p, [mean(times)], linewidth=2, color=:red, 
           label="Mean = $(round(mean(times), digits=1))")
    
    return p
end

"""
    plot_magnetization_trajectory(sim::MajorityRuleSimulation; kwargs...)

Plot detailed magnetization trajectory with state counts.
"""
function plot_magnetization_trajectory(sim::MajorityRuleSimulation; kwargs...)
    if isempty(sim.history)
        error("No history stored")
    end
    
    mag_history = get_magnetization_history(sim)
    n = num_nodes(sim.hypergraph)
    
    pos_counts = [(1 + m) * n / 2 for m in mag_history]
    neg_counts = [(1 - m) * n / 2 for m in mag_history]
    
    t = 0:length(mag_history)-1
    
    p = plot(t, pos_counts;
        label = "+1 nodes",
        xlabel = "Time step",
        ylabel = "Node count",
        title = "State Evolution",
        linewidth = 2,
        kwargs...
    )
    
    plot!(p, t, neg_counts; label="-1 nodes", linewidth=2)
    
    return p
end

"""
    plot_scaling(results::Dict; kwargs...)

Plot consensus time scaling with system size.
"""
function plot_scaling(results::Dict; kwargs...)
    p = plot(results[:num_nodes], results[:mean_time];
        xlabel = "Number of nodes",
        ylabel = "Mean consensus time",
        title = "Consensus Time Scaling",
        marker = :circle,
        markersize = 6,
        linewidth = 2,
        ribbon = results[:std_time],
        fillalpha = 0.3,
        legend = false,
        kwargs...
    )
    
    return p
end

"""
    plot_hypergraph_stats(H::Hypergraph)

Plot degree distribution and hyperedge size distribution.
"""
function plot_hypergraph_stats(H::Hypergraph)
    degrees = values(get_node_degrees(H))
    sizes = get_hyperedge_sizes(H)
    
    p1 = histogram(collect(degrees);
        xlabel = "Degree",
        ylabel = "Count",
        title = "Node Degree Distribution",
        legend = false,
        alpha = 0.7
    )
    
    p2 = histogram(sizes;
        xlabel = "Hyperedge size",
        ylabel = "Count",
        title = "Hyperedge Size Distribution",
        legend = false,
        alpha = 0.7
    )
    
    return plot(p1, p2, layout=(1, 2), size=(900, 400))
end

