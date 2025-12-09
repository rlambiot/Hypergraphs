"""
Analysis tools for majority rule dynamics on hypergraphs.
"""

#=============================================================================
# Consensus Time Analysis
=============================================================================#

"""
    measure_consensus_time(H::Hypergraph, max_steps::Int; 
                           p_positive=0.5, seed=nothing) -> Union{Int, Nothing}

Run a single simulation and return the consensus time, or nothing if not reached.
"""
function measure_consensus_time(
    H::Hypergraph, 
    max_steps::Int;
    p_positive::Float64 = 0.5,
    seed = nothing
)
    sim = MajorityRuleSimulation(H; seed=seed)
    initialize_states!(sim; p_positive=p_positive)
    
    reached, steps = run_simulation!(sim, max_steps)
    
    return reached ? steps : nothing
end

"""
    run_ensemble(H::Hypergraph, num_runs::Int, max_steps::Int;
                 p_positive=0.5, show_progress=true) -> Dict

Run an ensemble of simulations and collect statistics.

# Returns
Dictionary with:
- `:consensus_times`: Vector of consensus times (nothing for non-converged)
- `:final_magnetizations`: Final magnetization for each run
- `:convergence_rate`: Fraction of runs that reached consensus
"""
function run_ensemble(
    H::Hypergraph, 
    num_runs::Int, 
    max_steps::Int;
    p_positive::Float64 = 0.5,
    show_progress::Bool = true
)
    consensus_times = Vector{Union{Int, Nothing}}(undef, num_runs)
    final_magnetizations = Vector{Float64}(undef, num_runs)
    
    prog = show_progress ? Progress(num_runs; desc="Running ensemble: ") : nothing
    
    for i in 1:num_runs
        sim = MajorityRuleSimulation(H; seed=i)
        initialize_states!(sim; p_positive=p_positive)
        
        reached, steps = run_simulation!(sim, max_steps)
        
        consensus_times[i] = reached ? steps : nothing
        final_magnetizations[i] = get_magnetization(sim)
        
        !isnothing(prog) && next!(prog)
    end
    
    converged = count(!isnothing, consensus_times)
    
    return Dict(
        :consensus_times => consensus_times,
        :final_magnetizations => final_magnetizations,
        :convergence_rate => converged / num_runs,
        :num_converged => converged
    )
end

"""
    compute_statistics(results::Dict) -> Dict

Compute summary statistics from ensemble results.
"""
function compute_statistics(results::Dict)
    times = filter(!isnothing, results[:consensus_times])
    mags = results[:final_magnetizations]
    
    stats = Dict{Symbol, Any}()
    
    if !isempty(times)
        stats[:mean_consensus_time] = mean(times)
        stats[:median_consensus_time] = median(times)
        stats[:std_consensus_time] = std(times)
        stats[:min_consensus_time] = minimum(times)
        stats[:max_consensus_time] = maximum(times)
    end
    
    stats[:mean_final_magnetization] = mean(mags)
    stats[:std_final_magnetization] = std(mags)
    stats[:convergence_rate] = results[:convergence_rate]
    
    return stats
end

#=============================================================================
# Metastable State Detection
=============================================================================#

"""
    detect_metastable_states(H::Hypergraph, max_steps::Int;
                             window_size=100, threshold=0.01,
                             num_runs=10, seed=nothing) -> Dict

Detect potential metastable states by analyzing magnetization plateaus.

A metastable state is detected when the magnetization remains nearly constant
(variation < threshold) for window_size consecutive steps.

# Returns
Dictionary with:
- `:metastable_detected`: Whether any metastable states were found
- `:plateau_magnetizations`: Magnetization values at detected plateaus
- `:plateau_durations`: How long each plateau lasted
"""
function detect_metastable_states(
    H::Hypergraph, 
    max_steps::Int;
    window_size::Int = 100,
    threshold::Float64 = 0.01,
    num_runs::Int = 10,
    seed = nothing
)
    all_plateaus = Vector{Float64}()
    all_durations = Vector{Int}()
    
    for run in 1:num_runs
        run_seed = isnothing(seed) ? nothing : seed + run
        sim = MajorityRuleSimulation(H; store_history=true, seed=run_seed)
        initialize_states!(sim)
        run_simulation!(sim, max_steps; stop_at_consensus=false)
        
        mag_history = get_magnetization_history(sim)
        
        # Detect plateaus
        plateaus, durations = find_plateaus(mag_history, window_size, threshold)
        append!(all_plateaus, plateaus)
        append!(all_durations, durations)
    end
    
    # Filter out consensus states (|m| ≈ 1)
    metastable_idx = findall(m -> abs(abs(m) - 1.0) > 0.05, all_plateaus)
    
    return Dict(
        :metastable_detected => !isempty(metastable_idx),
        :plateau_magnetizations => all_plateaus[metastable_idx],
        :plateau_durations => isempty(metastable_idx) ? Int[] : all_durations[metastable_idx],
        :all_plateaus => all_plateaus,
        :all_durations => all_durations
    )
end

"""
    find_plateaus(mag_history, window_size, threshold)

Find plateaus in magnetization history.
"""
function find_plateaus(mag_history::Vector{Float64}, window_size::Int, threshold::Float64)
    plateaus = Float64[]
    durations = Int[]
    
    n = length(mag_history)
    if n < window_size
        return plateaus, durations
    end
    
    i = 1
    while i <= n - window_size + 1
        window = @view mag_history[i:i+window_size-1]
        variation = maximum(window) - minimum(window)
        
        if variation < threshold
            # Found a plateau, extend it
            plateau_start = i
            plateau_mag = mean(window)
            
            j = i + window_size
            while j <= n && abs(mag_history[j] - plateau_mag) < threshold
                j += 1
            end
            
            push!(plateaus, plateau_mag)
            push!(durations, j - plateau_start)
            
            i = j
        else
            i += 1
        end
    end
    
    return plateaus, durations
end

#=============================================================================
# Scaling Analysis
=============================================================================#

"""
    scaling_analysis(num_nodes_range, num_edges_ratio, edge_size, 
                     num_runs, max_steps_factor; kwargs...) -> Dict

Study how consensus time scales with system size.

# Arguments
- `num_nodes_range`: Range of node counts to test
- `num_edges_ratio`: Ratio of edges to nodes
- `edge_size`: Size of each hyperedge
- `num_runs`: Number of runs per configuration
- `max_steps_factor`: max_steps = max_steps_factor * num_nodes
"""
function scaling_analysis(
    num_nodes_range::AbstractVector{Int},
    num_edges_ratio::Float64,
    edge_size::Int,
    num_runs::Int,
    max_steps_factor::Int;
    show_progress::Bool = true
)
    results = Dict(
        :num_nodes => Int[],
        :mean_time => Float64[],
        :std_time => Float64[],
        :convergence_rate => Float64[]
    )
    
    for n in num_nodes_range
        num_edges = round(Int, n * num_edges_ratio)
        max_steps = n * max_steps_factor
        
        H = create_uniform_hypergraph(n, num_edges, edge_size)
        ensemble = run_ensemble(H, num_runs, max_steps; show_progress=false)
        stats = compute_statistics(ensemble)
        
        push!(results[:num_nodes], n)
        push!(results[:mean_time], get(stats, :mean_consensus_time, NaN))
        push!(results[:std_time], get(stats, :std_consensus_time, NaN))
        push!(results[:convergence_rate], stats[:convergence_rate])
        
        if show_progress
            println("N=$n: τ=$(round(get(stats, :mean_consensus_time, NaN), digits=1)), " *
                   "conv=$(round(stats[:convergence_rate]*100, digits=1))%")
        end
    end
    
    return results
end

