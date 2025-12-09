"""
Discrete-time majority rule dynamics on hypergraphs.
"""

#=============================================================================
# Simulation State
=============================================================================#

"""
    MajorityRuleSimulation

Holds the state of a majority rule simulation on a hypergraph.

# Fields
- `hypergraph::Hypergraph`: The underlying hypergraph
- `states::Dict{Int, Int}`: Current state (+1 or -1) of each node
- `time::Int`: Current time step
- `history::Vector{Dict{Int, Int}}`: History of states (optional)
- `store_history::Bool`: Whether to store full state history
"""
mutable struct MajorityRuleSimulation
    hypergraph::Hypergraph
    states::Dict{Int, Int}
    time::Int
    history::Vector{Dict{Int, Int}}
    store_history::Bool
    rng::AbstractRNG
    
    function MajorityRuleSimulation(H::Hypergraph; store_history::Bool=false, seed=nothing)
        rng = isnothing(seed) ? Random.default_rng() : Random.MersenneTwister(seed)
        states = Dict{Int, Int}()
        new(H, states, 0, Vector{Dict{Int, Int}}(), store_history, rng)
    end
end

"""
    initialize_states!(sim::MajorityRuleSimulation; p_positive=0.5)

Initialize node states randomly. Each node is +1 with probability p_positive, else -1.
"""
function initialize_states!(sim::MajorityRuleSimulation; p_positive::Float64=0.5)
    sim.time = 0
    sim.history = Vector{Dict{Int, Int}}()
    
    for node in sim.hypergraph.nodes
        sim.states[node] = rand(sim.rng) < p_positive ? 1 : -1
    end
    
    if sim.store_history
        push!(sim.history, copy(sim.states))
    end
    
    return sim
end

"""
    initialize_states!(sim::MajorityRuleSimulation, initial_states::Dict{Int, Int})

Initialize with specific states.
"""
function initialize_states!(sim::MajorityRuleSimulation, initial_states::Dict{Int, Int})
    sim.time = 0
    sim.history = Vector{Dict{Int, Int}}()
    sim.states = copy(initial_states)
    
    if sim.store_history
        push!(sim.history, copy(sim.states))
    end
    
    return sim
end

#=============================================================================
# Dynamics
=============================================================================#

"""
    step!(sim::MajorityRuleSimulation)

Perform one step of the majority rule dynamics:
1. Select a random hyperedge
2. Compute the majority state within the hyperedge
3. All nodes in the hyperedge adopt the majority state

For ties, a random choice is made.
"""
function step!(sim::MajorityRuleSimulation)
    H = sim.hypergraph
    
    if isempty(H.hyperedges)
        return sim
    end
    
    # Select random hyperedge
    edge_idx = rand(sim.rng, 1:length(H.hyperedges))
    edge = H.hyperedges[edge_idx]
    
    if isempty(edge)
        return sim
    end
    
    # Compute majority
    total = sum(sim.states[node] for node in edge)
    
    if total > 0
        majority = 1
    elseif total < 0
        majority = -1
    else
        # Tie: random choice
        majority = rand(sim.rng, [-1, 1])
    end
    
    # Update all nodes in hyperedge
    for node in edge
        sim.states[node] = majority
    end
    
    sim.time += 1
    
    if sim.store_history
        push!(sim.history, copy(sim.states))
    end
    
    return sim
end

"""
    run_simulation!(sim::MajorityRuleSimulation, max_steps::Int; 
                    stop_at_consensus::Bool=true, verbose::Bool=false)

Run the simulation for up to max_steps.

# Arguments
- `max_steps`: Maximum number of steps
- `stop_at_consensus`: Stop early if consensus is reached
- `verbose`: Print progress

# Returns
- `consensus_reached::Bool`
- `steps_taken::Int`
"""
function run_simulation!(
    sim::MajorityRuleSimulation, 
    max_steps::Int;
    stop_at_consensus::Bool = true,
    verbose::Bool = false
)
    for t in 1:max_steps
        step!(sim)
        
        if stop_at_consensus && is_consensus(sim)
            verbose && println("Consensus reached at step $t")
            return true, t
        end
        
        if verbose && t % 1000 == 0
            m = get_magnetization(sim)
            println("Step $t: magnetization = $(round(m, digits=4))")
        end
    end
    
    return is_consensus(sim), max_steps
end

#=============================================================================
# State Queries
=============================================================================#

"""
    is_consensus(sim::MajorityRuleSimulation) -> Bool

Check if all nodes have the same state.
"""
function is_consensus(sim::MajorityRuleSimulation)
    if isempty(sim.states)
        return true
    end
    
    first_state = first(values(sim.states))
    return all(s == first_state for s in values(sim.states))
end

"""
    get_magnetization(sim::MajorityRuleSimulation) -> Float64

Compute the magnetization (mean state) of the system.
Returns a value in [-1, 1].
"""
function get_magnetization(sim::MajorityRuleSimulation)
    if isempty(sim.states)
        return 0.0
    end
    return mean(values(sim.states))
end

"""
    get_state_counts(sim::MajorityRuleSimulation) -> Tuple{Int, Int}

Return (count_positive, count_negative).
"""
function get_state_counts(sim::MajorityRuleSimulation)
    pos = count(s -> s == 1, values(sim.states))
    neg = count(s -> s == -1, values(sim.states))
    return pos, neg
end

"""
    get_magnetization_history(sim::MajorityRuleSimulation) -> Vector{Float64}

Get the magnetization at each recorded time step.
Requires store_history=true.
"""
function get_magnetization_history(sim::MajorityRuleSimulation)
    return [mean(values(state_dict)) for state_dict in sim.history]
end

