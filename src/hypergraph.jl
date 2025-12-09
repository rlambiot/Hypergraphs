"""
Hypergraph data structure and construction methods.
"""

#=============================================================================
# Hypergraph Type
=============================================================================#

"""
    Hypergraph

A hypergraph consisting of nodes and hyperedges (sets of nodes).

# Fields
- `nodes::Set{Int}`: Set of node indices
- `hyperedges::Vector{Set{Int}}`: Vector of hyperedges (each is a set of nodes)
"""
mutable struct Hypergraph
    nodes::Set{Int}
    hyperedges::Vector{Set{Int}}
    
    Hypergraph() = new(Set{Int}(), Vector{Set{Int}}())
end

# Basic accessors
num_nodes(H::Hypergraph) = length(H.nodes)
num_hyperedges(H::Hypergraph) = length(H.hyperedges)

function add_node!(H::Hypergraph, node::Int)
    push!(H.nodes, node)
    return H
end

function add_hyperedge!(H::Hypergraph, edge::Set{Int})
    union!(H.nodes, edge)
    push!(H.hyperedges, edge)
    return H
end

function add_hyperedge!(H::Hypergraph, edge::Vector{Int})
    add_hyperedge!(H, Set(edge))
end

"""
    get_node_degrees(H::Hypergraph) -> Dict{Int, Int}

Return the degree (number of hyperedges containing each node) for all nodes.
"""
function get_node_degrees(H::Hypergraph)
    degrees = Dict{Int, Int}()
    for node in H.nodes
        degrees[node] = 0
    end
    for edge in H.hyperedges
        for node in edge
            degrees[node] += 1
        end
    end
    return degrees
end

"""
    get_hyperedge_sizes(H::Hypergraph) -> Vector{Int}

Return the size of each hyperedge.
"""
get_hyperedge_sizes(H::Hypergraph) = [length(e) for e in H.hyperedges]

"""
    get_neighbors(H::Hypergraph, node::Int) -> Set{Int}

Get all nodes that share at least one hyperedge with the given node.
"""
function get_neighbors(H::Hypergraph, node::Int)
    neighbors = Set{Int}()
    for edge in H.hyperedges
        if node in edge
            union!(neighbors, edge)
        end
    end
    delete!(neighbors, node)
    return neighbors
end

Base.copy(H::Hypergraph) = begin
    H_new = Hypergraph()
    H_new.nodes = copy(H.nodes)
    H_new.hyperedges = [copy(e) for e in H.hyperedges]
    return H_new
end

#=============================================================================
# Construction Methods
=============================================================================#

"""
    create_uniform_hypergraph(num_nodes, num_edges, edge_size; seed=nothing)

Create a hypergraph with uniform hyperedge size.

# Arguments
- `num_nodes::Int`: Number of nodes
- `num_edges::Int`: Number of hyperedges
- `edge_size::Int`: Size of each hyperedge
- `seed`: Random seed (optional)
"""
function create_uniform_hypergraph(
    num_nodes::Int, 
    num_edges::Int, 
    edge_size::Int;
    seed=nothing
)
    rng = isnothing(seed) ? Random.default_rng() : Random.MersenneTwister(seed)
    
    H = Hypergraph()
    
    # Add all nodes
    for i in 1:num_nodes
        add_node!(H, i)
    end
    
    # Create random hyperedges
    for _ in 1:num_edges
        edge = Set(sample(rng, 1:num_nodes, edge_size; replace=false))
        add_hyperedge!(H, edge)
    end
    
    return H
end

"""
    create_power_law_hypergraph(num_nodes, num_edges; min_size=2, max_size=10, 
                                 size_exponent=2.5, seed=nothing)

Create a hypergraph with power-law distributed hyperedge sizes.
"""
function create_power_law_hypergraph(
    num_nodes::Int,
    num_edges::Int;
    min_size::Int = 2,
    max_size::Int = 10,
    size_exponent::Float64 = 2.5,
    seed = nothing
)
    rng = isnothing(seed) ? Random.default_rng() : Random.MersenneTwister(seed)
    
    H = Hypergraph()
    
    for i in 1:num_nodes
        add_node!(H, i)
    end
    
    # Generate power-law distributed sizes
    sizes = min_size:max_size
    probs = Float64.(sizes) .^ (-size_exponent)
    probs ./= sum(probs)
    
    size_dist = Categorical(probs)
    
    for _ in 1:num_edges
        size = sizes[rand(rng, size_dist)]
        size = min(size, num_nodes)
        edge = Set(sample(rng, 1:num_nodes, size; replace=false))
        add_hyperedge!(H, edge)
    end
    
    return H
end

"""
    create_configuration_model(degree_sequence, size_sequence; seed=nothing)

Create a hypergraph using configuration model with specified degree and size sequences.

Sum of degrees must equal sum of sizes.
"""
function create_configuration_model(
    degree_sequence::Vector{Int},
    size_sequence::Vector{Int};
    seed = nothing
)
    rng = isnothing(seed) ? Random.default_rng() : Random.MersenneTwister(seed)
    
    if sum(degree_sequence) != sum(size_sequence)
        error("Sum of degrees ($(sum(degree_sequence))) must equal sum of sizes ($(sum(size_sequence)))")
    end
    
    H = Hypergraph()
    num_nodes = length(degree_sequence)
    
    # Create stubs for each node
    node_stubs = Int[]
    for (node, degree) in enumerate(degree_sequence)
        append!(node_stubs, fill(node, degree))
    end
    
    # Shuffle stubs
    shuffle!(rng, node_stubs)
    
    # Create hyperedges by consuming stubs
    idx = 1
    for size in size_sequence
        edge = Set(node_stubs[idx:idx+size-1])
        add_hyperedge!(H, edge)
        idx += size
    end
    
    return H
end

"""
    create_preferential_attachment_hypergraph(num_nodes, num_edges, edge_size; seed=nothing)

Create a hypergraph using preferential attachment mechanism.
"""
function create_preferential_attachment_hypergraph(
    num_nodes::Int,
    num_edges::Int,
    edge_size::Int = 3;
    seed = nothing
)
    rng = isnothing(seed) ? Random.default_rng() : Random.MersenneTwister(seed)
    
    H = Hypergraph()
    
    for i in 1:num_nodes
        add_node!(H, i)
    end
    
    # Initialize with uniform probability
    degrees = ones(Float64, num_nodes)
    
    for _ in 1:num_edges
        # Compute selection probabilities
        probs = degrees ./ sum(degrees)
        
        # Select nodes for hyperedge (without replacement)
        selected = Set{Int}()
        while length(selected) < edge_size
            node = sample(rng, 1:num_nodes, Weights(probs))
            push!(selected, node)
        end
        
        add_hyperedge!(H, selected)
        
        # Update degrees
        for node in selected
            degrees[node] += 1
        end
    end
    
    return H
end

"""
    create_growing_hypergraph(num_nodes, p; seed=nothing)

Create a hypergraph using a growth model with overlapping hyperedges.

# Growth mechanism
1. Start with one hyperedge of size 3 (nodes 1, 2, 3)
2. At each step, select a random existing hyperedge, then:
   - With probability p: pick 1 node from that hyperedge + add 2 new nodes → new hyperedge
   - With probability 1-p: pick 2 nodes from that hyperedge + add 1 new node → new hyperedge
3. Continue until the desired number of nodes is reached

# Arguments
- `num_nodes::Int`: Target number of nodes (must be ≥ 3)
- `p::Float64`: Probability of "branching" mode (1 old + 2 new nodes). 
  Higher p → more tree-like; lower p → more clustered/overlapping
- `seed`: Random seed (optional)

# Returns
A `Hypergraph` with exactly `num_nodes` nodes and hyperedges of size 3.

# Example
```julia
H = create_growing_hypergraph(100, 0.5; seed=42)  # Balanced growth
H_tree = create_growing_hypergraph(100, 1.0; seed=42)  # Tree-like
H_clustered = create_growing_hypergraph(100, 0.0; seed=42)  # Clustered
```
"""
function create_growing_hypergraph(
    num_nodes::Int,
    p::Float64;
    seed = nothing
)
    if num_nodes < 3
        error("num_nodes must be at least 3")
    end
    if p < 0.0 || p > 1.0
        error("p must be between 0 and 1")
    end
    
    rng = isnothing(seed) ? Random.default_rng() : Random.MersenneTwister(seed)
    
    H = Hypergraph()
    
    # Start with first hyperedge: nodes 1, 2, 3
    add_hyperedge!(H, Set([1, 2, 3]))
    next_node_id = 4
    
    # Grow until we reach desired number of nodes
    while next_node_id <= num_nodes
        # Select a random existing hyperedge
        edge_idx = rand(rng, 1:length(H.hyperedges))
        selected_edge = collect(H.hyperedges[edge_idx])
        
        if rand(rng) < p
            # Branching mode: 1 old node + 2 new nodes
            old_node = selected_edge[rand(rng, 1:3)]
            
            if next_node_id + 1 <= num_nodes
                # Can add 2 new nodes
                new_node1 = next_node_id
                new_node2 = next_node_id + 1
                add_hyperedge!(H, Set([old_node, new_node1, new_node2]))
                next_node_id += 2
            elseif next_node_id <= num_nodes
                # Can only add 1 new node - switch to clustering mode
                old_nodes = sample(rng, selected_edge, 2; replace=false)
                new_node = next_node_id
                add_hyperedge!(H, Set([old_nodes[1], old_nodes[2], new_node]))
                next_node_id += 1
            end
        else
            # Clustering mode: 2 old nodes + 1 new node
            if next_node_id <= num_nodes
                old_nodes = sample(rng, selected_edge, 2; replace=false)
                new_node = next_node_id
                add_hyperedge!(H, Set([old_nodes[1], old_nodes[2], new_node]))
                next_node_id += 1
            end
        end
    end
    
    return H
end

"""
    create_growing_hypergraph_by_edges(num_edges, p; seed=nothing)

Create a growing hypergraph with a specified number of hyperedges.

Same growth mechanism as `create_growing_hypergraph`, but stops when the 
target number of hyperedges is reached instead of nodes.

# Arguments
- `num_edges::Int`: Target number of hyperedges (must be ≥ 1)
- `p::Float64`: Probability of "branching" mode
- `seed`: Random seed (optional)
"""
function create_growing_hypergraph_by_edges(
    num_edges::Int,
    p::Float64;
    seed = nothing
)
    if num_edges < 1
        error("num_edges must be at least 1")
    end
    if p < 0.0 || p > 1.0
        error("p must be between 0 and 1")
    end
    
    rng = isnothing(seed) ? Random.default_rng() : Random.MersenneTwister(seed)
    
    H = Hypergraph()
    
    # Start with first hyperedge: nodes 1, 2, 3
    add_hyperedge!(H, Set([1, 2, 3]))
    next_node_id = 4
    
    # Grow until we reach desired number of edges
    while length(H.hyperedges) < num_edges
        # Select a random existing hyperedge
        edge_idx = rand(rng, 1:length(H.hyperedges))
        selected_edge = collect(H.hyperedges[edge_idx])
        
        if rand(rng) < p
            # Branching mode: 1 old node + 2 new nodes
            old_node = selected_edge[rand(rng, 1:3)]
            new_node1 = next_node_id
            new_node2 = next_node_id + 1
            add_hyperedge!(H, Set([old_node, new_node1, new_node2]))
            next_node_id += 2
        else
            # Clustering mode: 2 old nodes + 1 new node
            old_nodes = sample(rng, selected_edge, 2; replace=false)
            new_node = next_node_id
            add_hyperedge!(H, Set([old_nodes[1], old_nodes[2], new_node]))
            next_node_id += 1
        end
    end
    
    return H
end

#=============================================================================
# Import/Export Functions
=============================================================================#

"""
    import_from_json(filepath::String) -> Hypergraph

Import hypergraph from JSON file.

Expected format:
```json
{
    "nodes": [1, 2, 3, ...],
    "hyperedges": [[1, 2, 3], [2, 4], ...]
}
```
"""
function import_from_json(filepath::String)
    data = JSON.parsefile(filepath)
    
    H = Hypergraph()
    
    if haskey(data, "nodes")
        for node in data["nodes"]
            add_node!(H, node)
        end
    end
    
    for edge in get(data, "hyperedges", [])
        add_hyperedge!(H, Set{Int}(edge))
    end
    
    return H
end

"""
    export_to_json(H::Hypergraph, filepath::String)

Export hypergraph to JSON file.
"""
function export_to_json(H::Hypergraph, filepath::String)
    data = Dict(
        "nodes" => collect(H.nodes),
        "hyperedges" => [collect(e) for e in H.hyperedges]
    )
    
    open(filepath, "w") do f
        JSON.print(f, data, 2)
    end
end

"""
    import_from_edge_list(filepath::String; delimiter=',') -> Hypergraph

Import hypergraph from edge list file where each line is a hyperedge.
"""
function import_from_edge_list(filepath::String; delimiter::Char=',')
    H = Hypergraph()
    
    open(filepath, "r") do f
        for line in eachline(f)
            line = strip(line)
            isempty(line) && continue
            
            nodes = parse.(Int, split(line, delimiter))
            add_hyperedge!(H, Set(nodes))
        end
    end
    
    return H
end

#=============================================================================
# Randomization Methods
=============================================================================#

"""
    randomize_hyperedges!(H::Hypergraph; seed=nothing)

Randomize hyperedges while preserving size distribution.
Each hyperedge is replaced with a random set of nodes of the same size.
"""
function randomize_hyperedges!(H::Hypergraph; seed=nothing)
    rng = isnothing(seed) ? Random.default_rng() : Random.MersenneTwister(seed)
    node_list = collect(H.nodes)
    
    for (i, edge) in enumerate(H.hyperedges)
        size = length(edge)
        new_edge = Set(sample(rng, node_list, size; replace=false))
        H.hyperedges[i] = new_edge
    end
    
    return H
end

"""
    randomize_stub_matching!(H::Hypergraph; num_swaps=nothing, seed=nothing)

Randomize hypergraph by stub matching (double-edge swaps).
Preserves both degree sequence and size sequence.
"""
function randomize_stub_matching!(H::Hypergraph; num_swaps=nothing, seed=nothing)
    rng = isnothing(seed) ? Random.default_rng() : Random.MersenneTwister(seed)
    
    num_swaps = isnothing(num_swaps) ? 10 * num_hyperedges(H) : num_swaps
    
    for _ in 1:num_swaps
        # Select two random hyperedges
        if num_hyperedges(H) < 2
            continue
        end
        
        i, j = sample(rng, 1:num_hyperedges(H), 2; replace=false)
        edge_i = H.hyperedges[i]
        edge_j = H.hyperedges[j]
        
        # Select a random node from each
        if isempty(edge_i) || isempty(edge_j)
            continue
        end
        
        node_i = rand(rng, collect(edge_i))
        node_j = rand(rng, collect(edge_j))
        
        # Swap if it doesn't create multi-edges
        if node_j ∉ edge_i && node_i ∉ edge_j
            delete!(edge_i, node_i)
            push!(edge_i, node_j)
            delete!(edge_j, node_j)
            push!(edge_j, node_i)
        end
    end
    
    return H
end

#=============================================================================
# Graph Projection
=============================================================================#

"""
    WeightedGraph

A simple weighted graph represented as an adjacency dictionary.

# Fields
- `nodes::Set{Int}`: Set of node indices
- `edges::Dict{Tuple{Int,Int}, Int}`: Edge weights indexed by (i,j) pairs with i < j
"""
struct WeightedGraph
    nodes::Set{Int}
    edges::Dict{Tuple{Int,Int}, Int}
end

"""
    project_to_weighted_graph(H::Hypergraph) -> WeightedGraph

Create a weighted graph projection from a hypergraph.

The weight of an edge (i, j) is the number of hyperedges that contain both nodes i and j.

# Returns
A `WeightedGraph` with:
- `nodes`: Same nodes as the hypergraph
- `edges`: Dictionary mapping (i,j) pairs (with i < j) to their weights

# Example
```julia
H = create_uniform_hypergraph(10, 20, 3)
G = project_to_weighted_graph(H)
println("Number of edges: ", length(G.edges))
println("Total weight: ", sum(values(G.edges)))
```
"""
function project_to_weighted_graph(H::Hypergraph)
    edges = Dict{Tuple{Int,Int}, Int}()
    
    # For each hyperedge, increment weight for all pairs of nodes
    for hyperedge in H.hyperedges
        nodes_in_edge = collect(hyperedge)
        n = length(nodes_in_edge)
        
        for i in 1:n
            for j in (i+1):n
                # Ensure canonical ordering (smaller index first)
                u, v = minmax(nodes_in_edge[i], nodes_in_edge[j])
                key = (u, v)
                edges[key] = get(edges, key, 0) + 1
            end
        end
    end
    
    return WeightedGraph(copy(H.nodes), edges)
end

# Accessors for WeightedGraph
num_nodes(G::WeightedGraph) = length(G.nodes)
num_edges(G::WeightedGraph) = length(G.edges)

"""
    get_weight(G::WeightedGraph, i::Int, j::Int) -> Int

Get the weight of edge (i, j). Returns 0 if no edge exists.
"""
function get_weight(G::WeightedGraph, i::Int, j::Int)
    u, v = minmax(i, j)
    return get(G.edges, (u, v), 0)
end

"""
    get_weighted_degree(G::WeightedGraph, node::Int) -> Int

Get the weighted degree (sum of edge weights) for a node.
"""
function get_weighted_degree(G::WeightedGraph, node::Int)
    total = 0
    for ((u, v), w) in G.edges
        if u == node || v == node
            total += w
        end
    end
    return total
end

"""
    get_weighted_degrees(G::WeightedGraph) -> Dict{Int, Int}

Get the weighted degree for all nodes.
"""
function get_weighted_degrees(G::WeightedGraph)
    degrees = Dict{Int, Int}(n => 0 for n in G.nodes)
    for ((u, v), w) in G.edges
        degrees[u] += w
        degrees[v] += w
    end
    return degrees
end

"""
    get_unweighted_degree(G::WeightedGraph, node::Int) -> Int

Get the unweighted degree (number of neighbors) for a node.
"""
function get_unweighted_degree(G::WeightedGraph, node::Int)
    count = 0
    for (u, v) in keys(G.edges)
        if u == node || v == node
            count += 1
        end
    end
    return count
end

"""
    get_neighbors(G::WeightedGraph, node::Int) -> Vector{Tuple{Int, Int}}

Get neighbors of a node with their edge weights.
Returns vector of (neighbor, weight) tuples.
"""
function get_neighbors(G::WeightedGraph, node::Int)
    neighbors = Tuple{Int, Int}[]
    for ((u, v), w) in G.edges
        if u == node
            push!(neighbors, (v, w))
        elseif v == node
            push!(neighbors, (u, w))
        end
    end
    return neighbors
end

"""
    to_adjacency_matrix(G::WeightedGraph) -> Tuple{Matrix{Int}, Vector{Int}}

Convert weighted graph to an adjacency matrix.

# Returns
- `A`: Symmetric adjacency matrix with weights
- `node_order`: Vector mapping matrix indices to node IDs
"""
function to_adjacency_matrix(G::WeightedGraph)
    node_list = sort(collect(G.nodes))
    n = length(node_list)
    node_to_idx = Dict(node => i for (i, node) in enumerate(node_list))
    
    A = zeros(Int, n, n)
    
    for ((u, v), w) in G.edges
        i, j = node_to_idx[u], node_to_idx[v]
        A[i, j] = w
        A[j, i] = w
    end
    
    return A, node_list
end

"""
    export_weighted_graph_to_json(G::WeightedGraph, filepath::String)

Export weighted graph to JSON file.
"""
function export_weighted_graph_to_json(G::WeightedGraph, filepath::String)
    edge_list = [[u, v, w] for ((u, v), w) in G.edges]
    
    data = Dict(
        "nodes" => collect(G.nodes),
        "edges" => edge_list,
        "num_nodes" => num_nodes(G),
        "num_edges" => num_edges(G),
        "total_weight" => sum(values(G.edges))
    )
    
    open(filepath, "w") do f
        JSON.print(f, data, 2)
    end
end

