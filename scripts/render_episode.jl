using ReinforcementLearning
using Flux
using BSON
using FileIO
using Waves
include("plot.jl")
include("willis.jl")  # Include WillisEnv definition for BSON deserialization

# Use local scratch/data directory
const STORAGE_PATH = get(ENV, "WAVES_DATA_PATH", joinpath(@__DIR__, "..", "scratch", "data"))

# Parse command line arguments
# Usage: julia render_episode.jl <episode_file_path> [output_path]
#   OR:  julia render_episode.jl <dataset_name> <episode_number> [output_path]  (legacy format)

if length(ARGS) < 1
    error("Usage: julia render_episode.jl <episode_file_path> [output_path]\n" *
          "   OR: julia render_episode.jl <dataset_name> <episode_number> [output_path]")
end

episode_path = nothing
dataset_name = nothing
episode_number = nothing
output_path = nothing

# Check if first argument is a file path (contains '/' or ends with '.bson')
if occursin("/", ARGS[1]) || endswith(ARGS[1], ".bson")
    # Direct file path mode
    episode_path = ARGS[1]
    
    # Normalize the path
    if !isabspath(episode_path)
        # If relative path, try relative to current directory first
        if isfile(episode_path)
            episode_path = abspath(episode_path)
        elseif isfile(joinpath(pwd(), episode_path))
            episode_path = abspath(joinpath(pwd(), episode_path))
        else
            # Check if path already contains storage path to avoid duplication
            normalized_storage = normpath(STORAGE_PATH)
            normalized_input = normpath(episode_path)
            
            if startswith(normalized_input, normalized_storage)
                # Path already contains storage path, just make it absolute
                episode_path = abspath(normalized_input)
            elseif startswith(normalized_input, "scratch/data") || startswith(normalized_input, "scratch/")
                # Path starts with scratch/, make absolute from current working directory
                episode_path = abspath(normalized_input)
            else
                # Try joining with STORAGE_PATH
                episode_path = joinpath(STORAGE_PATH, episode_path)
                if !isfile(episode_path)
                    # If still not found, try making it absolute from current directory
                    episode_path = abspath(normalized_input)
                end
            end
        end
    end
    
    # Add .bson extension if missing
    # Check if it's a directory or a file without .bson extension
    original_path = episode_path
    if isdir(episode_path)
        # If it's a directory, look for episode.bson inside
        episode_path = joinpath(episode_path, "episode.bson")
    elseif !endswith(episode_path, ".bson")
        # If it doesn't end with .bson, check if it exists as-is
        if isfile(episode_path)
            # File exists without .bson extension, use it as-is
            # (might be a different file type or already correct)
        else
            # File doesn't exist, check if it's a directory or try adding .bson
            # First check if adding episode.bson to the path makes sense (if it looks like a directory)
            potential_dir_path = joinpath(episode_path, "episode.bson")
            if isdir(episode_path) || (isfile(potential_dir_path))
                # It's a directory or episode.bson exists inside
                episode_path = potential_dir_path
            else
                # Try adding .bson extension directly
                potential_path = episode_path * ".bson"
                if isfile(potential_path)
                    episode_path = potential_path
                else
                    # Assume it should be episode.bson inside the directory
                    episode_path = potential_dir_path
                end
            end
        end
    end
    
    # Auto-detect dataset name from path
    # Extract dataset name from path (e.g., .../willis_actions=.../willis_mpc_episode.bson)
    path_parts = split(episode_path, "/")
    local dataset_dir = nothing
    for (i, part) in enumerate(path_parts)
        if occursin("willis_actions=", part) || occursin("actions=", part)
            dataset_dir = join(path_parts[1:i], "/")
            break
        end
    end
    
    # If dataset directory not found, use parent directory
    if dataset_dir === nothing
        dataset_dir = dirname(episode_path)
    end
    
    # Extract just the dataset folder name (last component)
    dataset_name = basename(dataset_dir)
    
    # Output path
    if length(ARGS) >= 2
        output_path = ARGS[2]
    else
        # Default: same directory as episode file, with _video.mp4 suffix
        episode_dir = dirname(episode_path)
        episode_file = basename(episode_path)
        output_name = replace(episode_file, ".bson" => "_video.mp4")
        output_path = joinpath(episode_dir, output_name)
    end
else
    # Legacy mode: dataset_name episode_number
    dataset_name = ARGS[1]
    episode_number = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
    output_path = length(ARGS) >= 3 ? ARGS[3] : joinpath(STORAGE_PATH, dataset_name, "episodes", "episode$(episode_number)_video.mp4")
    
    # Construct episode path
    episode_path = joinpath(STORAGE_PATH, dataset_name, "episodes", "episode$episode_number", "episode.bson")
end

println("Loading environment and episode data...")
println("Episode file: $episode_path")
if dataset_name !== nothing
    println("Dataset: $dataset_name")
end
if episode_number !== nothing
    println("Episode number: $episode_number")
end
println("Output: $output_path")

# Check if episode file exists
if !isfile(episode_path)
    # Provide helpful error message with suggestions
    episode_dir = dirname(episode_path)
    local error_msg = "Episode file not found: $episode_path\n\n"
    
    if isdir(episode_dir)
        # List files in the directory
        files = readdir(episode_dir)
        bson_files = filter(f -> endswith(f, ".bson"), files)
        if !isempty(bson_files)
            error_msg *= "Found .bson files in directory:\n"
            for f in bson_files
                error_msg *= "  - $(joinpath(episode_dir, f))\n"
            end
        else
            error_msg *= "Directory exists but contains no .bson files.\n"
            error_msg *= "Files in directory: $(join(files, ", "))\n"
        end
    else
        error_msg *= "Directory does not exist: $episode_dir\n"
        # Check parent directory (episodes/)
        parent_dir = dirname(episode_dir)
        if isdir(parent_dir)
            try
                subdirs = readdir(parent_dir)
                episode_dirs = filter(d -> startswith(d, "episode") && isdir(joinpath(parent_dir, d)), subdirs)
                if !isempty(episode_dirs)
                    error_msg *= "\nAvailable episode directories in $parent_dir:\n"
                    # Sort episode directories numerically
                    sorted_episodes = sort(episode_dirs, by = d -> try parse(Int, replace(d, "episode" => "")) catch; 999999 end)
                    for d in sorted_episodes
                        error_msg *= "  - $d\n"
                    end
                    error_msg *= "\nTry using one of these episode directories.\n"
                else
                    error_msg *= "\nSubdirectories in parent ($parent_dir):\n"
                    for d in subdirs
                        if isdir(joinpath(parent_dir, d))
                            error_msg *= "  - $d\n"
                        end
                    end
                end
            catch e
                error_msg *= "\nCould not read parent directory: $e\n"
            end
        else
            error_msg *= "\nParent directory also does not exist: $parent_dir\n"
            # Check grandparent directory (dataset root)
            grandparent_dir = dirname(parent_dir)
            if isdir(grandparent_dir)
                try
                    error_msg *= "\nChecking dataset root directory: $grandparent_dir\n"
                    root_contents = readdir(grandparent_dir)
                    if "episodes" in root_contents
                        error_msg *= "Found 'episodes' directory.\n"
                    else
                        error_msg *= "Contents: $(join(root_contents, ", "))\n"
                    end
                catch e
                    error_msg *= "\nCould not read root directory: $e\n"
                end
            else
                error_msg *= "\nDataset root directory does not exist: $grandparent_dir\n"
                # Check what datasets are available in STORAGE_PATH
                if isdir(STORAGE_PATH)
                    try
                        available_datasets = readdir(STORAGE_PATH)
                        willis_datasets = filter(d -> occursin("willis", lowercase(d)) && isdir(joinpath(STORAGE_PATH, d)), available_datasets)
                        if !isempty(willis_datasets)
                            error_msg *= "\nAvailable Willis datasets in $STORAGE_PATH:\n"
                            for d in sort(willis_datasets)
                                error_msg *= "  - $d\n"
                            end
                            error_msg *= "\nTry using one of these dataset names.\n"
                        else
                            error_msg *= "\nAvailable datasets in $STORAGE_PATH:\n"
                            for d in sort(available_datasets)
                                if isdir(joinpath(STORAGE_PATH, d))
                                    error_msg *= "  - $d\n"
                                end
                            end
                        end
                    catch e
                        error_msg *= "\nCould not read storage directory: $e\n"
                    end
                else
                    error_msg *= "\nStorage path does not exist: $STORAGE_PATH\n"
                end
            end
        end
    end
    
    error(error_msg)
end

# Find environment file - try multiple locations
# env.bson is typically in the episodes/ directory at the dataset root level
episode_dir = dirname(episode_path)  # e.g., .../episodes/episode1
episodes_dir = dirname(episode_dir)  # e.g., .../episodes
dataset_root = dirname(episodes_dir) # e.g., .../willis_actions=...

possible_env_paths = [
    joinpath(episodes_dir, "env.bson"),                    # episodes/env.bson (most common)
    joinpath(episode_dir, "env.bson"),                     # episode1/env.bson (same dir as episode)
    joinpath(dataset_root, "env.bson"),                    # dataset_root/env.bson
]

# Add standard location if dataset_name is available
if dataset_name !== nothing
    standard_path = joinpath(STORAGE_PATH, dataset_name, "episodes", "env.bson")
    if !(standard_path in possible_env_paths)
        push!(possible_env_paths, standard_path)
    end
end

# Initialize env_path variable
# Initialize env_path (avoid global variable conflict)
let env_path_found = nothing
    for path in possible_env_paths
        if isfile(path)
            env_path_found = path
            break
        end
    end
    global env_path = env_path_found
end

if env_path === nothing
    # Provide helpful error message showing what files exist
    local error_msg = "Environment file not found. Tried:\n" * join(["  - $p\n" for p in possible_env_paths])
    
    # Check what files actually exist in the episodes directory
    if isdir(episodes_dir)
        try
            files_in_episodes = readdir(episodes_dir)
            bson_files = filter(f -> endswith(f, ".bson"), files_in_episodes)
            if !isempty(bson_files)
                error_msg *= "\nFound .bson files in episodes directory ($episodes_dir):\n"
                for f in bson_files
                    error_msg *= "  - $f\n"
                end
            else
                error_msg *= "\nEpisodes directory exists but contains no .bson files.\n"
                error_msg *= "Contents: $(join(files_in_episodes, ", "))\n"
            end
        catch e
            error_msg *= "\nCould not read episodes directory: $e\n"
        end
    end
    
    error(error_msg)
end

println("Loading environment from: $env_path")
env_data = BSON.load(env_path)
# Use GPU if available; fall back to CPU (e.g. when CUDA fails with error 999 on some nodes)
env = env_data[:env]  # default CPU
use_gpu = false
try
    global env = env_data[:env] |> gpu
    global use_gpu = true
    println("Using GPU for rendering.")
catch e
    global env = env_data[:env]  # keep CPU on failure
    println("CUDA unavailable or failed ($(sprint(showerror, e))). Rendering on CPU (slower).")
end

# Detect if this is a Willis dataset and load appropriate data type
# Check both dataset name and episode file path for "willis"
is_willis = (dataset_name !== nothing && occursin("willis", lowercase(dataset_name))) || 
            occursin("willis", lowercase(episode_path))
if is_willis
    episode = WillisData(; path = episode_path)
else
    episode = EpisodeData(; path = episode_path)
end

println("Episode loaded: $(length(episode)) steps")
println("Rendering video...")

# Create a policy that replays the episode actions
mutable struct EpisodeReplayPolicy <: AbstractPolicy
    actions::Vector{<:AbstractDesign}
    current_step::Int
    use_gpu::Bool
end

EpisodeReplayPolicy(actions::Vector; use_gpu::Bool = false) = EpisodeReplayPolicy(actions, 1, use_gpu)

# Policy function that works with both WaveEnv and WillisEnv (GPU or CPU)
function (policy::EpisodeReplayPolicy)(env::AbstractEnv)
    if policy.current_step <= length(policy.actions)
        action = policy.actions[policy.current_step]
        policy.current_step += 1
        return policy.use_gpu ? gpu(action) : action
    else
        # Return zero action if we've exhausted all actions
        return zero(rand(action_space(env)))
    end
end

# Create replay policy (same device as env)
replay_policy = EpisodeReplayPolicy(episode.actions; use_gpu = use_gpu)

# Reset environment and policy for replay
reset!(env)
replay_policy.current_step = 1

# Calculate video duration based on episode time span and number of actions
total_time = sum([tspan[end] - tspan[1] for tspan in episode.tspans])
num_actions = length(episode)

# Calculate video duration to ensure all actions are visible
# Use a reasonable time per action (0.08 seconds per action = ~2 frames per action at 24fps)
# This ensures each action gets enough frames to be visible
time_per_action = 0.08f0  # 80ms per action = ~1.9 frames per action at 24fps
min_video_duration = num_actions * time_per_action

# For very short simulations, use the calculated duration
# For longer simulations, use a speedup factor
if total_time > 1.0f0
    # Long simulation: use speedup
    speedup_factor = 0.1f0
    video_seconds = max(total_time * speedup_factor, min_video_duration)
else
    # Short simulation: use time-based duration to show all actions
    video_seconds = min_video_duration
end

# Ensure minimum video duration of 2 seconds for watchability
video_seconds = max(video_seconds, 2.0f0)

println("Total simulation time: $(total_time) s")
println("Number of actions: $(num_actions)")
println("Video duration: $(video_seconds) s ($(round(video_seconds / num_actions * 1000, digits=1)) ms per action)")

@time render!(
    replay_policy, 
    env, 
    path = output_path,
    seconds = video_seconds,
    minimum_value = -0.5f0,
    maximum_value = 0.5f0
)

println("Video saved to: $output_path")


