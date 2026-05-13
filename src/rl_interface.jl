# Minimal RL Interface - Replacement for ReinforcementLearning.jl
# This provides only the types and functions actually used in the codebase

export AbstractEnv, AbstractPolicy
export RLBase

# Abstract types used by WaveEnv and RandomDesignPolicy
abstract type AbstractEnv end
abstract type AbstractPolicy end

# RLBase module - provides interface functions
# These are implemented in env.jl for specific environment types
module RLBase
    export is_terminated, reset!, state, state_space, action_space, reward
    
    # These functions should be implemented for each AbstractEnv subtype
    # See src/env.jl for WaveEnv implementations
    function is_terminated(env::AbstractEnv)
        error("is_terminated not implemented for $(typeof(env))")
    end
    
    function reset!(env::AbstractEnv)
        error("reset! not implemented for $(typeof(env))")
    end
    
    function state(env::AbstractEnv)
        error("state not implemented for $(typeof(env))")
    end
    
    function state_space(env::AbstractEnv)
        error("state_space not implemented for $(typeof(env))")
    end
    
    function action_space(env::AbstractEnv)
        error("action_space not implemented for $(typeof(env))")
    end
    
    function reward(env::AbstractEnv)
        error("reward not implemented for $(typeof(env))")
    end
end

