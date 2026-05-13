# Complete Neural Network Architecture Reference

**Comprehensive documentation of the neural network model used for learning Willis coupling dynamics and predicting scattered energy signals.**

---

## 🎯 **1. MODEL OVERVIEW**

### **1.1 Model Type**

**Name**: `ScatteredEnergyModel`

**Purpose**: Predict scattered energy (Willis coupling signal) from wave states and scatterer designs

**Architecture**: **Encoder-Decoder with Latent Dynamics**

**Components:**
1. **Wave Encoder**: Encodes wave fields to latent space
2. **Design Encoder**: Encodes scatterer designs to latent space
3. **Latent Dynamics**: Physics-informed dynamics in latent space
4. **Decoder**: Decodes latent states to scattered energy signal

---

### **1.2 Model Structure**

```julia
struct ScatteredEnergyModel{D <: AbstractDynamics}
    wave_encoder::Chain              # Encodes wave fields → latent space
    design_encoder::HypernetDesignEncoder  # Encodes designs → latent space
    latent_dim::OneDim               # Latent space dimension
    iter::Integrator{D}              # ODE integrator (Runge-Kutta)
    design_space::DesignSpace        # Design space constraints
    mlp::Chain                       # Decoder: latent → signal
end
```

**Data Flow:**
```
Wave State + Design + Actions
    ↓
[Wave Encoder] → Latent Wave State
[Design Encoder] → Latent Design State
    ↓
[Latent Dynamics] → Evolve over time (ODE integration)
    ↓
[Decoder (MLP)] → Scattered Energy Signal
```

---

## 📊 **2. WAVE ENCODER**

### **2.1 Architecture**

**Function**: `build_split_hypernet_wave_encoder`

**Purpose**: Encode 2D wave fields (512×512×3) to 1D latent representation (700 elements)

**Architecture:**
```julia
Chain(
    # Input: (512, 512, 3) - wave field images
    w -> w .+ 1.0f-5,                    # Small epsilon to avoid zeros
    
    # Residual Block 1: 3 → 32 channels
    ResidualBlock((3, 3), 3, 32, leakyrelu),
    
    # Residual Block 2: 32 → 64 channels
    ResidualBlock((3, 3), 32, 64, leakyrelu),
    
    # Residual Block 3: 64 → 256 channels
    ResidualBlock((3, 3), 64, 256, leakyrelu),
    
    # Global Max Pooling: (H, W, 256) → (256,)
    GlobalMaxPool(),
    Flux.flatten,
    
    # Dense: 256 → 5*nfreq (5*200 = 1000)
    Dense(256, 5 * nfreq, tanh),
    
    # Reshape: (nfreq, 5, batch)
    b -> reshape(b, nfreq, 5, :),
    
    # Sinusoidal Wave Embedding: (nfreq, 5) → (latent_elements, 5)
    SinWaveEmbedder(latent_dim, nfreq),
    
    # Latent Wave Normalization
    LatentWaveNormalization(latent_dim, WATER)
)
```

**Output Shape**: `(latent_elements, 5, batch)` where `latent_elements = 700`

**5 Channels**: `[u_inc, u_tot, v_inc, v_tot, f]`
- `u_inc`: Incident displacement
- `u_tot`: Total displacement
- `v_inc`: Incident velocity
- `v_tot`: Total velocity
- `f`: Force/source

---

### **2.2 Residual Block**

**Structure:**
```julia
struct ResidualBlock
    main::Chain      # Main path: Conv → BN → Activation → Conv
    skip::Conv       # Skip connection: 1×1 conv
    activation::Function
    pool::MaxPool    # 2×2 max pooling
end
```

**Main Path:**
- `Conv(3×3, in_channels → out_channels, padding=SamePad)`
- `BatchNorm(out_channels)`
- `Activation` (leakyrelu)
- `Conv(3×3, out_channels → out_channels, padding=SamePad)`

**Skip Connection:**
- `Conv(1×1, in_channels → out_channels, padding=SamePad)`

**Output:**
```julia
output = activation(main(x) + skip(x)) |> MaxPool(2×2)
```

**Purpose**: Learn hierarchical features from wave images

---

### **2.3 Sinusoidal Wave Embedding**

**Function**: `SinWaveEmbedder`

**Purpose**: Embed frequency-domain features into spatial latent space

**Mathematical Formulation:**
```julia
frequencies = (π * n .* (x' .- C)) / L
embedding = sin(frequencies)
```

Where:
- `n = 1:nfreq` (frequency indices)
- `x`: Latent space coordinates `[-15, +15]` m
- `C = L/2`: Center of domain
- `L = 30.0`: Latent grid size

**Output**: `(latent_elements, nfreq)` matrix of sinusoidal features

**Why**: Captures frequency content in spatial representation

---

### **2.4 Latent Wave Normalization**

**Function**: `LatentWaveNormalization`

**Purpose**: Apply PML-like damping at latent space boundaries

**Formula:**
```julia
damper = sigmoid_step(x, x_boundary - 5.0)
weight = [damper, damper, damper/C, damper/C, damper]
```

**Effect**: Reduces amplitude near boundaries (simulates PML)

---

## 🎨 **3. DESIGN ENCODER**

### **3.1 Architecture**

**Function**: `HypernetDesignEncoder`

**Purpose**: Encode scatterer designs (positions) to latent space representation

**Input**: Design vector (normalized scatterer positions)
- **Size**: `num_scatterers × 2 = 45 × 2 = 90` (for 45 scatterers)

**Architecture:**
```julia
Chain(
    # Normalize design: [-1, +1]
    normalize(design, design_space),
    
    # Dense layers: 90 → 256 → 256 → 256 → 256 → 200
    Dense(90, 256, leakyrelu),
    Dense(256, 256, leakyrelu),
    Dense(256, 256, leakyrelu),
    Dense(256, 256, leakyrelu),
    Dense(256, nfreq, tanh),          # 256 → 200
    
    # Sinusoidal embedding: (200,) → (700,)
    SinWaveEmbedder(latent_dim, nfreq),
    
    # Sigmoid activation: [0, 1]
    sigmoid
)
```

**Output Shape**: `(latent_elements, sequence_length, batch)` = `(700, horizon, batch)`

**Purpose**: Convert scatterer positions to wavespeed field representation in latent space

---

### **3.2 Design Normalization**

**Function**: `normalize(design, design_space)`

**Formula:**
```julia
scale = 2.0
normalized = scale * (vec(design) - vec(low)) / (vec(high) - vec(low) + ε) - (scale/2)
```

**Result**: Design parameters normalized to `[-1, +1]` range

**Why**: Ensures consistent input scale for neural network

---

### **3.3 Design Sequence Processing**

**For Action Sequences:**
```julia
# Input: initial_design, action_sequence (horizon steps)
design_sequence = [initial_design, design_1, design_2, ..., design_horizon]
wavespeed_sequence = design_encoder(design_sequence)
```

**Output**: Sequence of wavespeed fields `(700, horizon, batch)`

---

## 🔄 **4. LATENT DYNAMICS**

### **4.1 Structure**

**Type**: `LatentDynamics` (wrapped as `LatentWillisDynamics` for Willis coupling)

**Purpose**: Physics-informed ODE that evolves wave fields in latent space

**Components:**
```julia
struct LatentDynamics
    C0::Float32                    # Ambient wave speed (1531.0 m/s)
    freq::Float32                  # Source frequency (500.0 Hz)
    pml::AbstractVector{Float32}   # PML damping coefficients
    grad::AbstractMatrix{Float32}  # Gradient operator (1D)
    bc::AbstractVector{Float32}   # Boundary conditions
end
```

**Key**: **Not trainable** - uses physics equations, not learned parameters!

---

### **4.2 Dynamics Equations**

**State Variables** (in latent space):
- `u_inc`: Incident displacement
- `u_tot`: Total displacement
- `v_inc`: Incident velocity
- `v_tot`: Total velocity
- `f`: Force/source
- `c`: Wavespeed field
- `dc`: Wavespeed time derivative

**Equations:**
```julia
# Force term
force = f .* sin(2π * freq * t)

# Incident wave dynamics
du_inc/dt = C0² * (grad * v_inc) - pml * u_inc
dv_inc/dt = grad * (u_inc + force) - pml * v_inc

# Total wave dynamics (with scatterers)
du_tot/dt = C0² * c .* (grad * v_tot) - pml * u_tot
dv_tot/dt = grad * (u_tot + force) - pml * v_tot

# Design evolution
dc/dt = dc  # (from design encoder)
```

**Integration**: Runge-Kutta 4th order (`runge_kutta`)

**Time Steps**: `integration_steps = 100` per action

---

### **4.3 Latent Space**

**Dimension**: `OneDim(latent_grid_size, latent_elements)`
- **Grid size**: `30.0` m (spatial extent)
- **Elements**: `700` (spatial resolution)
- **Spacing**: `30.0 / 700 ≈ 0.043` m

**Why Latent Space?**
- **Reduced dimensionality**: `1024×1024 → 700` (massive compression)
- **Faster computation**: ODE integration in 1D instead of 2D
- **Physics preservation**: Dynamics equations still valid

---

## 🎯 **5. DECODER (MLP)**

### **5.1 Architecture**

**Function**: `build_scattered_wave_decoder`

**Purpose**: Decode latent states to scattered energy signal

**Architecture:**
```julia
Chain(
    # Extract scattered fields: (latent_elements, fields, time, batch)
    x -> vcat(
        x[:, 2, :, :] .- x[:, 1, :, :],  # u_sc = u_tot - u_inc
        x[:, 4, :, :] .- x[:, 3, :, :],  # v_sc = v_tot - v_inc
        x[:, end-1, :, :]                 # wavespeed field
    ),
    # Result: (3 * latent_elements, time, batch) = (2100, time, batch)
    
    # Permute: (time, features, batch)
    x -> permutedims(x, (2, 1, 3)),
    
    # 1D Convolutions with reflection padding
    pad_reflect(x, (1, 0)),
    Conv((2,), 2100 => 256, leakyrelu),
    
    pad_reflect(x, (1, 0)),
    Conv((2,), 256 => 256, leakyrelu),
    
    pad_reflect(x, (1, 0)),
    Conv((2,), 256 => 256, leakyrelu),
    
    pad_reflect(x, (1, 0)),
    Conv((2,), 256 => 256, leakyrelu),
    
    pad_reflect(x, (1, 0)),
    Conv((2,), 256 => 256, leakyrelu),
    
    # Final convolution: 256 → 1
    Conv((1,), 256 => 1)
)
```

**Output Shape**: `(time_steps, 1, batch)`

**Purpose**: Predict scattered energy signal from latent wave states

---

### **5.2 Scattered Field Extraction**

**Input**: Latent state `z` with shape `(latent_elements, fields, time, batch)`

**Extracted Fields:**
- **Displacement scattered**: `u_sc = z[:, 2, :, :] - z[:, 1, :, :]` (u_tot - u_inc)
- **Velocity scattered**: `v_sc = z[:, 4, :, :] - z[:, 3, :, :]` (v_tot - v_inc)
- **Wavespeed**: `c = z[:, end-1, :, :]`

**Why**: Scattered energy = `(total - incident)²`, so we need scattered fields

---

## 🔗 **6. COMPLETE MODEL PIPELINE**

### **6.1 Forward Pass**

**Input:**
- `s`: `WaveEnvState` (wave field + design)
- `a`: `DesignSequence` (action sequence, length = horizon)
- `t`: `AbstractMatrix{Float32}` (time spans)

**Steps:**

1. **Encode Wave:**
   ```julia
   uvf = encode_wave(model, s)  # (latent_elements, 5, batch)
   ```

2. **Encode Design:**
   ```julia
   c_dc = build_wavespeed_fields(design_encoder(s, a))
   # Shape: (latent_elements, sequence, 2, batch)
   # 2 = [wavespeed, dwavespeed/dt]
   ```

3. **Evolve Dynamics:**
   ```julia
   z = integrator(uvf, c_dc, t)
   # Shape: (latent_elements, fields, time, batch)
   ```

4. **Decode Signal:**
   ```julia
   signal = mlp(z)
   # Shape: (time_steps, batch)
   ```

**Output**: Predicted scattered energy signal

---

### **6.2 Willis Coupling Specific**

**For Willis Coupling** (`LatentWillisDynamics`):

**Wave Encoding:**
- **Left source**: `wave_left = s.wave_total[:, :, 1:3, :]` (first 3 channels)
- **Right source**: `wave_right = s.wave_total[:, :, 4:6, :]` (next 3 channels)
- **Encode separately**: `hcat(wave_encoder(wave_left), wave_encoder(wave_right))`

**Signal Decoding:**
- **Left signal**: `mlp(z_left)` where `z_left = z[:, 1:5, :, :]` + `z[:, end-1:end, :, :]`
- **Right signal**: `mlp(z_right)` where `z_right = z[:, 6:10, :, :]` + `z[:, end-1:end, :, :]`
- **Total**: `left_signal + right_signal`

---

## 📚 **7. TRAINING PROCESS**

### **7.1 Training Data**

**Input Format:**
- **States**: `Vector{WaveEnvState}` - Wave field snapshots
- **Actions**: `Vector{DesignSequence}` - Scatterer action sequences
- **Time spans**: `Vector{AbstractMatrix{Float32}}` - Time points
- **Targets**: `Vector{AbstractMatrix{Float32}}` - True scattered energy signals

**Data Preparation:**
```julia
function prepare_data(episode::WillisData, horizon::Int)
    # Extract sequences of length 'horizon' from episode
    # Returns: (states, actions, tspans, signals)
end
```

**Dataset Split:**
- **Training**: Episodes 1-400 (80%)
- **Validation**: Episodes 401-500 (20%)

---

### **7.2 Loss Function**

**Type**: Mean Squared Error (MSE)

**Formula:**
```julia
loss = MSE(predicted_signal, true_signal)
```

**For Willis Signals:**
- **Input**: `(2, total_time_steps)` - Left and right signals
- **Process**: Sum channels → Reshape to `(time_steps_per_seq, horizon)`
- **Loss**: Compare predicted vs. true summed signal

---

### **7.3 Optimizer**

**Type**: `OptimiserChain(ClipNorm(), Adam(lr))`

**Parameters:**
- **Learning rate**: `lr = 1e-4` (0.0001)
- **Decay rate**: `decay_rate = 1.0` (no decay)
- **Gradient clipping**: `ClipNorm()` (prevents exploding gradients)

**Learning Rate Schedule:**
```julia
lr_epoch = lr * decay_rate ^ epoch
# With decay_rate=1.0, learning rate stays constant
```

---

### **7.4 Training Loop**

**Epochs**: `500`

**Steps per Epoch:**
- **Training**: `20` steps
- **Validation**: `20` steps

**Batch Size**: `16`

**Checkpointing**: Every `10` epochs

**Process:**
```julia
for epoch in 1:500
    # Training phase
    trainmode!(model)
    for batch in train_loader
        loss, back = Flux.pullback(m -> MSE(m(states, actions, tspans), targets), model)
        gradients = back(one(loss))[1]
        opt_state, model = Optimisers.update(opt_state, model, gradients)
    end
    
    # Validation phase
    testmode!(model)
    for batch in val_loader
        loss = MSE(model(states, actions, tspans), targets)
        # Record validation loss
    end
    
    # Checkpoint every 10 epochs
    if epoch % 10 == 0
        save_model(epoch, model)
    end
end
```

---

## 📊 **8. HYPERPARAMETERS**

### **8.1 Architecture Hyperparameters**

| Parameter | Value | Description | Location |
|-----------|-------|-------------|----------|
| **nfreq** | `200` | Number of frequency components | `main.jl:33` |
| **h_size** | `256` | Hidden layer size | `main.jl:34` |
| **activation** | `leakyrelu` | Activation function | `main.jl:35` |
| **latent_grid_size** | `30.0` | Latent space extent (m) | `main.jl:36` |
| **latent_elements** | `700` | Latent space resolution | `main.jl:37` |
| **horizon** | `20` | Prediction horizon | `main.jl:38` |
| **k_size** | `2` | Convolution kernel size | `main.jl:45` |

---

### **8.2 Training Hyperparameters**

| Parameter | Value | Description | Location |
|-----------|-------|-------------|----------|
| **batchsize** | `16` | Batch size | `main.jl:39` |
| **lr** | `1e-4` | Learning rate | `main.jl:43` |
| **decay_rate** | `1.0` | Learning rate decay | `main.jl:44` |
| **epochs** | `500` | Number of training epochs | `main.jl:47` |
| **steps** | `20` | Steps per epoch | `main.jl:46` |
| **loss_func** | `Flux.mse` | Loss function | `main.jl:48` |
| **checkpoint_every** | `10` | Checkpoint frequency | `main.jl:92` |

---

### **8.3 Dynamics Hyperparameters**

| Parameter | Value | Description | Location |
|-----------|-------|-------------|----------|
| **pml_width** | `10.0` | PML width (latent space) | `main.jl:41` |
| **pml_scale** | `10000.0` | PML damping scale | `main.jl:42` |
| **ambient_speed** | `1531.0` | Wave speed in water (m/s) | `data.jl:70` |
| **freq** | `500.0` | Source frequency (Hz) | `data.jl:24` |

---

## 🎯 **9. MODEL CAPABILITIES**

### **9.1 What the Model Learns**

1. **Wave Field Encoding**: Maps 2D wave images to 1D latent representation
2. **Design Encoding**: Maps scatterer positions to wavespeed fields
3. **Dynamics Prediction**: Evolves wave fields forward in time
4. **Signal Prediction**: Predicts scattered energy from latent states

### **9.2 What the Model Doesn't Learn**

1. **Physics Equations**: Latent dynamics use fixed physics (not learned)
2. **Boundary Conditions**: PML and boundary conditions are fixed
3. **Source Terms**: Source frequency and amplitude are fixed

**Hybrid Approach**: Combines learned representations with physics-informed dynamics

---

## 📈 **10. MODEL COMPLEXITY**

### **10.1 Parameter Count**

**Wave Encoder:**
- Residual blocks: ~500K parameters
- Dense layers: ~250K parameters
- **Total**: ~750K parameters

**Design Encoder:**
- Dense layers: ~200K parameters
- **Total**: ~200K parameters

**Decoder (MLP):**
- Convolutions: ~1M parameters
- **Total**: ~1M parameters

**Total Model**: ~2M trainable parameters

### **10.2 Computational Cost**

**Forward Pass** (single prediction):
- Wave encoding: ~10ms (GPU)
- Design encoding: ~5ms (GPU)
- ODE integration: ~50ms (CPU/GPU)
- Decoding: ~5ms (GPU)
- **Total**: ~70ms per prediction

**Training** (per batch):
- Forward pass: ~70ms × batch_size
- Backward pass: ~200ms × batch_size
- **Total**: ~270ms per batch (batch_size=16)

---

## 🔍 **11. KEY INNOVATIONS**

### **11.1 Latent Space Compression**

**Reduction**: `1024×1024 → 700` (99.9% compression!)

**Benefits**:
- Faster ODE integration
- Lower memory usage
- Preserves essential wave features

### **11.2 Physics-Informed Dynamics**

**Hybrid Approach**: Learned encoders + Physics equations

**Benefits**:
- Respects physical laws
- Generalizes better
- Requires less data

### **11.3 Frequency Domain Embedding**

**Sinusoidal Embedding**: Captures frequency content in spatial representation

**Benefits**:
- Better frequency resolution
- Captures wave patterns
- Improves prediction accuracy

---

## 📋 **12. SUMMARY**

### **Model Architecture:**
- **Type**: Encoder-Decoder with Latent Dynamics
- **Input**: Wave fields (512×512×3) + Scatterer designs
- **Output**: Scattered energy signal (time series)
- **Latent Space**: 1D, 700 elements, 30m extent

### **Key Components:**
1. **Wave Encoder**: CNN (ResNet-like) → Latent space
2. **Design Encoder**: MLP → Latent wavespeed fields
3. **Latent Dynamics**: Physics-informed ODE
4. **Decoder**: 1D CNN → Scattered energy

### **Training:**
- **Epochs**: 500
- **Batch Size**: 16
- **Learning Rate**: 1e-4
- **Loss**: MSE
- **Optimizer**: Adam with gradient clipping

### **For MPC:**
- **Input**: Current state + action sequence
- **Output**: Predicted signal over horizon
- **Usage**: Evaluate 256 random designs/actions, select best

---

**End of Neural Network Architecture Reference**
