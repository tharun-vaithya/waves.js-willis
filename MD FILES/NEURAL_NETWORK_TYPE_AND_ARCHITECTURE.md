# Neural Network Type and Architecture

**Complete specification of the neural network model used for Willis coupling prediction.**

---

## 🎯 **1. MODEL TYPE**

### **1.1 Primary Architecture**

**Model Name**: `ScatteredEnergyModel`

**Architecture Type**: **Encoder-Decoder with Latent Dynamics**

**Classification**: 
- **Hybrid Neural Network** (Learned + Physics-Informed)
- **Encoder-Decoder Architecture**
- **Physics-Informed Neural Network (PINN)** variant

**Framework**: Flux.jl (Julia's deep learning framework)

---

## 📊 **2. ARCHITECTURE COMPONENTS**

### **2.1 Overall Structure**

```
┌─────────────────────────────────────────────────────────┐
│              SCATTERED ENERGY MODEL                      │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Input: Wave State + Design + Actions                  │
│         ↓                                               │
│  ┌─────────────────┐  ┌──────────────────┐            │
│  │ Wave Encoder    │  │ Design Encoder   │            │
│  │ (CNN)           │  │ (MLP)            │            │
│  └────────┬────────┘  └────────┬─────────┘            │
│           │                     │                      │
│           └──────────┬──────────┘                      │
│                     ↓                                  │
│           ┌──────────────────────┐                     │
│           │ Latent Dynamics      │                     │
│           │ (Physics-Informed)  │                     │
│           │ (ODE Integration)    │                     │
│           └──────────┬───────────┘                     │
│                     ↓                                  │
│           ┌──────────────────────┐                     │
│           │ Decoder (1D CNN)     │                     │
│           └──────────┬───────────┘                     │
│                     ↓                                  │
│           Output: Scattered Energy Signal              │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 🧠 **3. COMPONENT 1: WAVE ENCODER**

### **3.1 Type**

**Architecture**: **Convolutional Neural Network (CNN)** with **Residual Blocks**

**Style**: **ResNet-like** (Residual connections)

**Input**: 2D wave field images `(512, 512, 3)`

**Output**: 1D latent representation `(700, 5)`

### **3.2 Detailed Architecture**

```julia
Chain(
    # Input preprocessing
    w -> w .+ 1.0f-5,                    # Small epsilon
    
    # Residual Block 1: 3 → 32 channels
    ResidualBlock((3, 3), 3, 32, leakyrelu),
    # Structure:
    #   Main: Conv(3×3) → BatchNorm → LeakyReLU → Conv(3×3)
    #   Skip: Conv(1×1)
    #   Output: activation(main + skip) → MaxPool(2×2)
    
    # Residual Block 2: 32 → 64 channels
    ResidualBlock((3, 3), 32, 64, leakyrelu),
    
    # Residual Block 3: 64 → 256 channels
    ResidualBlock((3, 3), 64, 256, leakyrelu),
    
    # Global pooling: (H, W, 256) → (256,)
    GlobalMaxPool(),
    Flux.flatten,
    
    # Dense layer: 256 → 1000
    Dense(256, 5 * nfreq, tanh),  # nfreq = 200 → 1000
    
    # Reshape: (200, 5, batch)
    b -> reshape(b, nfreq, 5, :),
    
    # Frequency embedding: (200, 5) → (700, 5)
    SinWaveEmbedder(latent_dim, nfreq),
    
    # Normalization
    LatentWaveNormalization(latent_dim, WATER)
)
```

### **3.3 Residual Block Structure**

**Type**: **Residual Block** (ResNet-style)

**Components**:
```julia
struct ResidualBlock
    main::Chain      # Main path: Conv → BN → Activation → Conv
    skip::Conv       # Skip connection: 1×1 conv
    activation::Function  # LeakyReLU
    pool::MaxPool    # 2×2 max pooling
end
```

**Forward Pass**:
```julia
output = activation(main(x) + skip(x)) |> MaxPool(2×2)
```

**Purpose**: Learn hierarchical features from wave images with skip connections

---

## 🎨 **4. COMPONENT 2: DESIGN ENCODER**

### **4.1 Type**

**Architecture**: **Multi-Layer Perceptron (MLP)**

**Input**: Design vector (scatterer positions) `(90,)` for 45 scatterers

**Output**: Latent wavespeed field `(700, horizon)`

### **4.2 Detailed Architecture**

```julia
Chain(
    # Normalize design: [-1, +1]
    normalize(design, design_space),
    
    # Dense layers (fully connected)
    Dense(90, 256, leakyrelu),      # Input → Hidden 1
    Dense(256, 256, leakyrelu),     # Hidden 1 → Hidden 2
    Dense(256, 256, leakyrelu),     # Hidden 2 → Hidden 3
    Dense(256, 256, leakyrelu),     # Hidden 3 → Hidden 4
    Dense(256, nfreq, tanh),        # Hidden 4 → Frequency (200)
    
    # Frequency embedding: (200,) → (700,)
    SinWaveEmbedder(latent_dim, nfreq),
    
    # Output activation: [0, 1]
    sigmoid
)
```

**Layer Count**: **5 dense layers** + embedding + activation

**Activation Functions**: 
- **Hidden layers**: `leakyrelu`
- **Frequency layer**: `tanh`
- **Output**: `sigmoid`

---

## 🔄 **5. COMPONENT 3: LATENT DYNAMICS**

### **5.1 Type**

**Architecture**: **Physics-Informed ODE** (Not a neural network!)

**Type**: **Ordinary Differential Equation (ODE)** solver

**Integration Method**: **Runge-Kutta 4th order**

**Key Feature**: **Non-trainable** - uses physics equations, not learned parameters

### **5.2 Structure**

```julia
struct LatentDynamics
    C0::Float32                    # Ambient wave speed (1531.0 m/s)
    freq::Float32                  # Source frequency (500.0 Hz)
    pml::AbstractVector{Float32}   # PML damping coefficients
    grad::AbstractMatrix{Float32}  # Gradient operator (1D)
    bc::AbstractVector{Float32}    # Boundary conditions
end
```

**Dynamics Equations**:
```julia
# Incident wave dynamics
du_inc/dt = C0² * (grad * v_inc) - pml * u_inc
dv_inc/dt = grad * (u_inc + force) - pml * v_inc

# Total wave dynamics (with scatterers)
du_tot/dt = C0² * c .* (grad * v_tot) - pml * u_tot
dv_tot/dt = grad * (u_tot + force) - pml * v_tot
```

**State Variables**: `[u_inc, u_tot, v_inc, v_tot, f, c, dc]`

**Purpose**: Evolve wave fields forward in time using physics equations

---

## 🎯 **6. COMPONENT 4: DECODER**

### **6.1 Type**

**Architecture**: **1D Convolutional Neural Network (CNN)**

**Input**: Latent states `(700, fields, time, batch)`

**Output**: Scattered energy signal `(time_steps, batch)`

### **6.2 Detailed Architecture**

```julia
Chain(
    # Extract scattered fields
    x -> vcat(
        x[:, 2, :, :] .- x[:, 1, :, :],  # u_sc = u_tot - u_inc
        x[:, 4, :, :] .- x[:, 3, :, :],  # v_sc = v_tot - v_inc
        x[:, end-1, :, :]                 # wavespeed field
    ),
    # Result: (2100, time, batch)
    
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

**Layer Count**: **5 convolutional layers** + 1 final conv

**Kernel Size**: `2` (except final layer: `1`)

**Padding**: Reflection padding

**Activation**: `leakyrelu` (except final layer: linear)

---

## 📋 **7. COMPLETE MODEL SUMMARY**

### **7.1 Model Type Breakdown**

| Component | Type | Trainable? | Purpose |
|-----------|------|------------|---------|
| **Wave Encoder** | CNN (ResNet-like) | ✅ Yes | Encode 2D wave fields → 1D latent |
| **Design Encoder** | MLP | ✅ Yes | Encode designs → latent wavespeed |
| **Latent Dynamics** | Physics ODE | ❌ No | Evolve wave fields in time |
| **Decoder** | 1D CNN | ✅ Yes | Decode latent → signal |

### **7.2 Architecture Classification**

**Primary Type**: **Hybrid Encoder-Decoder**

**Sub-types**:
- **CNN Encoder** (Wave Encoder)
- **MLP Encoder** (Design Encoder)
- **Physics-Informed Dynamics** (Latent Dynamics)
- **1D CNN Decoder** (Signal Decoder)

**Overall**: **Physics-Informed Neural Network (PINN)** variant

---

## 🔢 **8. PARAMETER COUNTS**

### **8.1 Trainable Parameters**

**Wave Encoder**:
- Residual blocks: ~500K parameters
- Dense layers: ~250K parameters
- **Subtotal**: ~750K parameters

**Design Encoder**:
- Dense layers: ~200K parameters
- **Subtotal**: ~200K parameters

**Decoder**:
- Convolutions: ~1M parameters
- **Subtotal**: ~1M parameters

**Total Trainable Parameters**: **~2M parameters**

### **8.2 Non-Trainable Parameters**

**Latent Dynamics**:
- PML coefficients: Fixed
- Gradient operator: Fixed
- Boundary conditions: Fixed
- **Total**: ~0 parameters (not trainable)

---

## 🎓 **9. TRAINING DETAILS**

### **9.1 Optimizer**

**Type**: **Adam Optimizer** with **Gradient Clipping**

```julia
opt = OptimiserChain(
    ClipNorm(),        # Gradient clipping
    Adam(lr)           # Adam optimizer
)
```

**Learning Rate**: `1e-4` (0.0001)

**Gradient Clipping**: Prevents exploding gradients

### **9.2 Loss Function**

**Type**: **Mean Squared Error (MSE)**

```julia
loss = Flux.mse(predicted_signal, true_signal)
```

### **9.3 Training Configuration**

- **Epochs**: `500`
- **Batch Size**: `16`
- **Steps per Epoch**: `20`
- **Learning Rate Decay**: `1.0` (no decay)

---

## 🔍 **10. KEY ARCHITECTURAL FEATURES**

### **10.1 Residual Connections**

**Location**: Wave Encoder

**Type**: Skip connections in Residual Blocks

**Purpose**: Enable deep networks, prevent vanishing gradients

### **10.2 Frequency Domain Embedding**

**Location**: Both encoders

**Type**: Sinusoidal wave embedding (`SinWaveEmbedder`)

**Purpose**: Capture frequency content in spatial representation

**Formula**:
```julia
frequencies = (π * n .* (x' .- C)) / L
embedding = sin(frequencies)
```

### **10.3 Physics-Informed Dynamics**

**Location**: Latent Dynamics

**Type**: Fixed ODE equations (not learned)

**Purpose**: Respect physical laws, improve generalization

**Key**: Combines learned representations with physics equations

### **10.4 Latent Space Compression**

**Reduction**: `1024×1024 → 700` (99.9% compression!)

**Purpose**: Faster computation, lower memory usage

**Method**: CNN encoding + frequency embedding

---

## 📊 **11. DATA FLOW**

### **11.1 Forward Pass**

```
Input: Wave State (512×512×3) + Design (90,) + Actions
    ↓
[Wave Encoder] → Latent Wave (700, 5)
[Design Encoder] → Latent Design (700, horizon, 2)
    ↓
[Latent Dynamics] → Evolve over time (ODE integration)
    ↓
Latent States (700, fields, time, batch)
    ↓
[Decoder] → Scattered Energy Signal (time_steps, batch)
    ↓
Output: Predicted Signal
```

### **11.2 Backward Pass (Training)**

```
Loss = MSE(predicted, true)
    ↓
Backpropagation through:
    - Decoder (1D CNN)
    - Latent Dynamics (no gradients - fixed)
    - Design Encoder (MLP)
    - Wave Encoder (CNN)
    ↓
Gradient Updates (Adam optimizer)
```

---

## 🎯 **12. NEURAL NETWORK TYPE SUMMARY**

### **12.1 Primary Classification**

**Model Type**: **Hybrid Encoder-Decoder Neural Network**

**Sub-classifications**:
1. **CNN** (Wave Encoder - ResNet-like)
2. **MLP** (Design Encoder - Fully Connected)
3. **Physics-Informed ODE** (Latent Dynamics - Not NN)
4. **1D CNN** (Decoder - Temporal Convolution)

### **12.2 Framework**

**Language**: Julia

**Framework**: Flux.jl

**GPU Support**: CUDA.jl

**Optimizer**: Optimisers.jl (Adam)

### **12.3 Innovation**

**Key Innovation**: **Hybrid Learned + Physics-Informed Architecture**

- **Learned**: Encoders and decoder (neural networks)
- **Physics-Informed**: Dynamics (ODE equations)

**Benefits**:
- Respects physical laws
- Generalizes better
- Requires less training data
- Faster inference

---

## 📋 **13. QUICK REFERENCE**

### **Model Name**: `ScatteredEnergyModel`

### **Architecture Type**: Encoder-Decoder with Latent Dynamics

### **Components**:
1. **Wave Encoder**: CNN (ResNet-like) - 750K params
2. **Design Encoder**: MLP - 200K params
3. **Latent Dynamics**: Physics ODE - 0 params (fixed)
4. **Decoder**: 1D CNN - 1M params

### **Total Parameters**: ~2M trainable

### **Training**:
- Optimizer: Adam (lr=1e-4)
- Loss: MSE
- Epochs: 500
- Batch Size: 16

---

**End of Neural Network Type and Architecture Documentation**
