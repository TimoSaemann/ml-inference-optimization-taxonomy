# ML Inference Optimization Taxonomy
> **Ordered approximately from high-level system toward low-level hardware execution.**

![taxonomy](/assets/ML_Inference_Optimization_Taxonomy.png)

---

# <img src="/assets/1.png" width="32"> 1. Runtime & Distributed Execution
> **Optimizes runtime scheduling and multi-GPU execution.**

- **Dynamic batching**: Groups incoming requests together to improve hardware utilization.
- **Continuous batching**: Adds new requests to a running batch as older requests finish.
- **Chunked prefill**: Splits long prompt processing into smaller chunks so shorter requests are not blocked.
- **Tensor / pipeline / expert parallelism**: Splits model execution across multiple GPUs.
- **Load balancing**: Distributes workloads evenly across GPUs or nodes.
- **Asynchronous execution & overlap**: Overlaps memory movement and communication with computation.

---

# <img src="/assets/2.png" width="32"> 2. Memory & Caching
> **Optimizes how intermediate states are stored and reused during inference.**

- **KV cache**: Stores previously computed attention keys and values to avoid recomputation.
- **Paged KV cache**: Splits KV memory into reusable pages instead of requiring one large contiguous allocations per request.
- **Prefix caching**: Reuses previously computed KV states for shared prompt prefixes.
- **KV-cache compression**: Compresses cached attention states using lower-precision or compressed representations.
- **Offloading**: Moves tensors from GPU to CPU or disk to reduce VRAM usage.
- **Latent caching**: Diffusion models repeatedly refine an image/video representation over many steps.
Some intermediate states can be reused instead of recomputed.

---

# <img src="/assets/3.png" width="32"> 3. Model & Algorithmic
> **Changes what computation is performed.**

- **Smaller models**: Reduces parameter count to lower compute and memory requirements.
- **Distillation**: Trains a smaller model to imitate a larger one.
- **Low-rank approximations**: Replaces large matrix operations with multiple smaller factorized operations.
- **Mixture of Experts**: Activates only a subset of model experts per input token.
- **Sparse attention**: Restricts attention computation to selected token subsets.
- **Early exit**: Stops computation early when sufficient confidence is reached.
- **Speculative decoding**: Uses a smaller draft model to predict multiple future tokens before verification by the main model.
- **Retrieval augmentation**: Retrieves external information instead of storing everything in model weights.

---

# <img src="/assets/4.png" width="32"> 4. Numerical Representation & Compression
> **Changes how values and parameters are represented.**

- **Mixed precision**: Combines multiple numerical precisions.
  - FP32 / FP16 / BF16

- **Low precision**: Uses aggressively reduced numerical representations.
  - FP8 / INT8 / INT4 / MXFP4 / NVFP4

- **Quantization methods**: Converts models into lower-precision representations.
  - PTQ (AWQ, SmoothQuant, GPTQ)

- **Pruning / sparsity**: Removes less important parameters or computations.

---

# <img src="/assets/5.png" width="32"> 5. Compiler & Graph-Level Optimization
> **Optimizes computation graphs and execution plans.**

- **Graph capture**: Converts dynamic computation graphs into static computation graphs.
- **Operator fusion**: Merges multiple graph operations into fewer execution steps.
- **Constant folding**: Precomputes static expressions during compilation.
- **Dead code elimination**: Removes operations that do not affect the output.
- **Static shape specialization**: Optimizes execution for fixed input dimensions.
- **Layout transformation**: Changes tensor memory layouts to improve downstream kernel execution.
- **Execution scheduling**: Determines efficient execution order and placement of operations.

---

# <img src="/assets/6.png" width="32"> 6. Kernel & Hardware Optimization
> **Optimizes low-level operator execution on hardware.**

- **Custom kernels**: Implements workload-specific kernels using CUDA, Triton, or other kernel DSLs.
- **Kernel fusion**: Executes multiple operations inside a single kernel.
- **Memory access optimization**: Improves data movement through tiling, coalescing, and shared memory usage.
- **Tensor core utilization**: Uses specialized matrix multiplication hardware units.
- **Instruction-level optimization**: Uses vectorized loads, loop unrolling, and related low-level code transformations.
- **Register usage / occupancy tuning**: Balances per-thread register usage and GPU occupancy.

---

# ⚠️ Notes

- The taxonomy is influenced by GPU-based LLM inference systems, though many concepts generalize to other ML workloads.
- The boundaries are not strict: many techniques span multiple levels, and the taxonomy reflects their primary abstraction level.
- Some optimizations matter differently for prefill and decode; prefill is often more compute-heavy, while decode is often more memory/KV-cache-bound.
- Profiling and benchmarking help identify real bottlenecks before applying optimizations.
- Lower theoretical FLOPs or memory usage do not always translate into faster inference on real hardware.
- 
> **Contributions and suggestions are welcome.**

