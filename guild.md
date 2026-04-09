# 推理引擎与算子开发·前置条件极简清单 (Guild)

## 文档说明
本文档旨在为希望进入**推理引擎内核开发**与**高性能算子优化**领域的开发者提供一份**绝对聚焦、无递归、无废话**的前置知识清单。
- **目标读者**：具备基础编程能力，准备转型 C++/CUDA 系统级开发的工程师或研究生。
- **核心原则**：只列“学什么”，不解释“为什么”，不展开背景，不递归前置知识。
- **使用方式**：按图索骥，点击链接直达官方文档或核心教程，完成即止。

---

## 1. 💻 编程语言 (Programming Languages)

### 1.1 C++ (系统级基石)
推理引擎的骨架、内存管理、图调度均依赖现代 C++。必须掌握以下子集，无需通读全书。

| 知识点 | 核心内容 | 推荐资源链接 |
| :--- | :--- | :--- |
| **指针与引用** | 原始指针操作、引用语义、指针算术、`nullptr` | [C++ Core Guidelines: Pointers](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#Rr-ptr) |
| **智能指针** | `std::unique_ptr` (独占所有权), `std::shared_ptr` (共享计数), `std::weak_ptr` | [cppreference: Smart Pointers](https://en.cppreference.com/w/cpp/memory/smart_pointer) |
| **RAII** | 资源获取即初始化，利用栈对象生命周期管理资源（文件句柄、锁、显存） | [C++ Core Guidelines: RAII](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#Rr-raii) |
| **移动语义** | 右值引用 (`&&`)、`std::move`、移动构造函数、避免深拷贝 | [cppreference: Move Semantics](https://en.cppreference.com/w/cpp/language/move_constructor) |
| **模板基础** | 函数模板、类模板、模板特化、`typename`、`constexpr` 基础 | [C++ Templates Guide (Microsoft)](https://learn.microsoft.com/en-us/cpp/cpp/templates-cpp) |
| **内存管理** | `new`/`delete` 重载、`aligned_alloc`、内存对齐 (`alignas`, `alignof`) | [cppreference: Memory Management](https://en.cppreference.com/w/cpp/memory) |
| **STL 容器** | `std::vector` (连续内存), `std::array`, `std::optional`, `std::variant` | [cppreference: Containers](https://en.cppreference.com/w/cpp/container) |

### 1.2 CUDA C++ (GPU 算子实现)
手写算子的核心语言。只需掌握 Kernel 编写与内存模型，无需深入驱动开发。

| 知识点 | 核心内容 | 推荐资源链接 |
| :--- | :--- | :--- |
| **Kernel 定义** | `__global__`, `__device__`, `<<<grid, block>>>` 启动配置 | [CUDA C++ Programming Guide: Kernel Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#kernel-functions) |
| **线程索引** | `threadIdx`, `blockIdx`, `blockDim`, `gridDim`, 全局 ID 计算 | [CUDA C++ By Example: Thread Hierarchy](https://developer.nvidia.com/blog/even-easier-introduction-cuda/) |
| **共享内存** | `__shared__` 声明、静态/动态分配、作用域 | [CUDA C++ Guide: Shared Memory](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#shared-memory) |
| **同步机制** | `__syncthreads()` (块内同步)、`__syncwarp()` ( warp 内同步) | [CUDA C++ Guide: Synchronization](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#synchronization-functions) |
| **Warp 概念** | Warp Size (32), Lane ID, SIMT 执行模型基础 | [NVIDIA Developer: Warp Level Primitives](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/) |
| **原子操作** | `atomicAdd`, `atomicCAS`, `atomicExch` (用于归约或计数器) | [CUDA C++ Guide: Atomic Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomic-functions) |
| **流与事件** | `cudaStream_t`, `cudaEvent_t`, 异步执行与并发 | [CUDA C++ Guide: Asynchronous Concurrent Execution](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-concurrent-execution) |

### 1.3 Python (胶水与验证)
仅用于测试驱动、原型验证、模型导出及 C++ 扩展绑定。

| 知识点 | 核心内容 | 推荐资源链接 |
| :--- | :--- | :--- |
| **pybind11** | C++ 类/函数暴露给 Python、`py::module_`, `py::class_`, NumPy 数组绑定 | [pybind11 Documentation](https://pybind11.readthedocs.io/en/stable/) |
| **NumPy 内存布局** | `ndarray` 结构、`strides`、`dtype`、C-order vs Fortran-order | [NumPy Reference: ndarray](https://numpy.org/doc/stable/reference/arrays.ndarray.html) |
| **ONNX 导出** | `torch.onnx.export`、`opset_version`、动态轴处理 | [PyTorch ONNX Export Tutorial](https://pytorch.org/tutorials/advanced/onnx_exporter.html) |
| **C/C++ 扩展** | `setuptools` 配置、`CppExtension`、`CUDAExtension` 编译流程 | [PyTorch Extending Tutorial](https://pytorch.org/tutorials/advanced/cpp_extension.html) |

---

## 2. 🖥️ 计算机体系结构 (Computer Architecture)

### 2.1 CPU 架构 (主机端优化)
理解数据如何在 CPU 缓存中流动，是优化预处理和后处理的关键。

| 知识点 | 核心内容 | 推荐资源链接 |
| :--- | :--- | :--- |
| **Cache Line** | 典型大小 (64 Bytes)、伪共享 (False Sharing) 问题 | [Intel 64 and IA-32 Architectures Optimization Manual: Cache](https://www.intel.com/content/www/us/en/develop/download/intel-64-and-ia-32-architectures-optimization-manual.html) |
| **空间局部性** | 顺序访问模式对预取器 (Hardware Prefetcher) 的触发 | [CMU 15-213: Memory Hierarchy](https://www.cs.cmu.edu/~213/lectures/06-cache.pdf) |
| **AVX2 指令集** | `_mm256_load_ps`, `_mm256_add_ps`, `_mm256_fmadd_ps` 等 Intrinsic | [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html) |
| **分支预测** | 分支误判惩罚、`likely`/`unlikely` 宏、查表法替代条件判断 | [Brendan Gregg: Branch Prediction](http://www.brendangregg.com/blog/2020-04-15/branch-prediction.html) |
| **SIMD 并行** | 单指令多数据流概念、向量化循环 (Loop Vectorization) | [LLVM Language Reference: Vector Types](https://llvm.org/docs/LangRef.html#vector-type) |

### 2.2 GPU 架构 (设备端优化)
理解 NVIDIA GPU (Volta/Ampere/Hopper) 的执行模型是手写高效 Kernel 的前提。

| 知识点 | 核心内容 | 推荐资源链接 |
| :--- | :--- | :--- |
| **Memory Hierarchy** | Global (高延迟), Shared (低延迟), Register (最快), L2 Cache, Texture | [NVIDIA A100 Whitepaper: Memory Subsystem](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) |
| **Coalesced Access** | Warp 内线程访问连续地址合并为一次事务的规则 | [CUDA C++ Guide: Global Memory Coalescing](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#global-memory-coalescing) |
| **Bank Conflict** | Shared Memory 32 个 Bank、冲突检测、填充 (Padding) 策略 | [CUDA C++ Guide: Shared Memory Bank Conflicts](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#shared-memory-bank-conflicts) |
| **Occupancy** | 活跃 Warp 数 / 最大支持 Warp 数、寄存器限制、共享内存限制 | [CUDA Occupancy Calculator](https://docs.nvidia.com/cuda/cuda-occupancy-calculator/index.html) |
| **Thread Divergence** | Warp 内分支导致串行执行、`if-else` 对性能的影响 | [NVIDIA Developer: Thread Divergence](https://developer.nvidia.com/blog/avoiding-serialization-in-cuda-kernels/) |
| **Tensor Core** | WMMA API 基础、`mma.sync.aligned.m16n8k16` 指令概念 | [NVIDIA CUTLASS: Tensor Core Programming](https://github.com/NVIDIA/cutlass/blob/main/media/docs/programming_tensor_cores.md) |

---

## 3. 🧠 深度学习/模型基础 (Deep Learning Primitives)

### 3.1 核心算子 (Operators)
无需推导反向传播，只需掌握前向传播的数学定义、输入输出张量形状及计算特性。

| 算子 | 数学定义/逻辑 | 输入/输出形状 (典型) | 推荐资源链接 |
| :--- | :--- | :--- | :--- |
| **MatMul** | $C = A \times B$ | $(M, K) \times (K, N) \to (M, N)$ | [ONNX Spec: Gemm/MatMul](https://onnx.ai/onnx/operators/onnx__MatMul.html) |
| **Conv2d** | 滑动窗口点积 + 偏置 | 入: $(N,C,H,W)$, 权: $(O,C,K_h,K_w)$, 出: $(N,O,H',W')$ | [ONNX Spec: Conv](https://onnx.ai/onnx/operators/onnx__Conv.html) |
| **Softmax** | $y_i = e^{x_i} / \sum_j e^{x_j}$ | 同形，沿指定轴归一化 | [ONNX Spec: Softmax](https://onnx.ai/onnx/operators/onnx__Softmax.html) |
| **LayerNorm** | $y = \gamma \frac{x - \mu}{\sigma} + \beta$ | 同形，通常沿最后一维归一化 | [ONNX Spec: LayerNormalization](https://onnx.ai/onnx/operators/onnx__LayerNormalization.html) |
| **GELU/ReLU** | 激活函数，逐元素操作 | 同形 | [ONNX Spec: Activation Functions](https://onnx.ai/onnx/operators/onnx__Relu.html) |
| **Reshape/Transpose** | 改变视图或内存布局 | 形状变化，数据量不变 | [ONNX Spec: Reshape](https://onnx.ai/onnx/operators/onnx__Reshape.html) |

### 3.2 Transformer 架构组件
大模型推理的核心组件，需理解其计算图结构以进行融合优化。

| 组件 | 计算逻辑 | 关键点 | 推荐资源链接 |
| :--- | :--- | :--- | :--- |
| **Q/K/V 投影** | $Q=XW_Q, K=XW_K, V=XW_V$ | 三个独立的 MatMul | [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) |
| **Self-Attention** | $Attention(Q,K,V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$ | 矩阵转置、缩放、Mask 处理 | [Attention Is All You Need (Paper)](https://arxiv.org/abs/1706.03762) |
| **KV Cache** | 推理时缓存历史 K/V，新步仅计算当前 Token | 减少重复计算，显存占用随序列长度线性增长 | [HuggingFace: KV Cache Explanation](https://huggingface.co/blog/llama2#kv-cache) |
| **RoPE** | 旋转位置编码，在复数平面旋转 Q/K | 避免绝对位置嵌入，支持外推 | [RoFormer Paper](https://arxiv.org/abs/2104.09864) |
| **FlashAttention** | IO 感知算法，分块计算 Attention，减少 HBM 访问 | $O(N^2)$ 复杂度优化，显著降低显存带宽压力 | [FlashAttention GitHub](https://github.com/Dao-AILab/flash-attention) |

### 3.3 精度与量化 (Precision & Quantization)
理解不同数据类型的存储格式及其对计算精度的影响。

| 类型 | 格式细节 | 量化/转换公式 | 推荐资源链接 |
| :--- | :--- | :--- | :--- |
| **FP32** | 1 符号 + 8 指数 + 23 尾数 | - | [IEEE 754 Standard](https://ieeexplore.ieee.org/document/8766229) |
| **FP16** | 1 符号 + 5 指数 + 10 尾数 | - | [NVIDIA FP16 Whitepaper](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html) |
| **BF16** | 1 符号 + 8 指数 + 7 尾数 (截断尾数) | - | [Intel BF16 Whitepaper](https://software.intel.com/sites/default/files/managed/40/8b/bf16-whitepaper.pdf) |
| **INT8** | 8 位整数 | $x_{int8} = round(x_{fp32} / scale) + zero\_point$ | [NVIDIA INT8 Calibration](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8) |
| **NF4/FP8** | 新型低精度格式，针对权重分布优化 | - | [QLoRA Paper (NF4)](https://arxiv.org/abs/2305.14314), [NVIDIA FP8](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html) |

---

## 4. 📦 模型格式与图优化 (Model Formats & Graph Optimization)

### 4.1 ONNX (Open Neural Network Exchange)
工业界标准的中间表示格式，推理引擎的通用输入。

| 知识点 | 核心内容 | 推荐资源链接 |
| :--- | :--- | :--- |
| **Graph 结构** | `nodes` 列表, `inputs`, `outputs`, `initializers` (权重) | [ONNX IR Specification](https://onnx.ai/onnx/intro/concepts.html) |
| **Node 属性** | `op_type`, `attributes` (如 kernel_size, strides), `domain` | [ONNX Operator Schemas](https://github.com/onnx/onnx/blob/main/docs/Operators.md) |
| **Shape Inference** | 根据输入形状推导中间节点形状 | [ONNX Shape Inference Tool](https://onnx.ai/onnx/tools/onnx.shape_inference.html) |
| **Versioning** | Opset Version 兼容性、算子升级路径 | [ONNX Versioning](https://onnx.ai/versioning.html) |

### 4.2 图优化技术 (Graph Optimization)
推理加速的核心手段，通过改写计算图减少开销。

| 技术 | 描述 | 典型案例 | 推荐资源链接 |
| :--- | :--- | :--- | :--- |
| **常量折叠** | 预先计算图中纯常量子图 | `Reshape` + `Constant` -> `NewConstant` | [ONNX Runtime Constant Folding](https://onnxruntime.ai/docs/performance/graph-optimizations.html#constant-folding) |
| **算子融合** | 将多个小算子合并为一个大 Kernel | `Conv` + `BatchNorm` + `ReLU` -> `ConvBNReLU` | [TensorRT Layer Fusion](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#optimizing-network-graph) |
| **死代码消除** | 移除输出未使用的节点 | 移除训练专用的 Loss 节点 | [ONNX Runtime GCE](https://onnxruntime.ai/docs/performance/graph-optimizations.html#eliminate-unused-initializers) |
| **布局转换** | 插入 `Transpose` 以适应硬件偏好 | NCHW <-> NHWC 自动转换 | [TVM Layout Transformation](https://tvm.apache.org/docs/api/python/auto_scheduler/tvm.auto_scheduler.rewrite_layout.html) |
| **内存复用** | 原地修改 (In-place) 或重分配缓冲区 | 减少 `malloc` 次数，复用中间张量显存 | [NNVM Memory Planning](https://tvm.apache.org/docs/arch/memory_plan.html) |

---

## 5. 🛠️ 工具链 (Toolchain)

### 5.1 调试与分析 (Debugging & Profiling)

| 工具 | 用途 | 核心命令/功能 | 推荐资源链接 |
| :--- | :--- | :--- | :--- |
| **gdb** | C++ 程序调试 | `break`, `run`, `print`, `backtrace`, `thread apply all bt` | [GDB User Manual](https://sourceware.org/gdb/current/onlinedocs/gdb.html/) |
| **cuda-memcheck** | 检测显存错误 | 越界访问、非法地址、竞争条件 | [cuda-memcheck Docs](https://docs.nvidia.com/cuda/cuda-memcheck/index.html) |
| **nsight-systems** | 系统级时间线分析 | Kernel 耗时、Memcpy 重叠、CPU-GPU 同步点 | [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) |
| **nsight-compute** | Kernel 级性能分析 | Occupancy、Memory Throughput、Register Usage、Stall Reasons | [Nsight Compute User Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) |
| **perf** | Linux CPU 性能分析 | 缓存命中率、分支预测失败率、IPC | [Perf Wiki](https://perf.wiki.kernel.org/index.php/Main_Page) |
| **valgrind** | CPU 内存泄漏检测 | `memcheck`, `massif` (堆分析) | [Valgrind Quick Start](https://valgrind.org/docs/manual/quick-start.html) |

### 5.2 可视化与辅助 (Visualization)

| 工具 | 用途 | 推荐资源链接 |
| :--- | :--- | :--- |
| **Netron** | 可视化 .onnx/.pt/.tf 模型结构 | [Netron GitHub](https://github.com/lutzroeder/netron) |
| **Polyscope** | 3D 数据可视化 (可选，用于点云/图形任务) | [Polyscope Docs](https://polyscope.run/) |
| **Python Debugger** | `pdb`, `ipdb` 用于检查 PyTorch/ONNX 导出过程 | [Python pdb Docs](https://docs.python.org/3/library/pdb.html) |

---

## 6. ✅ 验证方法 (Verification Methodology)

在开发自定义算子或优化引擎时，必须遵循严格的验证流程。

| 验证类型 | 方法描述 | 验收标准 | 参考代码片段 |
| :--- | :--- | :--- | :--- |
| **精度对齐** | 对比 CUDA Kernel 输出与 NumPy/PyTorch 参考实现 | Max Error < 1e-5 (FP32), < 1e-2 (FP16) | `np.testing.assert_allclose(cuda_out, cpu_ref, rtol=1e-5, atol=1e-5)` |
| **数值稳定性** | 测试极端输入 (0, Inf, NaN, 极大/极小值) | 不崩溃，输出符合数学定义 (如 Softmax 和为 1) | 构造包含 `1e20`, `-1e20`, `nan` 的测试用例 |
| **性能回归** | 对比优化前后 Kernel 的 Latency 和 Throughput | 性能提升 > 5% 且精度无损 | 使用 `torch.cuda.Event` 或 `cudaEventRecord` 计时 |
| **边界测试** | 测试非对齐尺寸、奇异形状 (1x1, Nx1) | 程序不崩溃，结果正确 | 遍历常见维度组合 `(1, 1), (1, 1024), (1024, 1)` |
| **内存泄漏** | 长时间运行或循环调用 | 显存占用曲线平稳，无持续增长 | `watch -n 1 nvidia-smi` 监控显存 |

---

## 7. 🚫 明确不学 (Explicitly Excluded)

为避免陷入无限递归的学习陷阱，以下内容**严禁**作为前置条件学习。仅在遇到具体问题时按需查阅。

| 类别 | 排除内容 | 理由 |
| :--- | :--- | :--- |
| **传统机器学习** | SVM、决策树、随机森林、K-Means 的数学推导 | 推理引擎关注神经网络算子，与传统 ML 算法无关 |
| **训练理论** | 反向传播链式法则手写推导、梯度下降变体 (Adam/SGD) 原理 | 推理仅需前向传播 (Forward Pass)，无需反向 |
| **编译器底层** | LLVM IR 完整语法、MLIR Dialect 定义、Pass 管理器源码 | 除非专职做编译器后端，否则只需调用现有 API |
| **分布式训练** | Ring AllReduce、ZeRO 优化、多机通信原语 | 推理通常是单机或多卡独立推理，不涉及复杂训练通信 |
| **应用层语言** | Java, Go, JavaScript, C# | 系统级开发仅需 C++/CUDA/Python (胶水) |
| **Web 部署** | Docker 容器编排、Kubernetes、Flask/FastAPI 框架细节 | 关注 Engine Core，而非 Web Server 封装 |
| **模型设计** | 如何设计新的神经网络架构 (如改进 Transformer) | 关注如何**高效执行**现有架构，而非**发明**架构 |

---

## 8. 📚 推荐书单与源码 (Reference Materials)

### 8.1 必读书籍 (Hardcore Classics)
1.  **《深入理解计算机系统》(CSAPP)**
    *   **精读章节**: 第 6 章 (存储器层次结构), 第 9 章 (虚拟内存).
    *   **链接**: [CSAPP Website](http://csapp.cs.cmu.edu/)
2.  **《Programming Massively Parallel Processors》 (Hwu & Kirk)**
    *   **地位**: GPU 编程圣经，涵盖从基础到高级优化。
    *   **链接**: [Book Page](https://www.elsevier.com/books/programming-massively-parallel-processors/kirk/978-0-12-811986-0)
3.  **《Effective Modern C++》 (Scott Meyers)**
    *   **重点**: Item 1-15 (类型推导), Item 16-22 (移动语义), Item 35-42 (并发).
    *   **链接**: [O'Reilly Catalog](https://www.oreilly.com/library/view/effective-modern-c/9781492003854/)

### 8.2 必开源项目源码阅读 (Source Code Study)
按难度递增顺序：
1.  **NCNN / MNN**
    *   **价值**: 轻量级，代码紧凑，适合初学者理解算子实现 (如 `src/layer/arm/convolution_arm.cpp`).
    *   **链接**: [NCNN GitHub](https://github.com/Tencent/ncnn), [MNN GitHub](https://github.com/alibaba/MNN)
2.  **ONNX Runtime**
    *   **价值**: 工业级标准，学习 `Execution Provider` 架构和图优化 Pass (`onnxruntime/core/optimizer`).
    *   **链接**: [ORT GitHub](https://github.com/microsoft/onnxruntime)
3.  **Cutlass**
    *   **价值**: NVIDIA 官方高性能 CUDA 模板库，学习 Tile 设计、Warp 协作、流水线优化。
    *   **链接**: [Cutlass GitHub](https://github.com/NVIDIA/cutlass)
4.  **TVM / MLIR**
    *   **价值**: 学习编译器 IR 设计、自动调度 (AutoTVM)、Pass 基础设施。
    *   **链接**: [TVM GitHub](https://github.com/apache/tvm), [MLIR GitHub](https://github.com/llvm/llvm-project/tree/main/mlir)

---

## 9. 📝 学习路线自检表 (Checklist)

在完成上述学习后，请尝试回答以下问题以自测：
- [ ] 能否解释 `std::unique_ptr` 和 `std::shared_ptr` 的内存开销差异？
- [ ] 能否手写一个没有 Bank Conflict 的 Shared Memory Matrix Transpose Kernel？
- [ ] 能否说出 Coalesced Access 的具体规则（如 32 线程访问地址跨度）？
- [ ] 能否画出 Conv-BN-ReLU 融合前后的计算图差异？
- [ ] 能否使用 `nsight-compute` 定位一个 Kernel 的 Memory Bound 瓶颈？
- [ ] 能否用 pybind11 将一个 C++ 类封装并在 Python 中调用？
- [ ] 能否解释为什么 LayerNorm 在推理时可以融合进前面的 Linear 层（如果可以的话）？
- [ ] 能否区分 FP16 和 BF16 的动态范围差异及其对训练/推理的影响？

**如果以上问题都能清晰回答，你已具备进入推理引擎开发领域的入场券。**

---

*文档版本: v1.0*
*最后更新: 2023-10*
*适用方向: AI System, High Performance Computing, Compiler Engineering*
