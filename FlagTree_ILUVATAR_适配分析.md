# FlagTree 中 ILUVATAR（天数智芯）后端适配分析

## 结论先行

基于当前目录下的 `FlagTree` 仓库代码，我的结论是：

`FlagTree` 不是“只对不同品牌国产芯片做了一层很薄的 Triton 包装”。至少对 `ILUVATAR` 这条链路来说，它做的是一套比较完整的后端接入，覆盖了：

1. 安装期的后端资源分发与 ABI 适配。
2. Python 侧 backend/driver 注册。
3. Triton/MLIR 方言与 pass 扩展。
4. LLVM lowering 与目标码生成。
5. 运行时 JIT 专项调优。
6. 高层算子配置与 autotune 策略分化。

如果只是一层“包装”，通常只会看到 Python 调度和少量 runtime glue code；但在 `ILUVATAR` 后端中，能看到自定义 `MMA encoding`、自定义 TTGIR pass、专用 type converter、专用 target triple / processor，以及独立的 plugin 装载逻辑。这已经是实质性的编译后端适配。

---

## 1. 我为什么选择 ILUVATAR 来分析

当前仓库的 `main` 分支明确列出 `ILUVATAR` 是正式支持的后端之一，且对应 Triton 3.1，代码位于 `third_party/iluvatar/`，见：

- `FlagTree/README.md:40-46`
- `FlagTree/documents/build_cn.md:10-40`

从代码完整度看，`ILUVATAR` 具备：

- 独立的 `backend/compiler.py`
- 独立的 `backend/driver.py` / `driver.c`
- 独立的 `backend/spec/`，里面包含 TritonGPU IR、Conversion、Analysis、Pass、Target 相关扩展
- 独立的 `python/src/*.cc` 绑定代码
- 独立的 `triton/ops` 与 `runtime/jit.py`

这条链路足够完整，能代表 FlagTree 的“国产芯片后端怎么接进去”。

---

## 2. FlagTree 的总体适配思路

从仓库结构看，FlagTree 的核心模式不是“在主干里写一堆 if/else 适配所有芯片”，而是：

1. 主仓库保留一套通用 Triton 基础框架。
2. 每个后端在 `third_party/<backend>/` 下放一套自己的 backend 实现。
3. 安装时通过 `FLAGTREE_BACKEND` 选择后端，并把对应 backend 和 plugin 装进 `triton` 的运行时。
4. 编译时由后端自定义 TTIR -> TTGIR -> LLVM IR -> 目标码 的 pass pipeline。

这个思路能从下面几处看到：

- `FlagTree/README.md:42` 显示 `main` 分支同时支持多个 backend。
- `FlagTree/python/setup_tools/setup_helper.py:320-406` 显示安装阶段会根据 `flagtree_backend` 处理 backend、缓存资源、复制 plugin。
- `FlagTree/third_party/iluvatar/CMakeLists.txt:12-49` 显示 ILUVATAR 会以 Triton plugin 的方式接入，并把自己的 `backend/spec/lib` 编进来。

换句话说，FlagTree 更像“统一宿主 + 多后端插槽”，而不是“单一 Triton + 少量品牌判断”。

---

## 3. 安装阶段：ILUVATAR 的适配先从 ABI 和 plugin 分发开始

### 3.1 通过 `FLAGTREE_BACKEND=iluvatar` 激活后端

`setup_helper.py` 在安装期读取当前后端，并进入专门的下载/复制逻辑：

- `FlagTree/python/setup_tools/setup_helper.py:320-327`
- `FlagTree/python/setup_tools/setup_helper.py:394-406`

关键点：

1. 选择 `iluvatar` 后，FlagTree 会把它加入扩展 backend 列表。
2. 它会下载 `iluvatar-llvm18-x86_64`。
3. 它还会下载并复制 `iluvatarTritonPlugin.so`。

这说明 ILUVATAR 不是只靠 Python glue 跑起来，而是依赖专门的 LLVM/toolchain 资源和动态 plugin。

### 3.2 plugin 包按宿主 ABI 精确匹配

`FlagTree/python/setup_tools/utils/iluvatar.py:8-74` 很关键。这里不是简单写死一个 wheel，而是：

1. 通过 `g++ -dM -E -x c++ -` 检测 `__GXX_ABI_VERSION`。
2. 按 ABI 版本选择不同的 `iluvatarTritonPlugin` 包。
3. 同时校验 md5。

对应关系包括：

- `1013`：CentOS7 / Ubuntu20
- `1016`：Ubuntu22
- `1018`：Ubuntu24

这说明 FlagTree 已经意识到后端 plugin 和宿主 `glibc/libstdc++/cxxabi` 的强耦合，做了面向部署环境的适配。这一层不是 Triton 上层 API 能替代的。

### 3.3 CMake 把 plugin 作为 Triton 后端正式注册

`FlagTree/third_party/iluvatar/CMakeLists.txt:12-49` 直接表明：

- 会寻找 `iluvatarTritonPlugin.so`
- 通过 `add_triton_plugin(TritonILUVATAR ...)` 注册
- 同时把 `backend/spec/lib`、`include`、`lib`、`bin` 纳入构建

这一步的意义是：ILUVATAR 后端不是“运行时绕过 Triton”，而是把自己的实现嵌入 Triton 的编译体系里。

---

## 4. Python backend 层：看起来像 CUDA，实际上已经替换成 ILUVATAR 的目标链路

### 4.1 backend 表面沿用 `cuda` 名义，底层切换为 ILUVATAR target

`FlagTree/third_party/iluvatar/backend/compiler.py:62-81` 中的 `CUDABackend`：

- `supports_target()` 仍然判断 `target.backend == 'cuda'`
- `binary_ext` 仍然是 `"cubin"`

乍看像“兼容 CUDA 接口”。但继续往下看会发现，这只是为了复用 Triton 现有的 GPU backend 接口形状，真正的目标链路已经换掉了。

### 4.2 加载的是 ILUVATAR 自己的 dialect 与 pass

`load_dialects()` 直接调用：

- `FlagTree/third_party/iluvatar/backend/compiler.py:97-99`

这里不是 generic Triton dialect，而是：

- `iluvatar.load_dialects(ctx)`

说明 ILUVATAR 后端在 MLIR 方言层就已经有自己的扩展。

### 4.3 TTGIR pipeline 明确插入 ILUVATAR 专属 pass

`make_ttgir()` 是最核心的证据，见：

- `FlagTree/third_party/iluvatar/backend/compiler.py:115-149`

这段 pipeline 里除了通用 pass，还插入了大量 ILUVATAR 专属 pass：

- `iluvatar.passes.ttgpuir.add_accelerate_matmul`
- `iluvatar.passes.ttgpuir.add_matmul_load`
- `iluvatar.passes.ttgpuir.add_hoist_layout_conversions`
- `iluvatar.passes.ttgpuir.add_matmul_mmaload`
- `iluvatar.passes.ttgpuir.add_matmul_mmastore`
- `iluvatar.passes.ttgpuir.add_mmareduce`
- `iluvatar.passes.ttgpuir.add_reorder_instructions`

如果只是“包装 Triton”，这里一般不会出现一整串后端专属 TTGIR pass。它说明 ILUVATAR 对矩阵乘、layout conversion、指令重排、MMA load/store/reduce 都做了专门 lowering。

### 4.4 这些 pass 不是字符串占位，而是确实通过 pybind 暴露出来

`FlagTree/third_party/iluvatar/python/src/passes.cc:47-89` 把一批 pass 绑定到 Python：

- `add_accelerate_matmul`
- `add_reorder_instructions`
- `add_optimize_dot_operands`
- `add_remove_layout_conversions`
- `add_reduce_data_duplication`
- `add_allocate_shared_memory`

这说明 `compiler.py` 里的 pipeline 调用是有真实 C++ pass 实现支撑的。

---

## 5. IR / Dialect 层：ILUVATAR 定义了自己的 MMA encoding

这部分是我判断“不是简单包装”的最强证据。

### 5.1 新增了 `IluvatarMmaEncodingAttr`

在：

- `FlagTree/third_party/iluvatar/backend/spec/include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td:1250-1299`

可以看到定义：

- `def IluvatarMmaEncodingAttr`

它包含：

- `versionMajor`
- `versionMinor`
- `warpsPerCTA`
- `CTALayout`
- `instrShape`

并声明了很多硬件相关的方法：

- `isVolta()`
- `getElemsPerThreadOfOperand()`
- `getTCUShapePerWarp()`
- `getTCUShapePerCTA()`
- `getTCURep()`
- `getContigPerThread()`

这已经不是“调用 Triton 现成功能”，而是在 TritonGPU IR 层引入了 ILUVATAR 专属 tensor core / TCU 布局模型。

### 5.2 该 encoding 有自己的 parser / printer

在：

- `FlagTree/third_party/iluvatar/backend/spec/lib/Dialect/TritonGPU/IR/Dialect.cpp:1593-1665`

可以看到 `IluvatarMmaEncodingAttr::parse()` 与 `print()` 的完整实现。

这意味着：

1. 它是 MLIR 方言中的正式一等公民。
2. 它能进入文本 IR 序列化和反序列化流程。
3. 编译 pipeline 会显式依赖这种 layout/encoding。

如果只是后端外壳适配，不需要做到这一步。

---

## 6. LLVM lowering 层：数据类型和目标码生成都已经按 ILUVATAR 改写

### 6.1 TypeConverter 对 ILUVATAR MMA 做专门映射

在：

- `FlagTree/third_party/iluvatar/backend/spec/lib/Conversion/TritonGPUToLLVM/TypeConverter.cpp:46-83`

逻辑很明确：

1. 如果 tensor encoding 不是 `DotOperandEncodingAttr`，按普通元素类型处理。
2. 如果其 parent 是 `IluvatarMmaEncodingAttr`，并且是 `Volta` 路径：
   - 8-bit 元素映射到 `vec_ty(elemTy, 8)`
   - 其他映射到 `vec_ty(elemTy, 4)`
3. 否则退回到 32-bit integer 表示。

这说明 ILUVATAR 的 dot/mma operand 在 LLVM lowering 阶段具有专门的数据打包方式，这和它的 tensor core 指令形态直接相关。

### 6.2 `make_llir()` 中使用 ILUVATAR 的 lowering 和 calling convention

关键代码在：

- `FlagTree/third_party/iluvatar/backend/compiler.py:151-204`

这里能看到几件重要事情：

1. `iluvatar.passes.ttgpuir.add_decompose_unsupported_conversions(pm)`
2. `iluvatar.passes.ttgpuir.add_to_llvmir(pm, capability, options.allow_flush_denorm)`
3. 设置 `fns[0].set_calling_conv(iluvatar.CALLING_CONV_ILUVATAR_KERNEL)`
4. `llvm.optimize_module(..., iluvatar.TARGET_TRIPLE)`

这四点说明：

- LLVM lowering 不是走通用 GPU 后端，而是走 ILUVATAR 专用 lowering。
- Kernel calling convention 已经切到 ILUVATAR 的 ABI。
- 最终 LLVM 优化也绑定到了 ILUVATAR target triple。

### 6.3 最终目标 triple / processor 直接映射到 ILUVATAR 架构代号

`FlagTree/third_party/iluvatar/backend/compiler.py:206-218` 定义：

- triple: `bi-iluvatar-ilurt`
- capability 70 -> `ivcore10`
- capability 71 -> `ivcore11`
- capability 80 -> `ivcore20`

然后：

- `make_asm()` 用这个 triple/proc 生成汇编
- `make_cubin()` 通过 `iluvatar.translate_llvmir_to_cubin(...)` 生成二进制

这已经是实打实的“目标后端代码生成”，不是简单 runtime wrapper。

---

## 7. Runtime / Driver 层：复用 CUDA Driver 形状，但对 CoreX 设备做了本地化处理

### 7.1 运行时以 `torch.corex` 识别 ILUVATAR 设备

`FlagTree/third_party/iluvatar/backend/driver.py:18-20`：

- `hasattr(torch, "corex") and torch.corex == True`

说明它在 PyTorch 侧通过 `torch.corex` 判断是不是 ILUVATAR 运行环境。

### 7.2 驱动目录和 warp size 已经按 CoreX 调整

在：

- `FlagTree/third_party/iluvatar/backend/driver.py:23-29`
- `FlagTree/third_party/iluvatar/backend/driver.py:57-74`
- `FlagTree/third_party/iluvatar/backend/driver.py:175-178`

可以看到：

1. `whereis ixsmi` 用来定位设备工具，默认路径是 `/usr/local/corex`。
2. include/lib 路径优先指向 CoreX 安装目录。
3. kernel launch 时，如果是 CoreX，`warp_size = 64`，否则是 32。

这里非常关键。Triton 上层常把 warp/wavefront 视作硬件基本执行粒度；ILUVATAR 后端在 runtime launcher 中显式切换到 64，说明它不仅是名字替换，而是连线程组织模型都接进去了。

### 7.3 C 扩展直接对接底层 driver API

`driver.c` 中实现了：

- 读取设备属性：`FlagTree/third_party/iluvatar/backend/driver.c:53-91`
- 加载 binary/module/function：`FlagTree/third_party/iluvatar/backend/driver.c:93-155`
- occupancy 计算：`FlagTree/third_party/iluvatar/backend/driver.c:185-220`

虽然头文件还是 `cuda.h`，但结合上面的 `corex` 检测、`ixsmi` 路径、warp size=64、ILUVATAR target triple，可以判断这是一种“借用 CUDA Driver 风格接口形状”的适配，而不是直接等于 NVIDIA CUDA 后端。

我的理解是：ILUVATAR 尽量复用了 Triton 原本面向 CUDA 的宿主接口，但把编译后端、layout 语义、目标码生成和 runtime 参数语义都换成了自家的实现。

---

## 8. JIT 特化：FlagTree 不只编译能过，还在做 ILUVATAR 专门的调优决策

### 8.1 基于源码 AST 判断是否启用 SME

`FlagTree/third_party/iluvatar/backend/spec/triton/runtime/jit.py:29-52` 里的 `CallVisitor`：

- 会扫描 kernel 源码及其调用链
- 只要源码里出现 `dot`，就把 `use_sme` 打开

这说明它不只是后端编译通路，还在做“算子语义级别”的 JIT 特化。

### 8.2 SME 开关绑定设备代际

`FlagTree/third_party/iluvatar/backend/spec/triton/runtime/jit.py:5-26`：

- `TRITON_DISABLE_SME=1` 可强制关闭
- capability 70（`ivcore10`）默认关闭 SME

这意味着同一个后端内部还根据芯片代际区分能力。

### 8.3 JIT cache key 被注入 ILUVATAR 的硬件特征

`FlagTree/third_party/iluvatar/backend/spec/triton/runtime/jit.py:87-157`：

- 对满足条件的参数抽取 `corex_param`
- 把这些信息编码进 `AttrsDescriptor`
- 进一步把 `options.hash_corex` 写入 JIT key

这会直接影响 kernel cache 命中与 autotune 结果复用。说明 FlagTree 已经把 ILUVATAR 的硬件约束纳入编译缓存语义，而不是只在最终 launch 时补几个参数。

---

## 9. 高层算子层：matmul 的 autotune 配置也做了分叉

`FlagTree/third_party/iluvatar/backend/spec/triton/ops/matmul.py:12-162` 很有代表性。

### 9.1 CoreX 和非 CoreX 用不同配置集

代码中：

- `get_configs_compute_bound()` 只在 `hasattr(torch, "corex")` 时返回配置
- `get_nv_configs()` 在 `torch.corex` 存在时直接返回空列表

这意味着 ILUVATAR 不只是“复用 NVIDIA 的 autotune 表”，而是给 CoreX 单独准备了 block/config 搜索空间。

### 9.2 matmul 的 kernel 本体仍是 Triton DSL，但调优决策已是 ILUVATAR 定制

`matmul_kernel()` 本身还是标准 Triton DSL：

- `tl.load`
- `tl.dot`
- `tl.store`

但它的：

- autotune configs
- `num_warps`
- `num_stages`
- CoreX 分支逻辑

都已经被 ILUVATAR 重写。

这很好说明 FlagTree 的实际策略：

- DSL 尽量保持 Triton 原貌，降低前端迁移成本。
- 编译、layout、JIT、autotune 在后端定制。

所以它既“像 Triton”，又不只是“换皮 Triton”。

---

## 10. 对“它只是针对不同品牌国产芯片包装不同的特殊 Triton”这个判断的修正

这个判断有一半对，一半不对。

### 对的部分

从工程形态上看，FlagTree 的确是在维护“多种特化 Triton 后端”的统一入口：

- 都挂在 Triton 的 Python/compiler/runtime 框架下
- 都通过 `third_party/<backend>/` 接入
- 很多后端会尽量复用现有 CUDA 风格接口

所以把它理解为“一个统一外壳下管理多个特殊 Triton 变种”并不离谱。

### 不对的部分

如果把“包装”理解成“只做薄薄一层 API 适配”，那就不对。ILUVATAR 的代码显示它至少做了：

1. 独立 plugin 与 LLVM 资源分发。
2. 独立 MLIR/TritonGPU encoding。
3. 独立 TTGIR pass pipeline。
4. 独立 LLVM lowering。
5. 独立 target triple / processor 映射。
6. 独立 JIT specialization 和 autotune 策略。

这已经是后端编译器接入，而不是普通封装。

更准确的说法应该是：

> FlagTree 是一个“统一宿主中的多后端 Triton 编译器工程”。  
> 它对不同芯片后端尽量复用 Triton 的前端和运行时接口，但在编译中后端、layout 语义、目标码生成和调优策略上做了较深的厂商定制。

---

## 11. 用一条编译链总结 ILUVATAR 是怎么接进去的

以一个带 `tl.dot` 的 matmul kernel 为例，FlagTree 对 ILUVATAR 的适配链路大致是：

1. 安装时设置 `FLAGTREE_BACKEND=iluvatar`。
2. `setup_helper.py` 下载 ILUVATAR LLVM 和 `iluvatarTritonPlugin.so`，并复制到 `triton/_C`。
3. Python 编译器入口使用 `third_party/iluvatar/backend/compiler.py`。
4. `load_dialects()` 装入 ILUVATAR 的 Triton/MLIR dialect。
5. TTIR 转 TTGIR 时，插入 ILUVATAR 专属的 matmul/layout/instruction passes。
6. TTGIR 中 tensor core 相关 tensor 使用 `IluvatarMmaEncodingAttr` 描述。
7. lowering 到 LLVM 时，按 ILUVATAR 的 TypeConverter 和 ABI/calling convention 处理。
8. 按 `bi-iluvatar-ilurt + ivcoreXX` 目标生成 asm/cubin。
9. runtime 根据 `torch.corex`、设备 capability、SME 条件生成 launcher/JIT key。
10. 最终通过 driver 层把生成好的 binary 加载到设备上执行。

这条链路里，只有最前面的 DSL 写法还接近原生 Triton；后面的大部分关键节点都已经是 ILUVATAR 自己的后端实现。

---

## 12. 最终判断

在当前仓库的 `FlagTree` 中，`ILUVATAR` 后端的实现说明：

- 它确实建立在 Triton 生态和接口之上。
- 但它不是简单的品牌包装。
- 它本质上是“基于 Triton 宿主框架的厂商特化编译后端”。

如果你后续想继续深挖，我建议下一步重点看三块：

1. `third_party/iluvatar/backend/spec/lib/Dialect/TritonGPU/Transforms/`
2. `third_party/iluvatar/backend/spec/lib/Conversion/TritonGPUToLLVM/`
3. `third_party/iluvatar/backend/spec/lib/Dialect/TritonGPU/IR/Dialect.cpp`

这三块基本就是 ILUVATAR 真正的“后端能力差异”所在。
