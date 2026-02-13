# InfiniBand 在多节点训练中的性能优化

## TL;DR

**是的！InfiniBand 可以显著加快多节点训练速度**

- **带宽提升**: 10-20 倍（100-200 Gbps vs 10 Gbps 以太网）
- **延迟降低**: 5-10 倍（< 1μs vs 10-50μs）
- **性能提升**: 在通信密集型任务中可提升 **30%-50%** 甚至更多

## InfiniBand vs 以太网对比

### 性能参数对比

| 指标 | 以太网 (bond0) | InfiniBand (HDR) | InfiniBand (NDR) | 提升倍数 |
|-----|---------------|-----------------|-----------------|---------|
| **带宽** | 10-25 Gbps | 200 Gbps | 400 Gbps | **20-40x** |
| **延迟** | 10-50 μs | 0.5-1 μs | 0.3-0.5 μs | **10-100x** |
| **CPU 开销** | 高 (20-30%) | 低 (5-10%) | 极低 (< 5%) | **2-6x** |
| **RDMA 支持** | ❌ | ✅ | ✅ | - |
| **GPU Direct** | ❌ | ✅ | ✅ | - |

### 你的系统配置

从之前的诊断可以看到你的系统有 4 个 InfiniBand 接口：

```bash
ip addr show | grep ibp
23: ibp41s0: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 2044
24: ibp92s0: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 2044
25: ibp170s0: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 2044
26: ibp218s0: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 2044
```

**问题：** 这些接口目前只有 IPv6 Link-Local 地址，没有配置 IPoIB (IP over InfiniBand)。

## 为什么 InfiniBand 更快？

### 1. RDMA (Remote Direct Memory Access)

**以太网（TCP/IP）的数据传输路径：**
```
[GPU] → [GPU内存] → [系统内存] → [CPU处理] → [网卡]
                    → [网络] →
[网卡] → [CPU处理] → [系统内存] → [GPU内存] → [GPU]
```
- CPU 需要参与每次数据传输
- 多次内存拷贝
- 高 CPU 开销

**InfiniBand RDMA 的数据传输路径：**
```
[GPU] → [GPU内存] → [网卡]
                  → [网络] →
[网卡] → [GPU内存] → [GPU]
```
- **零 CPU 参与**（CPU offload）
- **零内存拷贝**（直接 GPU-to-GPU）
- 极低延迟

### 2. GPU Direct RDMA

更进一步，GPU Direct RDMA 允许：
```
[GPU A] ↔ [InfiniBand 网卡] ↔ [网络] ↔ [InfiniBand 网卡] ↔ [GPU B]
```
- GPU 直接通过 PCIe 读写远程 GPU 内存
- 完全绕过系统内存和 CPU
- 延迟降低到 < 1μs

### 3. 多路径并行传输

你的系统有 4 个 IB 接口，可以：
- 同时使用多条链路
- 负载均衡
- 容错（一条链路故障不影响训练）

## 性能提升预期

### 通信模式分析

分布式训练的通信模式：

#### Data Parallel (DP) / Distributed Data Parallel (DDP)
```
每个 step:
1. Forward pass (计算)
2. Backward pass (计算)
3. AllReduce gradients (通信) ← 瓶颈
4. Update weights (计算)
```

**通信占比：**
- 小模型（< 1B 参数）：10-20%
- 中模型（1-10B 参数）：20-40%
- 大模型（> 10B 参数）：30-50%

**Qwen2.5-VL-7B 模型：**
- 参数量：~7B
- 通信占比：约 **30-40%**

### 理论提升计算

假设：
- 计算时间：60% (不变)
- 通信时间（以太网）：40%
- InfiniBand 带宽是以太网的 20x

**以太网 (baseline):**
```
总时间 = 计算 (60%) + 通信 (40%) = 100%
```

**InfiniBand:**
```
通信时间降低到: 40% / 20 = 2%
总时间 = 计算 (60%) + 通信 (2%) = 62%
加速比 = 100% / 62% = 1.61x (61% 提升)
```

**实际提升（考虑其他因素）：**
- 小规模（2-4 节点）：**20-30% 提升**
- 中规模（8-16 节点）：**30-40% 提升**
- 大规模（32+ 节点）：**40-50% 提升**

节点越多，通信占比越大，InfiniBand 优势越明显。

## 如何检查 InfiniBand 状态

### 1. 检查 IB 设备

```bash
# 检查 IB 设备是否存在
ibstat

# 预期输出：
# CA 'mlx5_0'
#     CA type: MT4123
#     Number of ports: 1
#     Port 1:
#         State: Active
#         Physical state: LinkUp
#         Rate: 200  # HDR = 200 Gbps
```

### 2. 检查 IB 网络配置

```bash
# 检查 IPoIB (IP over InfiniBand) 配置
ip addr show ibp41s0

# 当前状态（只有 Link-Local IPv6）:
# inet6 fe80::5aa2:e103:a:bb4/64 scope link ❌

# 需要的状态（有 IPv4 或 Global IPv6）:
# inet 10.100.1.2/24 scope global ✅
# 或
# inet6 2001:db8:100::2/64 scope global ✅
```

### 3. 测试 IB 带宽

```bash
# 在节点1（服务端）
ib_write_bw

# 在节点2（客户端）
ib_write_bw 10.96.11.2  # 或 IB IP 地址

# 预期输出：
# BW average: 22000 MB/sec  # ~200 Gbps for HDR
```

## 配置 InfiniBand

### 方案 A: 配置 IPoIB (IP over InfiniBand)

**优点：**
- 简单，NCCL 可以直接使用
- 与现有脚本兼容

**缺点：**
- 需要网络管理员配置
- 性能略低于原生 RDMA（仍然比以太网快很多）

#### 配置步骤

**1. 在所有节点上配置 IPoIB IP 地址**

```bash
# 节点0 (10.96.11.2)
sudo ip addr add 10.100.1.2/24 dev ibp41s0
sudo ip link set ibp41s0 up

# 节点1 (10.96.11.6)
sudo ip addr add 10.100.1.6/24 dev ibp41s0
sudo ip link set ibp41s0 up

# 节点2, 3... 依次配置
```

**2. 测试连通性**

```bash
# 从节点1 ping 节点0
ping -c 3 10.100.1.2

# 预期：< 1ms 延迟
```

**3. 修改训练脚本**

```bash
# 修改 NCCL 配置，使用 IB 接口
if [ "$NNODES" -gt 1 ]; then
    export NCCL_IB_DISABLE=0  # 启用 InfiniBand ✓
    export NCCL_SOCKET_IFNAME=ibp41s0  # 使用 IB 接口
    export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3  # 指定 IB 设备
    export NCCL_NET_GDR_LEVEL=3  # 启用 GPU Direct RDMA
fi
```

**4. 启动训练（使用 IB 网络地址）**

```bash
# 节点0
bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh 4 0 10.100.1.2 29500 8

# 节点1
bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh 4 1 10.100.1.2 29500 8
```

### 方案 B: 使用 RDMA_CM (推荐，性能最佳)

**优点：**
- 最佳性能（原生 RDMA）
- 不需要 IP 配置

**缺点：**
- 配置复杂
- 需要确保 RDMA 驱动正确安装

#### 配置步骤

**1. 检查 RDMA 驱动**

```bash
# 检查 RDMA 设备
rdma link

# 预期输出：
# 1/1: mlx5_0/1: state ACTIVE physical_state LINK_UP
```

**2. 配置 NCCL 使用 RDMA**

```bash
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
export NCCL_NET_GDR_LEVEL=3
export NCCL_IB_CUDA_SUPPORT=1
export NCCL_IB_GID_INDEX=3  # 使用 RoCE v2
```

**3. 使用原有的以太网地址启动**

```bash
# 仍然使用以太网 IP 做 bootstrap
# NCCL 会自动使用 RDMA 做数据传输
bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh 4 0 10.96.11.2 29500 8
```

## 集成到现有脚本

### 修改 `sft_qwen25_7b_textcot_userprompt.sh`

在 NCCL 配置部分添加 IB 检测和自动配置：

```bash
# NCCL configuration
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,ENV

if [ "$NNODES" -eq 1 ]; then
    echo "Single-node training"
    export NCCL_IB_DISABLE=1
    export NCCL_P2P_LEVEL=NVL
else
    echo "Multi-node training"

    # 检测 InfiniBand 是否可用
    if command -v ibstat &> /dev/null && ibstat | grep -q "State: Active"; then
        echo "✓ InfiniBand detected and active"

        # 检查是否配置了 IPoIB
        if ip addr show ibp41s0 | grep -q "inet "; then
            echo "✓ IPoIB configured, using InfiniBand"
            export NCCL_IB_DISABLE=0  # 启用 IB
            export NCCL_SOCKET_IFNAME=ibp  # 使用 IB 接口
            export NCCL_IB_HCA=^  # 自动检测所有 IB 设备
            export NCCL_NET_GDR_LEVEL=3  # 启用 GPU Direct
            export NCCL_IB_CUDA_SUPPORT=1
        else
            echo "⚠ IPoIB not configured, falling back to Ethernet"
            export NCCL_IB_DISABLE=1
            export NCCL_SOCKET_IFNAME=^lo,docker,virbr,veth,br-,flannel,cni,enp,ib
        fi
    else
        echo "⚠ InfiniBand not available, using Ethernet"
        export NCCL_IB_DISABLE=1
        export NCCL_SOCKET_IFNAME=^lo,docker,virbr,veth,br-,flannel,cni,enp,ib
    fi

    export NCCL_NET_GDR_LEVEL=0
    export NCCL_IGNORE_DISABLED_P2P=1
fi

export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0
```

## 验证 InfiniBand 是否生效

### 查看 NCCL 日志

训练开始后，查看日志：

```bash
grep "NCCL INFO" logs/train_node0_*.log | grep -E "Using|NET"
```

**使用以太网（当前）：**
```
NCCL INFO Using network Socket
NCCL INFO NET/Socket : Using [0]bond0:10.96.11.2<0>
```

**使用 InfiniBand（优化后）：**
```
NCCL INFO Using network IB
NCCL INFO NET/IB : Using [0]mlx5_0:1 [RoCE]
NCCL INFO NET/IB : Using GPU Direct RDMA
```

### 监控带宽使用

```bash
# 以太网
watch -n 1 'ethtool -S bond0 | grep bytes'

# InfiniBand
watch -n 1 'cat /sys/class/infiniband/mlx5_0/ports/1/counters/*_bytes'
```

## 性能对比实测

### 基准测试

可以使用 NCCL Tests 进行基准测试：

```bash
# 安装 NCCL Tests
git clone https://github.com/NVIDIA/nccl-tests.git
cd nccl-tests
make MPI=1 MPI_HOME=/usr/lib/x86_64-linux-gnu/openmpi

# 以太网测试
export NCCL_IB_DISABLE=1
mpirun -np 16 --hostfile hostfile ./build/all_reduce_perf -b 1G -e 4G -f 2

# InfiniBand 测试
export NCCL_IB_DISABLE=0
mpirun -np 16 --hostfile hostfile ./build/all_reduce_perf -b 1G -e 4G -f 2
```

**预期结果对比：**

| 数据大小 | 以太网带宽 | InfiniBand 带宽 | 加速比 |
|---------|-----------|----------------|--------|
| 1 GB | 2-3 GB/s | 30-40 GB/s | **10-15x** |
| 2 GB | 2-3 GB/s | 35-45 GB/s | **12-18x** |
| 4 GB | 2-3 GB/s | 38-48 GB/s | **15-20x** |

## 常见问题排查

### 1. InfiniBand 链路未激活

```bash
ibstat
# State: Down  ← 问题

# 检查物理连接
# 检查交换机配置
# 联系网络管理员
```

### 2. NCCL 仍使用以太网

```bash
# 检查日志
grep "Using network" logs/*.log

# 如果看到 "Using network Socket"
# 检查：
echo $NCCL_IB_DISABLE  # 应该是 0
echo $NCCL_IB_HCA  # 应该有值
```

### 3. GPU Direct 未启用

```bash
# 检查驱动支持
cat /sys/class/infiniband/mlx5_0/device/gpu_direct_rdma/enabled
# 应该是 1

# 如果是 0，需要安装 GPU Direct RDMA 驱动
# https://github.com/Mellanox/nv_peer_memory
```

## 成本效益分析

### 时间成本

假设训练一个 epoch 需要：
- **以太网**: 10 小时
- **InfiniBand**: 7 小时（30% 提升）

**每个 epoch 节省**: 3 小时

### 经济效益

假设：
- GPU 成本: $2/小时/卡
- 32 卡训练
- 训练 10 个 epochs

**节省成本：**
```
3 小时/epoch × 10 epochs × 32 卡 × $2/小时 = $1,920
```

**如果只需要配置 IPoIB（免费），ROI 立即回本！**

## 建议行动方案

### 立即可行（推荐）

1. **验证 IB 硬件状态**
   ```bash
   ibstat
   ```

2. **配置 IPoIB（需要管理员权限）**
   ```bash
   sudo ip addr add 10.100.1.X/24 dev ibp41s0
   ```

3. **测试 IB 连通性**
   ```bash
   ping 10.100.1.Y
   ```

4. **修改训练脚本启用 IB**

5. **运行小规模测试验证性能**

### 长期优化（可选）

1. **配置原生 RDMA** (最佳性能)
2. **调优 NCCL 参数**
3. **部署 UFM (Unified Fabric Manager)** 监控 IB 网络

## 总结

### 性能提升预期

| 场景 | 以太网 | InfiniBand | 提升 |
|-----|--------|-----------|------|
| **带宽** | 10 Gbps | 200 Gbps | **20x** |
| **延迟** | 20 μs | 0.8 μs | **25x** |
| **训练速度** | baseline | +30-50% | **1.3-1.5x** |

### 值得吗？

**绝对值得！** 特别是：
- ✅ 硬件已存在（4个 IB 接口）
- ✅ 配置成本低（只需配置 IP）
- ✅ 性能提升显著（30-50%）
- ✅ 可以节省大量 GPU 时间

**下一步：** 联系网络管理员配置 IPoIB，然后按本文档进行测试。

---

**创建时间**: 2025-12-18
**作者**: Claude Code
