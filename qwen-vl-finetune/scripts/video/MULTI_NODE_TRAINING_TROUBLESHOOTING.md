# 多节点训练 NCCL 网络配置问题排查与解决

## 问题背景

在配置 Qwen2.5-VL 多节点分布式训练时，遇到 NCCL 网络通信错误，导致节点间无法正常通信。

## 错误现象

### 错误 1: 尝试连接 IPv6 地址失败
```
torch.distributed.DistBackendError: NCCL error
ncclSystemError: System call failed or device error
Last error:
socketStartConnect: Connect to fe80::5aa2:e103:a:bb4%enp157s0f0np0<32803> failed : Network is unreachable
```

### 错误 2: 尝试连接 localhost 失败
```
socketStartConnect: Connect to 127.0.0.1<52081> failed : Software caused connection abort
```

### 错误 3: 找不到 socket 接口
```
Bootstrap : no socket interface found
```

## 问题原因分析

### 1. 网络拓扑结构
系统存在多种网络接口：
- **bond0**: 10.96.11.x/24 (绑定接口，用于主通信网络)
- **bond1**: 10.97.128.x/24 (绑定接口，备用网络)
- **enp25s0f0np0, enp25s0f1np1**: 物理接口（在 bond 下，无 IP，但有 IPv6 link-local 地址）
- **ibp41s0, ibp92s0, ibp170s0, ibp218s0**: InfiniBand 接口（有 IPv6 link-local 地址）
- **lo**: loopback (127.0.0.1)
- **docker, virbr, veth, br-, flannel, cni**: 虚拟接口

### 2. NCCL 接口选择问题

**问题 A: Bond 接口不被 NCCL 直接识别**
- 当指定 `NCCL_SOCKET_IFNAME=bond0` 时，NCCL 报错找不到 socket 接口
- 原因：bond0 是虚拟绑定接口，NCCL 可能无法直接使用

**问题 B: NCCL 自动选择了不合适的接口**
- 单机训练时选择了 loopback (127.0.0.1)
- 多机训练时物理接口的 IPv6 link-local 地址被选中
- IPv6 link-local 地址在跨节点通信时不可达

**问题 C: 排除列表不完整**
- 最初的排除列表没有包含 `lo` (loopback)
- 没有排除 `enp` (物理以太网) 和 `ib` (InfiniBand) 接口
- 这些接口有 IPv6 地址但不能用于多节点通信

### 3. NCCL 接口选择优先级

NCCL 的接口选择逻辑：
1. 如果设置了 `NCCL_SOCKET_IFNAME`，按指定的接口/模式匹配
2. 否则自动检测所有网络接口
3. 优先选择第一个可用的接口

当使用排除模式 `^xxx` 时，NCCL 会排除匹配的接口，使用剩余的接口。

## 解决方案

### 最终配置策略

**核心思路：使用排除法，让 NCCL 自动选择合适的接口**

```bash
# 单节点训练
if [ "$NNODES" -eq 1 ]; then
    export NCCL_IB_DISABLE=1
    export NCCL_P2P_LEVEL=NVL
    # 不设置 NCCL_SOCKET_IFNAME，使用 localhost loopback

# 多节点训练
else
    export NCCL_IB_DISABLE=1  # 禁用 InfiniBand
    export NCCL_SOCKET_IFNAME=^lo,docker,virbr,veth,br-,flannel,cni,enp,ib
    export NCCL_NET_GDR_LEVEL=0  # 禁用 GPU Direct RDMA
    export NCCL_IGNORE_DISABLED_P2P=1
fi

# 通用优化
export NCCL_P2P_DISABLE=0  # 启用 P2P
export NCCL_SHM_DISABLE=0  # 启用共享内存
export NCCL_DEBUG=INFO  # 启用调试日志
export NCCL_DEBUG_SUBSYS=INIT,NET,ENV
```

### 排除接口说明

| 排除的接口 | 原因 |
|-----------|------|
| `lo` | loopback，只能单机使用 |
| `docker, virbr, veth, br-, flannel, cni` | Docker/Kubernetes 虚拟网络接口 |
| `enp` | 物理以太网接口（在 bond 下，有 IPv6 但不可用） |
| `ib` | InfiniBand 接口（有 IPv6 link-local，跨节点不可达） |

### 保留的接口

排除上述接口后，剩余可用的接口：
- **bond0** (10.96.11.x) - 主通信网络
- **bond1** (10.97.128.x) - 备用网络
- **br0** - 可能的桥接接口

NCCL 会根据 `MASTER_ADDR` 自动选择同一子网的接口。

## 完整配置脚本

配置已集成到 `sft_qwen25_7b_textcot_userprompt.sh`，关键部分：

```bash
#!/bin/bash

# 参数解析
NNODES=${1:-${NNODES:-1}}
NODE_RANK=${2:-${NODE_RANK:-0}}
MASTER_ADDR=${3:-${MASTER_ADDR:-"127.0.0.1"}}
MASTER_PORT=${4:-${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}}
NPROC_PER_NODE=${5:-${NPROC_PER_NODE:-8}}

# 多节点配置验证
if [ "$NNODES" -gt 1 ] && [ "$MASTER_ADDR" == "127.0.0.1" ]; then
    echo "ERROR: Multi-node training requires a valid MASTER_ADDR!"
    echo "Usage: bash $0 <nnodes> <node_rank> <master_addr> <master_port> <nproc_per_node>"
    echo "Example:"
    echo "  Node 0: bash $0 2 0 10.96.11.2 29500 8"
    echo "  Node 1: bash $0 2 1 10.96.11.2 29500 8"
    exit 1
fi

# NCCL 配置（见上述配置策略）
...

# 启动训练
torchrun --nproc_per_node=${NPROC_PER_NODE} \
         --nnodes=${NNODES} \
         --node_rank=${NODE_RANK} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args} 2>&1 | tee ${log_file}
```

## 使用方法

### 单机训练（8卡）
```bash
cd /path/to/qwen-vl-finetune
bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh
```

### 多机训练（4节点，每节点8卡，共32卡）

**节点 0 (10.96.11.2 - 主节点):**
```bash
bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh 4 0 10.96.11.2 29500 8
```

**节点 1 (10.96.11.6):**
```bash
bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh 4 1 10.96.11.2 29500 8
```

**节点 2 (10.96.11.10):**
```bash
bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh 4 2 10.96.11.2 29500 8
```

**节点 3 (10.96.11.14):**
```bash
bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh 4 3 10.96.11.2 29500 8
```

### 参数说明

| 参数位置 | 参数名 | 说明 | 示例 |
|---------|--------|------|------|
| $1 | nnodes | 总节点数 | 4 |
| $2 | node_rank | 当前节点编号（从0开始） | 0, 1, 2, 3 |
| $3 | master_addr | 主节点IP地址（所有节点必须相同） | 10.96.11.2 |
| $4 | master_port | 通信端口（所有节点必须相同） | 29500 |
| $5 | nproc_per_node | 每节点GPU数量 | 8 |

**重要提示：**
- 所有节点的 `NNODES`, `MASTER_ADDR`, `MASTER_PORT` 必须完全一致
- 只有 `NODE_RANK` 不同（0, 1, 2, ...）
- `MASTER_ADDR` 必须是主节点的真实IP，不能是 127.0.0.1

## 验证与调试

### 1. 查看 NCCL 选择的接口

在日志中搜索：
```bash
grep "NCCL INFO Bootstrap : Using" logs/train_node*.log
```

**期望输出（多节点）：**
```
NCCL INFO Bootstrap : Using bond0:10.96.11.X<0>
```

**错误输出（需要修复）：**
```
NCCL INFO Bootstrap : Using lo:127.0.0.1<0>  # 使用了 loopback
NCCL INFO Bootstrap : Using ibp41s0:fe80::...  # 使用了 IPv6
```

### 2. 检查网络连通性

在开始训练前，验证节点间网络连通：
```bash
# 在从节点上 ping 主节点
ping -c 3 10.96.11.2

# 检查端口是否可达
nc -zv 10.96.11.2 29500
```

### 3. 查看详细的 NCCL 日志

如果遇到问题，增加调试级别：
```bash
export NCCL_DEBUG=TRACE
export NCCL_DEBUG_SUBSYS=ALL
```

### 4. 常见错误排查

| 错误现象 | 可能原因 | 解决方法 |
|---------|---------|----------|
| Connection refused | 主节点未启动或端口错误 | 确认主节点已启动，检查端口号 |
| Network is unreachable | 使用了 IPv6 或错误的接口 | 检查 NCCL_SOCKET_IFNAME 配置 |
| Software caused connection abort | 连接到 localhost 而非主节点 | 检查 MASTER_ADDR 是否正确 |
| Bootstrap : no socket interface found | 指定的接口不存在或不可用 | 使用排除法而非指定特定接口 |

## 日志文件

训练日志保存在：
```
./checkpoints/video/{run_name}/logs/train_node{RANK}_{timestamp}.log
```

每个节点有独立的日志文件，便于问题排查。

## 性能优化（可选）

### 启用 InfiniBand（如果可用且配置正确）

```bash
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA=ibp41s0,ibp92s0,ibp170s0,ibp218s0
```

**注意：** 仅在 InfiniBand 网络配置正确时启用。

### 启用 GPU Direct RDMA（需要 InfiniBand）

```bash
export NCCL_NET_GDR_LEVEL=3
```

## 参考资料

- [NCCL Environment Variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)
- [PyTorch Distributed Training](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [DeepSpeed Multi-Node Training](https://www.deepspeed.ai/getting-started/#multi-node-training)

## 历史问题记录

### 2025-12-18
- **问题**: 多节点训练时 NCCL 尝试连接 IPv6 地址失败
- **原因**: 物理接口和 InfiniBand 接口的 IPv6 link-local 地址被 NCCL 选中
- **解决**: 在 NCCL_SOCKET_IFNAME 中排除 `enp` 和 `ib` 接口
- **状态**: ✅ 已解决

---

**文档创建时间**: 2025-12-18
**最后更新**: 2025-12-18
**维护者**: Claude Code
