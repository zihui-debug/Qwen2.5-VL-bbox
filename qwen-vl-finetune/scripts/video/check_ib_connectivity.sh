#!/bin/bash

# InfiniBand 连通性检查脚本
# 用于检查两个节点间的 IB 通信能力

echo "=========================================="
echo "InfiniBand 连通性检查"
echo "=========================================="
echo ""

# 当前节点信息
CURRENT_HOST=$(hostname)
CURRENT_IP=$(hostname -I | awk '{print $1}')
echo "当前节点: $CURRENT_HOST ($CURRENT_IP)"
echo ""

# 步骤 1: 检查 InfiniBand 硬件
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "步骤 1/6: 检查 InfiniBand 硬件状态"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if ! command -v ibstat &> /dev/null; then
    echo "❌ 错误: ibstat 命令不存在"
    echo "   请安装: sudo apt-get install infiniband-diags"
    exit 1
fi

echo "IB 设备列表:"
ibstat -l
echo ""

# 检查每个设备的状态
IB_DEVICES=$(ibstat -l)
if [ -z "$IB_DEVICES" ]; then
    echo "❌ 未检测到 InfiniBand 设备"
    exit 1
fi

ALL_ACTIVE=true
for device in $IB_DEVICES; do
    echo "检查设备: $device"
    STATE=$(ibstat $device | grep "State:" | awk '{print $2}')
    RATE=$(ibstat $device | grep "Rate:" | awk '{print $2}')

    if [ "$STATE" == "Active" ]; then
        echo "  ✓ 状态: $STATE"
        echo "  ✓ 速率: $RATE Gbps"
    else
        echo "  ❌ 状态: $STATE (未激活)"
        ALL_ACTIVE=false
    fi
    echo ""
done

if [ "$ALL_ACTIVE" = false ]; then
    echo "⚠️  警告: 部分 IB 设备未激活，可能影响通信"
    echo ""
fi

# 步骤 2: 检查 IB 接口 IP 配置
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "步骤 2/6: 检查 IB 接口 IP 配置"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

IB_INTERFACES=$(ip link show | grep "ibp" | cut -d: -f2 | tr -d ' ')

if [ -z "$IB_INTERFACES" ]; then
    echo "❌ 未找到 IB 网络接口 (ibp*)"
    exit 1
fi

echo "IB 网络接口:"
HAS_IPV4=false
HAS_IPV6_GLOBAL=false

for iface in $IB_INTERFACES; do
    echo ""
    echo "接口: $iface"
    echo "  状态: $(ip link show $iface | grep -o "state [A-Z]*" | awk '{print $2}')"

    # 检查 IPv4
    IPV4=$(ip -4 addr show $iface | grep "inet " | awk '{print $2}')
    if [ -n "$IPV4" ]; then
        echo "  ✓ IPv4: $IPV4"
        HAS_IPV4=true
        IB_IPV4=$IPV4
        IB_IFACE=$iface
    else
        echo "  ❌ 没有 IPv4 地址"
    fi

    # 检查 IPv6
    IPV6_LINK=$(ip -6 addr show $iface | grep "inet6 fe80" | awk '{print $2}')
    IPV6_GLOBAL=$(ip -6 addr show $iface | grep "inet6" | grep -v "fe80" | awk '{print $2}')

    if [ -n "$IPV6_LINK" ]; then
        echo "  ⚠️  IPv6 Link-Local: $IPV6_LINK (仅本地链路)"
    fi

    if [ -n "$IPV6_GLOBAL" ]; then
        echo "  ✓ IPv6 Global: $IPV6_GLOBAL"
        HAS_IPV6_GLOBAL=true
    fi
done

echo ""
if [ "$HAS_IPV4" = false ] && [ "$HAS_IPV6_GLOBAL" = false ]; then
    echo "❌ 错误: IB 接口没有可用于跨节点通信的 IP 地址"
    echo ""
    echo "需要配置 IPoIB (IP over InfiniBand):"
    echo "  示例命令 (需要 root 权限):"
    echo "  sudo ip addr add 10.100.1.X/24 dev ibp41s0"
    echo "  sudo ip link set ibp41s0 up"
    echo ""
    echo "或者配置 IPv6 Global 地址:"
    echo "  sudo ip -6 addr add 2001:db8:100::X/64 dev ibp41s0"
    exit 1
else
    echo "✓ 发现可用的 IP 配置"
fi

# 步骤 3: 检查 RDMA 支持
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "步骤 3/6: 检查 RDMA 支持"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if command -v rdma &> /dev/null; then
    echo "✓ RDMA 工具已安装"
    echo ""
    echo "RDMA 链路状态:"
    rdma link
    echo ""
else
    echo "⚠️  rdma 命令不可用"
    echo "   安装: sudo apt-get install rdma-core"
fi

# 检查 RDMA 设备
if [ -d "/sys/class/infiniband" ]; then
    echo "RDMA 设备:"
    for dev in /sys/class/infiniband/*; do
        dev_name=$(basename $dev)
        echo "  - $dev_name"

        # 检查 GPU Direct RDMA 支持
        if [ -f "$dev/device/gpu_direct_rdma/enabled" ]; then
            GDR_STATUS=$(cat $dev/device/gpu_direct_rdma/enabled 2>/dev/null || echo "未知")
            if [ "$GDR_STATUS" == "1" ]; then
                echo "    ✓ GPU Direct RDMA: 已启用"
            else
                echo "    ⚠️  GPU Direct RDMA: 未启用"
            fi
        fi
    done
else
    echo "⚠️  未找到 RDMA 设备"
fi

# 步骤 4: 测试节点间连通性
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "步骤 4/6: 测试节点间连通性"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# 读取目标节点
if [ -z "$1" ]; then
    echo "请指定目标节点 IP 地址作为参数"
    echo "用法: $0 <target_ip>"
    echo ""
    echo "示例:"
    echo "  在 10.96.11.11 上执行: $0 10.96.11.12"
    echo "  在 10.96.11.12 上执行: $0 10.96.11.11"
    exit 1
fi

TARGET_IP=$1
echo "目标节点: $TARGET_IP"
echo ""

# 测试以太网连通性
echo "测试以太网连通性 (通过 bond0):"
if ping -c 3 -W 2 $TARGET_IP > /dev/null 2>&1; then
    LATENCY=$(ping -c 3 $TARGET_IP | tail -1 | awk '{print $4}' | cut -d'/' -f2)
    echo "  ✓ 以太网连通正常"
    echo "  平均延迟: ${LATENCY}ms"
else
    echo "  ❌ 以太网连通失败"
    echo "  请检查网络配置和防火墙"
    exit 1
fi

echo ""

# 如果有 IPoIB，测试 IB 连通性
if [ "$HAS_IPV4" = true ]; then
    echo "检测到 IPoIB 配置，尝试获取目标节点的 IB IP..."

    # 假设 IB 和以太网 IP 的映射关系
    # 例如: 10.96.11.11 -> 10.100.1.11
    #       10.96.11.12 -> 10.100.1.12

    # 提取最后一位
    LAST_OCTET=$(echo $TARGET_IP | cut -d'.' -f4)

    # 尝试几种常见的 IB 网段
    IB_SUBNETS="10.100.1 172.16.1 192.168.100"

    TARGET_IB_IP=""
    for subnet in $IB_SUBNETS; do
        TEST_IP="${subnet}.${LAST_OCTET}"
        echo "尝试 IB IP: $TEST_IP"

        if timeout 2 ping -c 1 -W 1 $TEST_IP > /dev/null 2>&1; then
            TARGET_IB_IP=$TEST_IP
            echo "  ✓ 找到目标节点的 IB IP: $TARGET_IB_IP"
            break
        fi
    done

    if [ -n "$TARGET_IB_IP" ]; then
        echo ""
        echo "测试 InfiniBand 连通性:"
        if ping -c 3 -W 2 $TARGET_IB_IP > /dev/null 2>&1; then
            IB_LATENCY=$(ping -c 3 $TARGET_IB_IP | tail -1 | awk '{print $4}' | cut -d'/' -f2)
            echo "  ✓ IB 连通正常"
            echo "  平均延迟: ${IB_LATENCY}ms"
            echo ""
            echo "延迟对比:"
            echo "  以太网: ${LATENCY}ms"
            echo "  IB:     ${IB_LATENCY}ms"

            # 计算提升
            IMPROVEMENT=$(echo "scale=1; $LATENCY / $IB_LATENCY" | bc)
            echo "  IB 延迟降低: ${IMPROVEMENT}x"
        else
            echo "  ❌ IB 连通失败"
            echo "  可能原因:"
            echo "  1. 目标节点未配置 IPoIB"
            echo "  2. IB 网络配置不正确"
            echo "  3. IB 交换机配置问题"
        fi
    else
        echo "  ⚠️  未找到目标节点的 IB IP 地址"
        echo "  请手动指定: $0 <ethernet_ip> <ib_ip>"
    fi
fi

# 步骤 5: IB 带宽测试
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "步骤 5/6: IB 带宽测试 (可选)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if command -v ib_write_bw &> /dev/null; then
    echo "✓ ib_write_bw 工具已安装"
    echo ""
    echo "要进行带宽测试，请按以下步骤操作:"
    echo ""
    echo "1. 在目标节点 ($TARGET_IP) 上启动服务端:"
    echo "   ib_write_bw"
    echo ""
    echo "2. 在本节点上启动客户端:"
    if [ -n "$TARGET_IB_IP" ]; then
        echo "   ib_write_bw $TARGET_IB_IP"
    else
        echo "   ib_write_bw <target_ib_ip>"
    fi
    echo ""
    echo "预期带宽:"
    echo "  - HDR IB (200 Gbps): ~22000 MB/sec"
    echo "  - EDR IB (100 Gbps): ~11000 MB/sec"
    echo "  - FDR IB (56 Gbps):  ~6000 MB/sec"
else
    echo "⚠️  ib_write_bw 未安装"
    echo "   安装: sudo apt-get install perftest"
    echo ""
    echo "手动测试带宽:"
    echo "  节点1: ib_write_bw"
    echo "  节点2: ib_write_bw <node1_ib_ip>"
fi

# 步骤 6: NCCL 配置建议
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "步骤 6/6: NCCL 配置建议"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [ "$HAS_IPV4" = true ]; then
    echo "✓ 可以使用 InfiniBand 进行多节点训练"
    echo ""
    echo "推荐的 NCCL 配置:"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "export NCCL_IB_DISABLE=0"
    echo "export NCCL_SOCKET_IFNAME=$IB_IFACE"
    echo "export NCCL_IB_HCA=^"  # 自动检测所有 IB 设备
    echo "export NCCL_NET_GDR_LEVEL=3"
    echo "export NCCL_IB_CUDA_SUPPORT=1"
    echo "export NCCL_DEBUG=INFO"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    echo "启动训练时使用 IB 网络 IP:"
    if [ -n "$TARGET_IB_IP" ]; then
        IB_MASTER=$(echo $TARGET_IB_IP | cut -d'.' -f1-3).$(echo $TARGET_IP | cut -d'.' -f4)
        echo "  bash script.sh 2 0 $IB_MASTER 29500 8  # 节点0"
        echo "  bash script.sh 2 1 $IB_MASTER 29500 8  # 节点1"
    fi
else
    echo "⚠️  需要先配置 IPoIB 才能使用 InfiniBand"
    echo ""
    echo "配置步骤 (需要 root 权限):"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "# 在 10.96.11.11 上:"
    echo "sudo ip addr add 10.100.1.11/24 dev ibp41s0"
    echo "sudo ip link set ibp41s0 up"
    echo ""
    echo "# 在 10.96.11.12 上:"
    echo "sudo ip addr add 10.100.1.12/24 dev ibp41s0"
    echo "sudo ip link set ibp41s0 up"
    echo ""
    echo "# 测试连通性:"
    echo "ping 10.100.1.12  # 从 .11 ping .12"
    echo "ping 10.100.1.11  # 从 .12 ping .11"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
fi

echo ""
echo "=========================================="
echo "检查完成"
echo "=========================================="
