# 为什么多节点训练时 NCCL 无法使用 IPv6 Link-Local 地址

## TL;DR (简短回答)

NCCL **可以**使用 IPv6，但我们遇到的问题是系统使用了 **IPv6 Link-Local 地址** (`fe80::/10`)，这种地址只能在同一个二层网络（同一个交换机）内使用，无法跨节点通信。

## 详细解释

### IPv6 地址类型

IPv6 有多种地址类型，特性完全不同：

| 地址类型 | 前缀 | 示例 | 作用域 | 可否跨节点 |
|---------|------|------|--------|-----------|
| **Link-Local** | fe80::/10 | fe80::5aa2:e103:a:bb4 | 仅本地链路（二层网络） | ❌ 不可以 |
| **Unique Local** | fc00::/7, fd00::/8 | fd12:3456::1 | 私有网络（类似 IPv4 的 192.168.x.x） | ✅ 可以 |
| **Global Unicast** | 2000::/3 | 2001:db8::1 | 全球互联网 | ✅ 可以 |

### 我们遇到的情况

查看错误日志：
```
socketStartConnect: Connect to fe80::5aa2:e103:a:bb4%enp157s0f0np0<50025> failed : Network is unreachable
```

关键信息：
- **fe80::** - 这是 Link-Local 前缀
- **%enp157s0f0np0** - 必须指定网络接口（Zone ID）

### Link-Local 地址的限制

#### 1. 只能在同一个二层网络使用

**二层网络 = 同一个物理交换机内，不经过路由器**

```
[节点A] ----\                    /---- [节点C]
             [交换机A]   [路由器]   [交换机B]
[节点B] ----/                    \---- [节点D]
```

- 节点 A 和 B 可以通过 Link-Local 地址通信（同一交换机）
- 节点 A 和 C **不能**通过 Link-Local 地址通信（跨路由器）

#### 2. 必须指定网络接口

Link-Local 地址在所有接口上都可能重复，因此必须指定接口：
```bash
# 正确
ping6 fe80::5aa2:e103:a:bb4%enp157s0f0np0

# 错误 - 不知道从哪个接口发送
ping6 fe80::5aa2:e103:a:bb4
```

#### 3. 不同节点的接口名称可能不同

```
节点1: fe80::1%enp157s0f0np0
节点2: fe80::2%enp25s0f0np0   # 接口名称不同！
```

即使两个节点连接在同一交换机上，接口名称的差异也会导致问题。

### 为什么我们的环境有这个问题

#### 查看系统的 IPv6 地址

```bash
ip -6 addr show
```

输出示例：
```
19: enp25s0f0np0: <BROADCAST,MULTICAST,SLAVE,UP,LOWER_UP> mtu 1500
    inet6 fe80::5aa2:e103:a:bb4/64 scope link    # ← Link-Local，只能本地

9: bond0: <BROADCAST,MULTICAST,MASTER,UP,LOWER_UP> mtu 1500
    inet 10.96.11.2/24 scope global              # ← IPv4，全局可用
    # 没有 IPv6 global 地址！
```

**问题所在：**
1. 物理接口（enp25s0f0np0）只有 Link-Local IPv6 地址
2. Bond 接口（bond0）只有 IPv4 地址
3. **没有配置 IPv6 Global 或 Unique Local 地址**

#### NCCL 的接口选择逻辑

当 NCCL 扫描可用接口时：

```
可用接口列表：
1. lo (127.0.0.1)          - IPv4 loopback
2. bond0 (10.96.11.2)      - IPv4 global ✓
3. bond1 (10.97.128.2)     - IPv4 global ✓
4. enp25s0f0np0 (fe80::...)  - IPv6 link-local ✗
5. ibp41s0 (fe80::...)     - IPv6 link-local ✗
```

如果我们没有正确配置排除规则，NCCL 可能会选择物理接口的 IPv6 link-local 地址，导致：
- **单机训练**：可能可以工作（同一个"本地链路"）
- **多机训练**：失败（跨越路由器或不同交换机）

### 如果我们有 IPv6 Global 地址会怎样？

假设我们配置了 IPv6 Global 地址：

```bash
# 在 bond0 上配置 IPv6
ip -6 addr add 2001:db8:1::2/64 dev bond0
```

此时接口状态：
```
9: bond0: <BROADCAST,MULTICAST,MASTER,UP,LOWER_UP>
    inet 10.96.11.2/24 scope global
    inet6 2001:db8:1::2/64 scope global    # ← 全局 IPv6
```

那么：
- ✅ NCCL 可以使用这个 IPv6 地址进行多节点通信
- ✅ 不需要指定接口名称
- ✅ 可以跨路由器、跨交换机

### 实际测试

#### 测试 1: Link-Local 地址无法跨节点

```bash
# 在节点1上
ping6 -c 3 fe80::5aa2:e103:7:ae84%ibp92s0

# 如果节点2在不同的二层网络
# 结果: Network is unreachable ❌
```

#### 测试 2: Global 地址可以跨节点

```bash
# 如果有配置 IPv6 global 地址
ping6 -c 3 2001:db8:1::6

# 结果: 64 bytes from 2001:db8:1::6: icmp_seq=1 ttl=64 time=0.5 ms ✓
```

## 为什么不使用 IPv6？

在我们的环境中，有以下原因：

### 1. 没有配置全局 IPv6 地址
- 只有物理接口的自动生成的 Link-Local 地址
- Bond 接口和 Bridge 接口没有 IPv6 配置

### 2. 网络基础设施可能不支持
- 需要网络管理员配置 IPv6 路由
- 需要 DHCPv6 或手动分配 IPv6 地址段
- 可能需要更新交换机/路由器配置

### 3. IPv4 已经足够
- 现有的 IPv4 网络 (10.96.11.x) 工作正常
- 不需要额外的复杂性

### 4. 避免双栈复杂性
- 同时支持 IPv4 和 IPv6 会增加配置复杂度
- 可能导致意外的路由选择问题

## NCCL 对 IPv6 的支持

### NCCL 完全支持 IPv6

NCCL 从很早的版本就支持 IPv6，包括：
- IPv6 Global Unicast 地址 ✅
- IPv6 Unique Local 地址 ✅
- IPv6 Link-Local 地址 ⚠️ (仅同一二层网络)

### 相关环境变量

```bash
# NCCL 没有专门的"禁用 IPv6"选项
# 但可以通过接口选择来控制

# 方法1: 指定只使用有 IPv4 的接口
export NCCL_SOCKET_IFNAME=bond0,bond1

# 方法2: 排除只有 IPv6 link-local 的接口
export NCCL_SOCKET_IFNAME=^lo,enp,ib

# NCCL 会自动选择接口上的 IPv4 地址
```

## 解决方案对比

### 方案 A: 配置 IPv6 Global 地址（不推荐）

**优点：**
- 可以使用 IPv6 的现代特性
- 更大的地址空间

**缺点：**
- 需要网络管理员配置
- 增加复杂度
- 可能需要更新网络设备
- 调试困难

**配置示例：**
```bash
# 在所有节点上配置 IPv6
ip -6 addr add 2001:db8:1::2/64 dev bond0  # 节点1
ip -6 addr add 2001:db8:1::6/64 dev bond0  # 节点2
ip -6 addr add 2001:db8:1::10/64 dev bond0 # 节点3

# 配置 NCCL
export NCCL_SOCKET_IFNAME=bond0
# NCCL 会自动使用 IPv6 地址
```

### 方案 B: 只使用 IPv4（推荐，已采用）

**优点：**
- 简单可靠
- 无需额外配置
- 与现有网络兼容

**缺点：**
- 无

**配置（我们的方案）：**
```bash
export NCCL_SOCKET_IFNAME=^lo,docker,virbr,veth,br-,flannel,cni,enp,ib
# 排除只有 link-local IPv6 的接口
# 保留有 IPv4 的 bond 接口
```

## 技术细节：为什么排除 enp 和 ib 接口

### 查看接口详情

```bash
# 物理接口（在 bond 下）
ip addr show enp25s0f0np0
19: enp25s0f0np0: <BROADCAST,MULTICAST,SLAVE,UP,LOWER_UP>
    link/ether xx:xx:xx:xx:xx:xx brd ff:ff:ff:ff:ff:ff
    inet6 fe80::5aa2:e103:a:bb4/64 scope link  # ← 只有 link-local
    # 没有 inet (IPv4) ！

# InfiniBand 接口
ip addr show ibp41s0
23: ibp41s0: <BROADCAST,MULTICAST,UP,LOWER_UP>
    link/infiniband xx:xx:xx:...
    inet6 fe80::5aa2:e103:a:bb4%ibp41s0/64 scope link  # ← 只有 link-local
    # 没有 inet (IPv4) ！
```

### NCCL 的选择逻辑

如果不排除这些接口：

```python
# NCCL 内部逻辑（伪代码）
interfaces = scan_all_interfaces()
# interfaces = ['lo', 'bond0', 'enp25s0f0np0', 'ibp41s0', ...]

for iface in interfaces:
    addresses = get_addresses(iface)
    # enp25s0f0np0: ['fe80::5aa2:e103:a:bb4']

    if addresses:
        selected = addresses[0]  # 选择第一个地址
        # 选择了 IPv6 link-local！

        try:
            connect_to_peer(selected)
        except NetworkError:
            # Network is unreachable!
            # 因为是 link-local，无法跨节点
```

排除后：
```python
interfaces = ['bond0', 'bond1']  # 只有这些有 IPv4
for iface in interfaces:
    addresses = get_addresses(iface)
    # bond0: ['10.96.11.2']  ← IPv4

    selected = addresses[0]
    connect_to_peer(selected)  # 成功！
```

## 总结

### 问题本质

不是 "NCCL 无法识别 IPv6"，而是：
1. **系统只有 Link-Local IPv6 地址**（fe80::/10）
2. **Link-Local 地址无法跨节点使用**（设计限制）
3. **NCCL 错误地选择了这些地址**

### 解决方案

**排除只有 Link-Local IPv6 的接口**，强制使用有 IPv4 的接口：
```bash
export NCCL_SOCKET_IFNAME=^lo,docker,virbr,veth,br-,flannel,cni,enp,ib
```

### 如果想使用 IPv6

需要配置 **IPv6 Global** 或 **Unique Local** 地址：
```bash
# 在所有节点配置 IPv6
ip -6 addr add 2001:db8:1::X/64 dev bond0

# 或使用 DHCPv6
dhclient -6 bond0

# 然后 NCCL 可以正常使用 IPv6
```

## 参考资料

- [RFC 4291: IPv6 Addressing Architecture](https://tools.ietf.org/html/rfc4291)
- [RFC 4007: IPv6 Scoped Address Architecture](https://tools.ietf.org/html/rfc4007)
- [NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html)

---

**创建时间**: 2025-12-18
**作者**: Claude Code
