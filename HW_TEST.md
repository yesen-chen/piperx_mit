# PiperX MIT 真机测试指令书

适用：AgileX PiperX，硬件 H-V1.2-1，固件 S-V1.8-8，官方夹爪（AGX gripper）。
代码：`/home/yesen/cys/agent_robot/piperx_mit`。本文件可以直接交给协助测试的 AI。

## 0. 给协助 AI 的硬性规则

1. **绝不调用 `disable()`、`electronic_emergency_stop()`，也不要用官方 SDK 的失能/急停脚本。** 在这台臂上它们会让臂直接坠落。
2. 所有程序的退出路径（Ctrl-C、故障、超速、反馈丢失）都会自动切成 **MOVE J 在当前实测位姿保持**。看到 `MOVE J hold` 就说明臂已经被位置环接住，属正常。
3. 不要修改 `piperx_mit/arm.py` 里的安全逻辑或 `Limits` 默认值来"让测试通过"。参数要调整时，先把现象和日志汇报给人。
4. 每个测试只由人按 Enter 或 Ctrl-C 来推进，AI 不要自动连续跑多个真机命令。
5. 每一步都要把终端的完整输出和生成的日志路径（`~/piperx_logs/mit/*.npz`）记下来，填到第 9 节的汇报模板里。

## 1. 环境准备（每次上电后）

```bash
sudo ip link set can0 down 2>/dev/null
sudo ip link set can0 up type can bitrate 1000000
cd /home/yesen/cys/agent_robot/piperx_mit
PY=/home/yesen/piper_sdk/.venv/bin/python
```

双臂时不要用上面的 `can0`，改用第 9 节的固定命名 `can_left` / `can_right`。

先做离线自检（不接臂也能跑，约 1 分钟，应显示 `Ran 24 tests ... OK`）：

```bash
$PY -m unittest discover -s tests
$PY -m piperx_mit.feel spring --fake --duration 3
```

上电前的物理检查：

- 臂周围约 0.8 m 内没有障碍物；桌面在下方垫一块软垫（泡沫或折叠毛巾）。
- 示教灯必须熄灭。灯灭后 V1.8.8 仍常报 `ctrl_mode=2`（示教控制权），这是正常的，可以进 MIT。只有灯还亮着（正在拖动）时程序才会拒绝。
- 急停按钮放在手边。**只有在真要切断电源时才拍下**，拍下就是断电，臂会掉，所以拍之前一只手要托住臂。
- 人站在臂的侧面，不要站在臂的正下方或正前方。

起始位姿：用上位机或官方 demo 把臂摆到一个"中间姿态"，肘部抬起、离桌面至少 20 cm，例如大约 `[0, 60, -60, 0, 30, 0]` 度。之后每个测试都从这种位姿开始。

## 2. T1 弹簧保持（spring）

目的：确认 MIT 模式能接管，重力前馈加低刚度弹簧能把臂稳稳托住，而且臂是"软"的。

```bash
$PY -m piperx_mit.feel spring --duration 60
```

操作：

1. 启动后 30 秒不要碰臂，观察终端里每 0.5 秒打印的 `dq_from_entry deg`。
2. 用一根手指轻推末端约 3–5 cm 后松开，看它回到原位。依次推上下、左右、前后三个方向。
3. 按 Ctrl-C。

通过标准：

- 不碰时所有关节偏移都在 ±1° 以内。
- 推的时候手感明显是软弹簧，松手后回到原位附近（±1°），没有持续振荡。
- summary 里的 `trip/exit` 是 `operator stop`，退出后臂停在原位（MOVE J 保持），没有下坠。

出现问题时：

- 某个关节偏移持续增大：记下关节号和偏移方向，继续做 T3（重力辨识）。
- 振荡：记下哪个关节在振；可用 `--kd` 把阻尼加大一点再试，例如 `--kd 0.8,1.5,1.2,0.4,0.4,0.3`。

## 3. T2 漂浮（float，几乎没有弹簧，只有重力前馈）

目的：检查 CAD 重力模型准不准。模型准的话，臂会"悬停"，用手可以轻松推着走。

```bash
$PY -m piperx_mit.feel float --duration 40
```

在 3 个位姿各做一次：中间姿态；前伸姿态（J2 约 90°、J3 约 -40°）；高抬姿态（J2 约 30°、J3 约 -90°）。每次都先把臂摆好再启动。

操作：启动后手放在末端下方约 5 cm 处（不要接触）观察 20 秒；再用手推着末端慢慢移动一段，松手。

记录：summary 中的 `final offset from entry` 和 `max |offset|`，以及肉眼看到的漂移方向。

通过标准：20 秒内漂移小于 5°，而且是缓慢的（几度每秒以内）。如果某个方向明显下坠，说明需要做 T3。即使漂移很快，dq_trip（3 rad/s）也会触发 MOVE J 保持；如果真的触发了，记下 trip_reason。

## 4. T3 自动负载辨识（gravity_id）

目的：自动测出末端负载（夹爪、相机、软爪）的质量和质心，存成 tool 文件，供之后所有程序使用。

```bash
$PY -m piperx_mit.gravity_id --tool gripper
```

- 程序会以当前位姿为中心，自动走 14 个位姿：J2 ±14°，J3 ±17°，腕部 J4、J5、J6 也会大幅转动（最大约 ±35°/±30°/±90°）。按 Enter 之前确认这个范围内是空的。
- 全过程约 2–4 分钟。中途任何异常按 Ctrl-C，臂会 MOVE J 停住。
- 结束后会打印：

```text
payload vs official gripper: m=+0.0xx kg  com(link6)=[...] m
rms CAD only [...] N m
rms fit      [...] N m
feedback sign [...]  needed/feedback [...]
saved .../piperx_mit/tools/gripper.json
```

- 如果出现 `WARNING: residual >0.15 N m`，照样记录下来，不要重跑多次，先汇报。

交叉验证（可选，用电机力矩反馈和 MOVE J 测一遍，结果存成另一个名字，用来对比）：

```bash
$PY -m piperx_mit.gravity_id --tool gripper_movej --method movej
```

辨识后用新 tool 重做 T2（`--tool gripper` 就是刚保存的文件）。漂移应该明显变小。

## 5. T4 掉帧测试（dropout）

目的：搞清楚上位机停发 MIT 帧时，V1.8.8 固件会怎样（保持、放松，还是下坠），决定之后看门狗怎么设计。

准备：臂摆到**低位姿**，末端离软垫约 10 cm；一只手放在末端下方随时准备托住。

```bash
$PY -m piperx_mit.feel dropout
```

程序会依次停发 0.1 s、0.5 s、2 s，每次停发前都要按 Enter。每次打印 `max move during gap` 和 `max move incl. 1.5 s after`。如果 0.5 s 那次已经明显下坠（超过 5°），2 s 那次就按 Ctrl-C 跳过。

记录：三次的数值，以及肉眼观察（臂是保持不动、慢慢松开，还是立即下坠）。

## 6. T5 刚度扫描（为 server 选默认增益）

server 当前的默认增益是 `kp=[20,30,25,10,6,4]`、`kd=[1.0,1.5,1.2,0.4,0.3,0.2]`。用 spring 模式试 2–3 档：

```bash
$PY -m piperx_mit.feel spring --kp 20,30,25,10,6,4 --kd 1.0,1.5,1.2,0.4,0.3,0.2
$PY -m piperx_mit.feel spring --kp 40,60,50,15,10,6 --kd 1.5,2.5,2.0,0.6,0.4,0.3
```

每档：静止 10 秒，然后轻推末端、松手。记录手感（软或硬），有没有振荡、嗡嗡声或发热，以及 summary 里的 `spring saturation ticks`。

选最硬、但又不振荡的那一档作为 server 的 `--kp/--kd`。

## 7. T6 YAM 兼容 server 加客户端

终端 A（server 常驻，负责保持臂）：

```bash
$PY -m piperx_mit.server --tool gripper --port 11333
# 如果 T5 选了别的增益：加上 --kp ... --kd ...
```

终端 B（模拟 ENPIRE 客户端，30 Hz 正弦）：

```bash
$PY -m piperx_mit.client_check --port 11333 --joint 1 --amp-deg 5
$PY -m piperx_mit.client_check --port 11333 --joint 2 --amp-deg 5
$PY -m piperx_mit.client_check --port 11333 --joint 5 --amp-deg 10
```

检查项：

1. 每次结束会打印 `tracking |error|`。被驱动的关节 max 应在约 2° 以内，其余关节在 0.5° 以内。
2. 客户端退出或被 Ctrl-C 之后，臂继续保持原位（server 仍然在 MIT 保持）。
3. 夹爪映射：在终端 B 跑下面这段，确认 1.0 是全开、0.0 是全闭。如果全开时的实测宽度不是 0.1 m，重启 server 时加 `--gripper-max-m 0.07`（或实际值）：

```bash
$PY -c "
import portal,numpy as np,time
c=portal.Client('127.0.0.1:11333'); q=np.asarray(c.get_joint_pos().result(),float)
for g in (1.0,0.0,0.5):
    q[6]=g; c.command_joint_pos(q).result(); time.sleep(2)
    print(g, c.get_observations().result()['gripper_pos'])
"
```

4. 在终端 A 按 Ctrl-C，应打印 `MOVE J hold at measured pose`，臂不动。

## 8. T7 腕部相机和软爪（硬件装好后再做）

每换一次末端硬件，就做一次辨识，生成对应的 tool 文件，之后所有命令都加 `--tool 名称`：

```bash
$PY -m piperx_mit.gravity_id --tool gripper_d405   # 装好 D405 和支架后
$PY -m piperx_mit.gravity_id --tool softfinger     # 换上 TPU 软爪后
$PY -m piperx_mit.feel float --tool gripper_d405   # 验证
$PY -m piperx_mit.server --tool gripper_d405 ...
```

预期：D405 加支架的质量大约是 +0.07 到 +0.12 kg，质心偏向相机一侧。相机的 USB 线要固定好，避免线缆拉扯被当成负载。

## 9. T8 双臂（两只 PiperX，各接一个 USB-CAN）

布局和 ENPIRE / ASPIRE 的双臂 YAM 一致，每只臂一个独立进程：

| | CAN 名 | server 端口 | tool 文件 |
|---|---|---|---|
| 左臂 | `can_left` | 11333 | `tools/gripper_d405_left.json` |
| 右臂 | `can_right` | 11334 | `tools/gripper_d405_right.json` |

所有命令加 `--side left` 或 `--side right`，就会自动用上表的 CAN 名、端口和 tool。显式传的 `--channel/--port/--tool` 仍然优先。

### 9.1 固定 CAN 名字

两个 USB-CAN 插上后，系统给的 `can0/can1` 顺序不固定，必须按 USB 口固定命名：

```bash
bash /home/yesen/piper_sdk/piper_sdk/find_all_can_port.sh
# 输出类似：Interface can0 is connected to USB port 3-1.1:1.0
```

把两个 bus-info 填进 `can_muti_activate.sh` 的 `USB_PORTS`（建议复制一份到自己的目录再改）：

```bash
USB_PORTS["<左臂的 bus-info>"]="can_left:1000000"
USB_PORTS["<右臂的 bus-info>"]="can_right:1000000"
```

然后执行它，确认 `ip -brief link show type can` 里出现 `can_left`、`can_right`，状态 UP。之后 USB-CAN 不要换插口；换了就重新查 bus-info。

**核对左右**：只给左臂上电，跑 `$PY -m piperx_mit.park --side left`，在 Enter 之前看打印的关节角是不是左臂的当前姿态，然后 Ctrl-C。右臂同样核对一次。

### 9.2 每只臂单独辨识重力

两只臂末端一样，但本体 CAD 残差不同，所以每只臂各做一次 T3，不共用 `gripper_d405.json`。一次只做一只臂，另一只臂保持现状、不在扫掠范围内：

```bash
$PY -m piperx_mit.gravity_id --side left     # 写 tools/gripper_d405_left.json
$PY -m piperx_mit.feel float --side left --duration 40
$PY -m piperx_mit.gravity_id --side right    # 写 tools/gripper_d405_right.json
$PY -m piperx_mit.feel float --side right --duration 40
```

通过标准与 T3 / T3' 相同。还没辨识的那一侧，`feel` 和 `server` 会直接报错 `tool file ... not found`，这是有意的：不会拿错的 tool 去开臂。

### 9.3 双臂 server 加客户端

终端 A 和终端 B 各开一只臂（增益沿用单臂调好的那组）：

```bash
$PY -m piperx_mit.server --side left \
  --kp 20,22,16,10,6,4 --kd 1.0,0.8,0.6,0.4,0.3,0.2
$PY -m piperx_mit.server --side right \
  --kp 20,22,16,10,6,4 --kd 1.0,0.8,0.6,0.4,0.3,0.2
```

终端 C：

```bash
$PY -m piperx_mit.client_check --both --joint 1 --amp-deg 5 --duration 10
$PY -m piperx_mit.client_check --both --joint 2 --amp-deg 5 --duration 10
```

`--both` 分三段：只动左臂、只动右臂、两臂一起动，每段 `--duration` 秒。被驱动的一侧打印 `tracking`，另一侧打印 `idle hold`。

检查项：

1. `tracking` 的 max 与单臂 T6 相当（被驱动关节约 2° 以内）。
2. `idle hold` 只有静态重力偏差（J2/J3 不超过约 1°），而且不随另一只臂的正弦变化。如果闲置的那只臂跟着动，说明 CAN 名接反或串线，立刻停下检查 9.1。
3. 两臂一起动时不卡顿、没有嗡声加重。

### 9.4 独立性

1. 两个 server 都在跑时，在终端 B 按 Ctrl-C：右臂打印 `MOVE J hold at measured pose`，不掉。
2. 左臂不受影响：`client_check --side left --joint 1 --amp-deg 5` 仍然正常跟踪。
3. 重新启动右臂 server，`client_check --both` 再跑一段，确认能恢复。

## 10. 汇报模板（每项都复制终端输出）

```text
T1 spring: 静止偏移 / 推回情况 / 振荡? / trip_reason / log 路径
T2 float x3: 每个位姿的 final offset、max offset、漂移方向
T3 gravity_id: m、com、rms CAD only、rms fit、feedback sign、needed/feedback、有无 WARNING
T3' (重做 T2): 漂移对比
T4 dropout: 0.1/0.5/2 s 的 max move，肉眼现象
T5 刚度: 每档手感、振荡、saturation ticks，选定的 kp/kd
T6 server: 各关节 tracking error、断开后是否保持、夹爪 1.0/0.0 对应的实测宽度
T8 双臂: 两个 bus-info 与 can_left/can_right 对应、左右各自 gravity_id 结果、--both 三段的 tracking 和 idle hold、Ctrl-C 一侧后另一侧是否仍正常
异常: 任何 SERVO STOPPED / trip_reason 原文
```

## 附：常见现象

| 现象 | 含义 / 处理 |
|---|---|
| `actively teaching` | 示教灯还亮着或正在复现轨迹；关灯后再试。灯灭但 `ctrl_mode=2` 是正常的 |
| `not all joints enabled` | 用上位机或官方 demo 使能后重试（只用使能，不要失能） |
| `expected firmware S-V1.8-8` | 固件不对，停下来汇报 |
| `no new joint feedback` | CAN 掉线：检查线缆和 `ip -details link show can0` |
| `J? speed ... > 3.0` | 超速保护触发，已切到 MOVE J 保持，记录当时在做什么 |
| `servo stopped` 后 server 拒绝命令 | 设计如此：Ctrl-C 后重启 server |
