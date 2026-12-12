# PiperX MIT 真机测试指令书

适用：AgileX PiperX，硬件 H-V1.2-1，固件 S-V1.8-8，官方夹爪（AGX gripper）。
代码：`/home/yesen/cys/agent_robot/piperx_mit`。本文件可以直接交给协助测试的 AI。

## 0. 给协助 AI 的硬性规则

1. **绝不调用 `disable()`、`electronic_emergency_stop()`，也不要用官方 SDK 的失能/急停脚本。** 在这台臂上它们会让臂直接坠落。
2. 所有程序的退出路径（Ctrl-C、故障、超速、反馈丢失）都会自动切成 **MOVE J 在当前实测位姿保持**。看到 `MOVE J hold` 就说明臂已经被位置环接住，属正常。
3. 不要修改 `piperx_mit/arm.py` 里的安全逻辑或 `Limits` 默认值来"让测试通过"。参数要调整时，先把现象和日志汇报给人。
4. 每个测试只由人按 Enter 或 Ctrl-C 来推进，AI 不要自动连续跑多个真机命令。
5. 每一步都要把终端的完整输出和生成的日志路径（`~/piperx_logs/mit/*.npz`）记下来，填到第 12 节的汇报模板里。
6. 跑任何离线/排练命令前先确认 11333/11334 端口上有没有真机 server（`ss -ltnp | grep 1133`）。离线排练只用 `--fake --port 2133x` 和 `enpire_check --offline`。

## 1. 环境准备（每次上电后）

```bash
sudo ip link set can0 down 2>/dev/null
sudo ip link set can0 up type can bitrate 1000000
cd /home/yesen/cys/agent_robot/piperx_mit
PY=/home/yesen/piper_sdk/.venv/bin/python
```

双臂时不要用上面的 `can0`，改用第 9 节的固定命名 `can_left` / `can_right`。

先做离线自检（不接臂也能跑，约 2 分钟，应显示 `Ran 59 tests ... OK`；站点模型的测试需要 `mujoco mink daqp scipy pyyaml`，ENPIRE 开关的测试还需要 ENPIRE 已打 0002 补丁和 `tyro`，没装时会跳过）：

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

## 10. T9 站点模型与 ENPIRE（双臂运动学）

模型由配置生成，不要手改 XML：

- `station/piperx_dual.yaml`：两臂底座位姿（`base_xyz` m、`base_rpy_deg`）、每侧 tool 名、hover 关节角、相机位姿。
- `piperx_mit/tools/<tool>.json` 的 `tcp` 段：TCP 相对法兰（link6）的 `xyz`/`rpy_deg`、夹爪全开宽度 `gripper_max_m`、来源 `source`（`flange` 没有偏移 / `urdf` 推算 / `measured` 实测）。
- 改完任何一项都要重新生成：`$PY -m piperx_mit.build_station`。它写 `models/piperx_station.xml` 和 `models/piperx_poses.json`，XML 头部注释记录了用的底座位姿、tool、TCP 偏移和来源。

坐标系约定（所有打印都带标签）：

| 名字 | 含义 |
|---|---|
| `flange` | link6 法兰，固件 `get_flange_pose` 报的就是它，基座坐标系 |
| `grasp` / `tcp(...)` | `<side>_grasp_site` = 法兰 × tool.tcp，ENPIRE 的末端位姿和 IK 目标，站点世界坐标系 |
| 世界坐标系 | x 向前（朝桌面），y 向左，z 向上，原点与 YAM 站点一致 |

### 10.1 FK 核对（只读，不动臂）

`fk_check` 只监听 CAN，不使能、不发命令。臂由 server 拿着或处在 MOVE J 保持时都可以跑。

```bash
$PY -m piperx_mit.fk_check --side right
$PY -m piperx_mit.fk_check --side left
```

在 3 个差别大的位姿各跑一次（用 server + client，或上位机 MOVE J 摆好）。看 `flange model-fw` 一行：

- `|dp|` 应小于约 5 mm，`dR` 小于约 1°。
- 更大说明模型和固件的连杆参数不一致，停下来汇报三组输出。

### 10.2 TCP 尺子核对

1. 夹爪闭合，跑 `fk_check --side right --watch`。
2. 用尺子量法兰面到两指尖中点的距离，和 tool 文件 `tcp.xyz` 的 z（当前 URDF 推算值 0.1425 m）比较。
3. 差别大于 5 mm 时，把实测值写进 tool json 的 `tcp.xyz`，`tcp.source` 改成 `"measured"`，重新 `build_station`。
4. 换指尖时：新建一个 tool 文件（重力辨识 + `tcp` 段），在 yaml 里改 tool 名，重新生成。

### 10.3 量底座位姿和碰指尖核对

1. 卷尺量两臂底座中心（base_link 原点，底座安装面中心）相对一个桌面参考点的位置，以及两臂的朝向。写进 yaml 的 `base_xyz` / `base_rpy_deg`，`base_source: tape`，重新 `build_station`。
2. 碰指尖核对：两个 server 都开着；人手扶着两只臂（float 或低刚度 spring），让两臂闭合的指尖碰在同一点。然后跑：

   ```bash
   $PY -m piperx_mit.fk_check --both
   ```

   `grasp left-right |d|` 应小于约 10 mm。换 2～3 个碰点再看。超过时先查 y 方向间距和 yaw，调 yaml 后重新生成，再核对。

### 10.4 ENPIRE 环境

一次性准备（ENPIRE 已打补丁时跳过 apply）：

```bash
cd /home/yesen/cys/agent_robot
git -C third_party/ENPIRE apply ../../piperx_mit/enpire/0001-robot-poses-override.patch
git -C third_party/ENPIRE apply ../../piperx_mit/enpire/0002-station-delta-ee-switches.patch
source piperx_mit/enpire/env.sh
```

- 0001 只增加一个开关：设置 `ENPIRE_ROBOT_POSES_JSON` 时，用 PiperX 的 reset（全 0 折叠位）和 hover 位姿替换 YAM 的值；不设置时行为不变。
- 0002 给 delta-EE 加两个开关（改的是 `YamRealEnv` / `YamSimEnv` 本身，采集、策略、`enpire_check` 走同一套逻辑）。不设置时与 YAM 完全一致。`env.sh` 会设好：
  - `ENPIRE_DELTA_EE_SEED=command`：reset 结束时，delta 累加器种在 **reset 指令关节** 的 FK 上，而不是实测 FK。PiperX 在 hover 静态下垂约 10 mm；种在实测上时，策略第一段就会把目标压到下垂高度，且之后不会恢复。
  - `ENPIRE_RIGHT_FIXTURE_Z_REANCHOR=0`：关闭 YAM 右臂的夹具重锚（z 从下往上折返时把指令 z 对齐到实测）。PiperX 没有这套夹具，重锚会把下垂抄进指令，右臂 z 段会掉约 11 mm。
- 采集和策略的启动脚本必须先 `source piperx_mit/enpire/env.sh`。`enpire_check` 在连接前检查补丁和这两个变量，不对就直接退出。
- 右臂还没装 D405，ENPIRE 的相机列表里不能有 `right`，否则启动报 `No MuJoCo camera for logical camera 'right'`。
- 离线排练（不接臂，用 21333/21334 端口，绝不占用真机端口）：

  ```bash
  $PY -m piperx_mit.server --side left  --fake --port 21333
  $PY -m piperx_mit.server --side right --fake --port 21334 --tool gripper_right
  $PY -m piperx_mit.enpire_check --offline --yes --mode cartesian --move both
  ```

### 10.5 分模式真机验证

两个 server 都要在跑（ENPIRE 一定会连两个端口）。先只动右臂，左臂可以是真机 server（只做保持），也可以用 `--fake` server 代替。

`enpire_check` 的流程，每一步都等人按 Enter：

1. 连接时 ENPIRE 发 `kp=kd=0`，两只臂进入 float（只有重力前馈）。手扶住。
2. reset 到 hover（约 0.3 rad/s 的插值）。
3. 执行下面某一种模式的动作。

```bash
$PY -m piperx_mit.enpire_check --mode joint     --move right --joint 1 --amp 5
$PY -m piperx_mit.enpire_check --mode cartesian --move right --amp 0.02
$PY -m piperx_mit.enpire_check --mode delta_ee  --move right --amp 0.02
```

各模式的检查项：

- `joint`：`max |q - q_cmd|` 与 T6 相当（约 2° 内）。
- `cartesian`：grasp_site 沿世界 x、y、z 依次 ±2 cm。
  - `max tracking error` 应小于约 10 mm；`static tcp offset` 是静态重力偏差。
  - 目测方向：x 向前、y 向左、z 向上。
- `delta_ee`：沿 x、y、z 各平移一个来回，再绕世界 z 转 ±10°。
  - `back at start?` 的 `dp` 应在几 mm 内（与 cartesian 的 tracking 同量级）。
  - 开头打印的 `delta_ee seed after reset` 里，`commanded_mm` 应等于 hover 指令位姿（不是 `measured_mm`）；每段结束后的 `commanded_mm` 也应回到 hover，右臂 z 段之后不应下移约 11 mm。这两点由 0002 开关保证（见 10.4）。
  - 目测转动绕竖直轴。
- 右臂三种模式都通过后，左臂重复一次，最后 `--move both`。

Ctrl-C 只停止发送，server 保持最后的目标；要退出时再在各自 server 终端按 Ctrl-C（MOVE J 保持）。

## 11. T10 cuRobo（ENPIRE 和 ASPIRE 的运动规划）

`build_station` 同时生成 `models/curobo_root/`，ENPIRE 的 portal 规划器和 ASPIRE 的 cuRobo 服务（`model=yam_real`）都读它。名字沿用 YAM（`left_joint1..6`、`left_grasp` 等），两边都不用改代码：

- `station_physics_fixed_fingers.urdf`：双臂 URDF，`base_link` = 左臂底座 = 世界坐标系；`<side>_grasp` 与 MuJoCo 的 `<side>_grasp_site` 是同一个点；手指固定在全开；有 `table:` 时带 `play_table` 盒子。
- `curobo/yam_dual_isaacsim_physics_fixed_fingers.yml`：cuRobo v1 配置（碰撞球、自碰撞忽略表、`retract_config` = hover）。
- `curobo/piperx_dual_segmentation_spheres.yml`：ASPIRE 从深度点云里抠掉机械臂用的细球。
- `piperx_station.xml` 带同一套碰撞球和桌面盒子，ENPIRE 用它做 MuJoCo 碰撞复核（只检查臂-臂、臂-桌面）。

### 11.1 量桌面（一次性）

在世界坐标系（左臂底座 base_link 原点，x 向前、y 向左、z 向上）里量：

- `top_z`：桌面高度。底座就装在桌面上时约为 0；底座下面有垫块时为负值。
- `x_range` / `y_range`：桌面在 x、y 方向的范围（m）。两臂底座都要在范围内，右臂底座在 y ≈ -0.574。
- `thickness`：随便填 0.05 即可（只影响盒子往下延伸多少）。

把 `station/piperx_dual.yaml` 里注释掉的 `table:` 段打开、填值，`source: tape`，然后：

```bash
$PY -m piperx_mit.build_station
$PY -m unittest tests.test_curobo_description
```

生成器把盒子顶面放在 `top_z - 5 mm`，底座的碰撞球不会因此算成"已经撞桌"。

### 11.2 一次性准备

```bash
cd /home/yesen/cys/agent_robot
git -C third_party/ASPIRE apply ../../piperx_mit/aspire/0001-curobo-station-config-paths.patch
source piperx_mit/enpire/env.sh
cd piperx_mit
```

- ASPIRE 补丁（基于 fa00f0e）：`CAP_HARNESS_CUROBO_YAM_REAL_CONFIG` 指向仓库外的配置时，URDF 相对配置文件解析；新增 `CAP_HARNESS_CUROBO_YAM_REAL_SEGMENTATION_SPHERES`。不设置时与 YAM 完全一致。
- `env.sh` 现在还设置 `ENPIRE_YAM_MODEL_ROOT` 和上面两个 ASPIRE 变量。启动 ENPIRE portal 规划器（8611）或 ASPIRE cuRobo 服务（8118）之前都要先 source。
- `curobo_check` 用 `$PY` 跑，规划器各自在自己的 venv 里作为子进程启动：ENPIRE 的 `third_party/ENPIRE/.venv`（torch + cuRobo v0.8）、ASPIRE 的 `third_party/ASPIRE/.venv-curobo`。它按 `--model` 设置上面所有变量（默认 `models/piperx_station.xml`），环境里已有不同的值时会覆盖并打印 `overrides`。

### 11.3 离线 GPU 检查（不接臂，AI 也可以跑）

```bash
$ENPY -m piperx_mit.curobo_check --offline enpire   # portal 规划器开在 28611
$ENPY -m piperx_mit.curobo_check --offline aspire   # 用 ASPIRE 的 .venv-curobo 起服务在 28118
```

每条应为 `[ok ]`，最后一行 `ALL OK`。检查内容：

- hover 出发，每只臂 TCP 沿世界 x/y/z 各 ±5 cm，双臂同时上抬、同时向内：规划成功；规划结果在 MuJoCo 模型里复算，终点误差 < 5 mm / 3°，全程在 servo 关节限位内、无接触，不该动的臂不动。
- TCP 目标在桌面下 2 cm：必须拒绝（没量桌面时跳过，最后会提示）。
- 两只 TCP 越过中线交叉：必须拒绝（ENPIRE 由 MuJoCo 复核拒绝，ASPIRE 由 cuRobo 自碰撞拒绝），或者规划出无接触的路径。
- ASPIRE 额外测 `/ik`。ASPIRE 自身的 `/ik` 带点云时会报 500（YAM 配置也一样，是 ASPIRE 的问题），所以 `/ik` 不带点云；`/plan` 带桌面点云。

### 11.4 真机（人来跑，每段 Enter）

前提：T9 全部通过；两个 server 都在跑；11.3 两条都 `ALL OK`；桌面已量。规划器启动约 20 s。

先用 fake server 排练一遍（21333/21334，不占真机端口）：

```bash
$PY -m piperx_mit.server --side left  --fake --port 21333
$PY -m piperx_mit.server --side right --fake --port 21334 --tool gripper_right
$ENPY -m piperx_mit.curobo_check --real --rehearse --yes --move both
```

真机顺序，先右臂，再左臂，最后双臂：

```bash
$ENPY -m piperx_mit.curobo_check --real --move right
$ENPY -m piperx_mit.curobo_check --real --move left
$ENPY -m piperx_mit.curobo_check --real --move both
```

流程：

1. 连接（两臂进 float）→ reset 到 hover（0.3 rad/s）。
2. 先做"只规划不执行"的探测：桌面下 2 cm、双臂交叉（只有 `--move both` 做）。应打印 `refused ... as expected; nothing sent`。
3. 依次做 ±3 cm 的 x/y/z 移动（`--move both` 是上抬和向内），每段之后规划回 hover。每段先打印规划结果和模型里的终点误差，按 Enter 才执行；轨迹重新按 ≤ 0.3 rad/s 插值，用 `joint_position` 发给 ENPIRE。
4. 规划失败或模型复核不通过时，不执行并退出。

检查项：

- 每段执行后的 `|d|` 应与 T9 的静态下垂同量级（约 10 mm，主要在 z）。明显更大时停下汇报。
- 目测方向：x 向前、y 向左、z 向上；双臂段两臂同时动。
- 全程离桌面、离另一只臂都有明显距离。

Ctrl-C 只停止发送，server 保持最后的目标。

## 12. 汇报模板（每项都复制终端输出）

```text
T1 spring: 静止偏移 / 推回情况 / 振荡? / trip_reason / log 路径
T2 float x3: 每个位姿的 final offset、max offset、漂移方向
T3 gravity_id: m、com、rms CAD only、rms fit、feedback sign、needed/feedback、有无 WARNING
T3' (重做 T2): 漂移对比
T4 dropout: 0.1/0.5/2 s 的 max move，肉眼现象
T5 刚度: 每档手感、振荡、saturation ticks，选定的 kp/kd
T6 server: 各关节 tracking error、断开后是否保持、夹爪 1.0/0.0 对应的实测宽度
T8 双臂: 两个 bus-info 与 can_left/can_right 对应、左右各自 gravity_id 结果、--both 三段的 tracking 和 idle hold、Ctrl-C 一侧后另一侧是否仍正常
T9 模型: fk_check 三个位姿的 flange |dp|/dR、尺量 TCP 与 tcp.xyz、卷尺底座值、碰指尖 |d|、enpire_check 三种模式各侧的输出和目测方向
T10 cuRobo: 桌面量值、两条 --offline 的完整输出、--real right/left/both 每段的 |d| 和目测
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
