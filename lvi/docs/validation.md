# 配置准备与精度验收

## 私有工作区

本工程使用已校正、按曝光切包的 ROS 2 SQLite 数据。常规回放共用 [config/default.yaml](../config/default.yaml) 中的算法参数。公开的 [config/sensors/](../config/sensors/) 只包含示例传感器输入，可用于构建和离线检查。实测回放会拒绝示例标定。

本页命令从**合并仓库根目录 `LPLI-SLAM/`** 执行。先按[定位说明](../README.md#工作目录)设置 `LVI_WORK`、`LVI_LOCAL`、`LVI_BUILD` 和 `LVI_VENV`，在同一个 Bash 终端操作。所有标定、输入、构建及输出均保留在仓库外的 `$LVI_WORK`。

### 准备一个传感器 JSON

每个需要回放的站点填写一个 `$LVI_WORK/private-profiles/<site>.json`。站点名为 `lab`、`oxford`、`uzh` 或 `indoor02`。下面只复制 LAB 示例，已有同名文件或旧版目录时保留原件。要运行下文的 Oxford 示例，可改用 `site=oxford` 再执行一次。

```bash
site=lab
profiles="$LVI_WORK/private-profiles"
mkdir -p "$profiles"
if [[ ! -e "$profiles/$site.json" && ! -e "$profiles/$site" ]]; then
    cp "lvi/config/sensors/$site.json" "$profiles/$site.json"
fi
```

编辑私有副本，保留模板的四个顶层字段。真实图像应已去畸变，内参须匹配校正后的分辨率，两个焦距均须为正。

| 顶层字段 | 需要核对的内容 |
|---|---|
| `calibration` | 对应旧版 `calibration.json` 的完整内容。填写 `T_BL`、`T_BC`、`T_CL`、`intrinsics`、`imu_sample_variance` 等。将 `dataset` 改为真实数据集名，确认所有示例值均已替换后把 `example_only` 设为 `false`。 |
| `camera` | `width`、`height` 为像素宽高，`fps` 为相机帧率，均为正整数。 |
| `lidar` | `scan_line`、`scan_rate`、`timestamp_unit` 为扫描线数、扫描频率和时间单位。线数和频率为正整数，线数不超过 128。示例中的时间单位 3 代表纳秒。 |
| `imu` | 为原生滤波提供正且有限的 `acc_cov`、`gyr_cov`、`b_acc_cov`、`b_gyr_cov`。单独核对 `calibration.imu_sample_variance` 所用的单位与采样约定。 |

机体、相机、雷达分别记为 B、C、L。`T_AB` 将 B 系中的列向量变换到 A 系。外参为 4 × 4 齐次矩阵，平移为米，须满足 `T_BC × T_CL = T_BL`。相机内参按 `[fx, fy, cx, cy]` 排列，单位为像素。原生滤波和局部 BA 分别读取噪声参数。检查 IMU 轴向、采样频率、噪声单位和时间偏移。回放要求输入已完成时间校正。程序能检查数值一致性，实际安装关系仍需按设备标定确认。详见[输入契约](architecture.md#输入契约)。

### 导入旧版六文件标定

已有旧标定时，可以沿用 `$LVI_WORK/private-profiles/<site>/` 下的 `calibration.json`、`camera.yaml`、`calib_3_cam0-1-camchain-imucam.yaml`、`base-dense.yaml`、`guide.yaml` 和 `fast.yaml`。**同一站点的目录和同名 JSON 不能同时存在**。切换格式时先将旧副本保存在导入目录以外。常规组装只从旧文件提取设备信息，等待窗口、抽样步长、体素、线特征和观测权重均由默认算法提供。

### 组装与核对

按[构建说明](../README.md#从源码构建)给 `materialize.py` 传入 `--profiles "$LVI_WORK/private-profiles"` 并编译。重复组装时换用新的 `LVI_LOCAL` 和 `LVI_BUILD`。启动参数中的站点名保持不变。回放读取私有组装树中的 `config/default.yaml` 和 `config/sensors/<site>.json`，在 `$RUN/launch/` 生成[七份运行配置](architecture.md#默认算法和运行配置)。

常规回放可先在 `base-dense.yaml` 核对 40 ms 联合等待、匹配步长 5、盲区 0.5 m 和 0.50 / 0.10 m 两种体素，再在 `guide.yaml` 核对 ELSED 梯度 70 和关键帧最小线长 35 px。在 `$RUN/manifest.json` 核对点、线信息倍率 96、局部 BA 开关和回环模式。实测时连同本次输入与程序版本保存这些文件，避免下次组装覆盖对照条件。

## 分层验证

1. 在仓库根目录运行 `bash lvi/scripts/check.sh`，检查来源摘要、敏感路径、外部依赖篡改拒绝、位姿评测、语法及合成标定。合并仓库的 GitHub Actions 还会编译和测试独立回环后端，安装依赖需要联网。
2. 按定位说明调用 `$LVI_LOCAL/scripts/build.sh` 构建。CTest 覆盖优化预算、边缘化数学、曝光预测与 IMU 缺口、里程计协方差、线支持、Python 策略、锁定依赖、原生协方差、异常标定、合成回环、点注销、只读树协议和两种 ROS 位姿输入。
3. 独占回放资源，保持相同程序设置、CPU 负载、数据包、词典和标定，先短片再全程。每次使用全新目录。要求退出码 0、完整结束标记和 `verify_run.py` 通过。记录图像数、状态数、预测覆盖、视觉点线贡献、BA 接受数和时延。并发回放可能导致缓存积压或滤波异常。遇到 invalid posterior 或 raw scan lease rejected 时保留失败日志，不要关闭保护或给不完整轨迹评分。
4. 使用离线参考轨迹检查误差。native_states.csv 是 ESIKF 原始结果，realtime_states.csv 是独立实时输出。默认关闭局部 BA 时不生成 realtime_states.csv，使用 native_states.csv。闭环轨迹需要单独的参考系和验收。

## 回放稳定性

`verify_run.py` 默认检查结构和数据一致性，并输出实际 BA 模式、视觉初始化后连续缺失点线残差的最长曝光段、地图插入和后验延迟峰值、回环图与发布版本。额外雷达包不计入曝光帧数。若求解器状态与配置不符，或关闭 BA 时有局部修正输出，验收会失败。普通通过只表示日志满足这些检查。

已知有重访的完整序列可增加 `--require-loop`，明确要求至少有一次图提交。若项目已有连续无视觉支持帧数的容许值，可用 `--max-visual-gap N` 指定上限。两者只用于验收，不改变运行门限。短片段或没有重访的序列不适合强制要求闭环。

下面假设已在 `$LVI_LOCAL` 组装并构建带 Oxford 真实标定的版本，`$LVI_WORK/inputs/oxford/full.db3` 是有重访的完整序列。沿用[启动和验收](../README.md#启动和验收)的回放环境。

```bash
export BAG="$LVI_WORK/inputs/oxford" VOCAB="$LVI_WORK/inputs/ORBvoc.txt"
export RUN="$LVI_WORK/runs/oxford-loop"
bash "$LVI_LOCAL/scripts/replay.sh" oxford "$BAG" "$VOCAB" "$RUN" --loop on
python3 -B "$LVI_LOCAL/scripts/verify_run.py" "$RUN" --require-loop
```

单独比较 BA 开关时，保持回环选项、标定、数据和构建一致，第二次显式传入 `--local-ba on` 并换用新的 RUN。对齐相同曝光比较原生位姿，重复性与真值精度分开报告。

## 位姿工具

从同一次标定和时钟关系得到**事先同步到估计时刻、已转到同一物体测点**的真值 CSV。列为 stamp_ns、px、py、pz、qx、qy、qz、qw，位置单位米，四元数实部最后。所有时间为整数纳秒。允许真值是估计轨迹的子集，两个估计文件的时刻必须逐一相等。下面假设已用相同的 Oxford 输入分别完成基准和候选两轮回放，将目录名和真值文件名换成实际值。

```bash
OLD="$LVI_WORK/runs/oxford-baseline"
NEW="$LVI_WORK/runs/oxford-loop"
SYNCED_REFERENCE="$LVI_WORK/inputs/oxford/synced-reference.csv"
python3 -B lvi/scripts/compare_poses.py "$OLD/native_states.csv" \
    "$NEW/native_states.csv" "$SYNCED_REFERENCE" > "$NEW/accuracy.json"
```

输出给出首帧对齐、全局固定尺度 SE(3) 对齐、位置和旋转 RMSE、位置 P95 和最大值，以及 1 秒与 5 秒 RPE 的样本数和 RMSE。RPE 取最接近目标且差值小于 60 ms 的末帧。位置用 cm，角度用度。delta 为候选减原版。工具拒绝退化的全局配准和丢帧，不自动补齐真值，不做时间偏移搜索，也不实现各数据集的官方关联。若评测协议规定专用时间关联、姿态外参或标志点杆臂，请按协议评分。

实际观测数受线程调度影响。单次运行不能证明统计等效。正式验收前应指定可接受的退化幅度、重复次数、数据集和主要指标，并保留所有成功与失败轮次。

## 复核 2026-11-30 曝光基线

常规构建继续使用 0.50 m 扫描体素、0.10 m 地图体素和按点归一化的雷达权重。下面在仓库外另建仅供对照的版本。运行前准备 LAB 私有标定、输入及定位虚拟环境。组装目标和运行目录必须尚不存在。子 shell 内使用独立构建路径，结束后保留当前终端原有的 `LVI_BUILD`。

```bash
(
    set -e
    NOV_LOCAL="$LVI_WORK/nov-source"
    export LVI_BUILD="$LVI_WORK/nov-build"
    BAG="$LVI_WORK/inputs/lab"
    VOCAB="$LVI_WORK/inputs/ORBvoc.txt"
    NEW_RUN="$LVI_WORK/runs/lab-november"
    python3 -B lvi/scripts/materialize.py "$NOV_LOCAL" --profiles "$LVI_WORK/private-profiles" --november
    JOBS=2 bash "$NOV_LOCAL/scripts/build.sh" "$LVI_BUILD"
    bash "$NOV_LOCAL/scripts/replay.sh" lab "$BAG" "$VOCAB" "$NEW_RUN"
    python3 -B "$NOV_LOCAL/scripts/verify_run.py" "$NEW_RUN"
)
```

历史预设只适用 LAB、UZH 和 Oxford，须关闭回环。复核历史 Oxford 片段时需要原来的 446 帧输入包。[历史设置](../scripts/november.py)在私有组装阶段把匹配点的相对精度置为 1，保留归一化审计。运行时读取以下对照值，并沿用原先的额外雷达包等待行为。

| 站点 | 扫描 / 地图体素 | 等待上限 | 额外设置 |
|---|---|---|---|
| LAB | 0.10 / 0.10 m | 8 ms | 匹配步长 5，点线倍率 96 |
| UZH | 0.22 / 0.18 m | 23 ms | 匹配步长 9，BA 点步长 4，点线倍率 384，启用 `stable_*` 插件 |
| Oxford | 0.10 / 0.10 m | 8 ms | ELSED 梯度 50，关键帧最小线长 17.5 px，前 102 帧初始化深度跨度放宽至 10 cm |

局部地图边长维持 1000 m。验证脚本逐行检查最小和最大权重是否都为 1。历史预设继续使用当前代码的时序检查、协方差修正和回放接口。程序版本、异步调度及运行环境的差异仍可能影响结果。请分别保留两版的源码、构建目录和运行记录。
