# 用公开 LAB Survey 2 数据回放

下方命令均从仓库根目录、同一个普通用户 Bash 终端执行。先用前 100 个曝光区间验证输入和构建，确认能输出轨迹后再跑全程。只想看结果可直接打开[演示](demo/README.md)。

## 1. 准备材料

- 按 [LVI 构建说明](../lvi/README.md#从源码构建)中列出的系统依赖准备 Ubuntu 22.04 x86_64、AVX2、ROS 2 Humble、C++ 编译器、Pangolin 和 Ceres。运行前请确认系统允许普通用户使用用户和挂载命名空间。容器或受管理系统可能禁用该功能。不要用管理员权限运行回放。
- 从 [Hilti SLAM Challenge 2021](https://hilti-challenge.com/dataset-2021) 或 [Hilti Research 数据仓库](https://huggingface.co/datasets/Hilti-Research/hilti-slam-challenge-2021/tree/main) 获取 `rosbags/LAB_Survey_2.bag` 及同版 `calibration.yaml`。遵守[数据许可和署名要求](demo/README.md)。转换器读取 ROS 1 bag，无需安装 ROS 1。
- 按 [ORB-SLAM3 词典来源](https://github.com/UZ-SLAMLab/ORB_SLAM3/tree/4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4/Vocabulary)的使用条件取得并解压 `ORBvoc.txt`。不要传入压缩文件。词典与数据均由使用者在本机准备。
- 将上述三个文件放进下方的 `$RAW`，也可以改变量指向已有文件。工作路径需在仓库外，避免空格、冒号、临时目录和共享内存目录。完整转换另需约 3.5 GB，定位日志和在线点云录制还会继续占用空间。建议检查可用磁盘。

```bash
umask 077
unset PYTHONPATH
export LVI_WORK="$(dirname "$(pwd -P)")/lvi-work"
export RAW="$LVI_WORK/inputs" LVI_LOCAL="$LVI_WORK/lvi-local"
export LVI_BUILD="$LVI_WORK/lvi-build" LVI_VENV="$LVI_WORK/lvi-python"
export VOCAB="$RAW/ORBvoc.txt"
mkdir -p "$RAW" "$LVI_WORK/runs"
```

## 2. 生成曝光回放包和站点标定

Ubuntu 系统 Python 需装有 `python3-venv python3-opencv python3-numpy python3-scipy python3-yaml`。为转换工具单独安装 [rosbags](https://pypi.org/project/rosbags/0.11.2/)，避免替换定位依赖。可在没有 ROS 2 的机器上单独转换。

```bash
export CONVERT="$LVI_WORK/lab-python" INPUT="$LVI_WORK/lab-100"
/usr/bin/python3 -m venv --system-site-packages "$CONVERT"
"$CONVERT/bin/python" -Bs -m pip install --only-binary=:all: -r lvi/requirements-lab.txt
"$CONVERT/bin/python" -Bs lvi/tests/test_lab.py
"$CONVERT/bin/python" -Bs lvi/scripts/prepare_lab.py \
  --bag "$RAW/LAB_Survey_2.bag" --calibration "$RAW/calibration.yaml" \
  --out "$INPUT" --frames 100
export BAG="$INPUT/full"
cat "$INPUT/summary.json"
```

输出为 `full/full.db3`、ROS 2 元数据、`profiles/lab.json` 和统计文件。回放参数 `BAG` 指向包含数据库的目录。100 个区间的参考计数为 10,958,399 个点、100 张图、2,008 条 IMU 消息。转换会拒绝已有输出目录、缺少指定话题或时钟边界的输入。

[转换器](../lvi/scripts/prepare_lab.py)读取 cam0、Alphasense IMU 和 Ouster 点云。第一张图仅作为左边界，后续每张图对应一个曝光区间。雷达点按原实验的纳秒边界 `[上一次曝光 + 1024 ns, 当前曝光)` 收集并排序，写成 Livox 消息格式。物理雷达仍是 Ouster。图像从 1440 × 1080 鱼眼矫正为 720 × 540 单目灰度图，IMU 保留原时间戳。

**标定范围**　相机外参采用 IMU 到相机的安装关系，`T_BC` 将相机点变换到 IMU 系。雷达外参 `T_BL = T_imu_os_lidar × T_os_lidar_os_sensor`。两者由用户提供的官方文件计算。IMU 的四项方差使用仓库示例初值，来源写入配置。实测记录曾使用另行精调的雷达外参。公开输入可用来检查流程，精度复现还需匹配实测外参、噪声、时钟和评测真值。不要把这次短回放当作历史全程序列的精度对比。

## 3. 组装和编译

在安装上述 LVI 系统依赖后执行。组装器从锁定的上游地址按哈希取回 19 个文件。离线镜像和构建故障排查见[构建说明](../lvi/README.md#从源码构建)。

```bash
/usr/bin/python3 -m venv --system-site-packages "$LVI_VENV"
"$LVI_VENV/bin/python3" -m pip install -r lvi/requirements.txt
"$LVI_VENV/bin/python3" -Bs lvi/scripts/materialize.py "$LVI_LOCAL" --profiles "$INPUT/profiles"
JOBS=1 bash "$LVI_LOCAL/scripts/build.sh" "$LVI_BUILD"
```

## 4. 先定位，再试在线建图

以下两次回放独立运行。第二次会自行启动定位，请等前一次结束后再执行。运行目录必须是新路径。

```bash
export RUN="$LVI_WORK/runs/lab-100"
bash "$LVI_LOCAL/scripts/replay.sh" lab "$BAG" "$VOCAB" "$RUN" --loop on --frames 100
"$LVI_VENV/bin/python3" -Bs "$LVI_LOCAL/scripts/verify_run.py" "$RUN"
"$LVI_VENV/bin/python3" -Bs "$LVI_LOCAL/scripts/export_trajectory.py" "$RUN" "$RUN/cameras.csv"
```

```bash
export ONLINE_PYTHON="$LVI_VENV/bin/python3"
bash online-mapping/run.sh lab "$BAG" "$VOCAB" "$LVI_WORK/runs/live-100" --frames 100
```

浏览器默认在本机打开，命令行用 Ctrl+C 关闭查看器。无桌面环境可加 `--headless`。短片段可能没有回环。资源有限时可[先记录后验扫描、再回放建图](../online-mapping/README.md#资源有限时分两步运行)。

## 5. 全程运行

使用同一份标定。对未截取的原始包去掉转换器和回放器的帧数限制。本序列共有 1,357 张 cam0 图、1,356 个配对曝光区间，初始化完成后才输出后验。演示所用记录有 1,353 扫。相机原始序号、曝光序号和后验序号应按时间戳关联。

```bash
"$CONVERT/bin/python" -Bs lvi/scripts/prepare_lab.py \
  --bag "$RAW/LAB_Survey_2.bag" --calibration "$RAW/calibration.yaml" \
  --out "$LVI_WORK/lab-all"
export BAG="$LVI_WORK/lab-all/full"
bash online-mapping/run.sh lab "$BAG" "$VOCAB" "$LVI_WORK/runs/live-all"
```

如更换标定，先重新组装到新目录。后续可分别准备[语义输入](handoff.md)或 [NeRF 场景](../nerf-mapping/README.md)。原始包、转换结果和词典始终留在本机。
