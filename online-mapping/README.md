# 全量灰度点云与分块回环

支持 LAB、Oxford 标准曝光回放。地图以米为单位，保留每个后验对应的有效去畸变激光点、原始反射强度和扫描索引。先显示几何，图像能可靠观测到某点时再补灰。每个后验对应一次扫描，初始化期间尚无后验的帧不能恢复世界坐标。

## 资源有限时分两步运行

按 [LVI 说明](../lvi/README.md)准备好环境、回放包、私有标定和词典后，在仓库根目录执行。第一步只运行定位并记录传感器输出。第二步等定位停稳、验证通过后再启动地图。两步可在不同时间执行，第二步不需要 ROS 进程或 GPU。回放包应保留在记录中的原位置。

```bash
export ONLINE_PYTHON="$LVI_VENV/bin/python3"
LOG="$LVI_WORK/lab-input"
bash online-mapping/run.sh lab "$LAB_BAG" "$VOCAB" "$LOG" --record-only
"$LVI_VENV/bin/python3" -Bs "$LVI_LOCAL/scripts/verify_run.py" "$LOG/run"

"$ONLINE_PYTHON" -Bs online-mapping/cloud.py "$LVI_WORK/lab-replay/cloud" \
  --profile lab --run "$LOG/run" --from-log --rate 1 --open --stay
```

Oxford 同时将第一步的站点、回放目录和第二步的 `--profile` 改成对应值。两次使用独立新目录。`--record-only` 启动一个只做落盘的读取器，按扫描顺序把未降采样的去畸变 XYZ 和强度存为 `deskew.raw`，每点 16 字节，配套 `index.csv` 和结束标识 `io.done`。过程中没有世界坐标变换、图像解码、建图或浏览器。定位侧仍有复制与磁盘记录成本。不要仅靠文件存在判断定位通过。

`--from-log` 按原始扫描间隔发放数据，结合对应图像、外参、逐扫位姿和回环时间线重建。首次加载图优化版本要等到其中的最后一帧到达。可加 `--low-load` 限制显示开销。回放模式的 `replay.csv` 使用本次测试时钟，due_ns 为计划发布时间，available_ns 为本次可用时间。用它们与本轮 frames.csv 对齐，不能与原定位阶段的墙钟时间相减。回放时 `copy_ns` 为零，原始复制耗时在输入 index.csv。回放模式测得的积压和显示时延只代表独立建图能力。

## 回放与查看

从仓库根目录执行。先按 [LVI 说明](../lvi/README.md)设置 LVI_LOCAL、LVI_BUILD、LVI_VENV，用当前版本组装并构建，准备相应私有标定、词典和回放包。仅打开旧录制无需 ROS。运行环境为 Linux x86-64、Python 3.10、C++17、NumPy、SciPy 和 OpenCV。首次启动本地临时编译 C++ 内核，编译结束才启动定位。无需 GPU。

```bash
export ONLINE_PYTHON="$LVI_VENV/bin/python3"
bash online-mapping/run.sh lab "$LAB_BAG" "$VOCAB" "$LVI_WORK/online-lab"
bash online-mapping/run.sh oxford "$OXFORD_BAG" "$VOCAB" "$LVI_WORK/online-ox" --frames 3959 --headless
```

- 两条命令是独立示例。每次用全新且位于源码树外的目录。默认启用回环，关闭局部 BA。默认打开本机浏览器，回放结束后保持服务，按 Ctrl+C 退出。加 `--headless` 时仍可读取私有 `cloud/url.txt` 在本机访问，录制后服务再保留 30 秒，可设置 `LVI_VIEW_GRACE`。
- LAB 默认过滤距雷达小于 0.80 m 的回波。Oxford 默认不设近距门限。用 `--minimum 0` 可取消 LAB 过滤。无逐 N 点抽取、体素降采样或点数淘汰。单扫上限 262,142 点，总记录上限十亿点。
- 虚拟机或无 GPU 环境可加 `--low-load`。常规直播最多每秒刷新两次，鼠标交互、回环动画和补全历史预览可更快。每扫仍全部处理，后台接收轮询间隔从 1 ms 放宽到 8 ms。历史补灰搜索预算从每扫最多 144,000 点降至 48,000 点。出现积压、上色平滑耗时超过 40 ms 或前端调度等待超过 10 ms 时降至 12,000 点，等待超过 50 ms 时暂停历史搜索。代价是部分未着灰点补色更慢或始终保留原色。
- 进程默认继承 CPU 亲和性，建图使用较低调度优先级。可分别设置 `LVI_FRONT_CPUS` 和 `LVI_MAPPER_CPUS`，例如十个逻辑核上使用 0-7 和 8-9。设置 `LVI_WARM_BAG=1` 可在运行前顺序预读数据库。运行浏览器还需预留资源。
- 本地服务仅监听回环地址，链接包含临时访问凭证。不要转发链接、公开录制或将运行目录提交到仓库。

```bash
RUN="$LVI_WORK/online-lab"
"$ONLINE_PYTHON" -Bs "$LVI_LOCAL/scripts/verify_run.py" "$RUN/run"
"$ONLINE_PYTHON" -Bs online-mapping/cloud.py "$RUN/cloud" --open
```

“回环”面板显示地图修正次数与分块进度。可以切换修正前后，或重放从当前向历史的修正过程。

预览支持起点、时间轴、全景、俯视、去顶、自由旋转、第一人称和跟随。第一人称按标定投影至 720 × 540，可和相机原视野比较。默认点宽 1 像素。可切换相机灰度、反射强度、高度或隐藏未着灰点。浏览器收取服务端光栅化的图像，非原始点数组。拖动、移动相机或切换回环版本时可先看动态预览，稳定后逐步恢复全量。固定视角只画新增点和受灰度更新影响的像素。界面可合并显示多个扫描，屏幕刷新数不能用于判定丢帧。

## 从一帧后验到地图

1. 定位在已有去畸变缓存处复制有限点 XYZ 和对应强度到 32 槽共享环。后验与扫描顺序配对，时间差最多 2 微秒。写满、超限或缺帧时停用或拒绝本次地图，定位不等待空槽。地图接收端校验全部后验数，异常录制不能作为完整成果。
2. 逐扫计算世界坐标 `T_WB · T_BL · p_L`，同步保存 `T_WC = T_WB · T_BC`。点先用蓝灰色显示。曝光间独立雷达扫描照常存储，不借用前一帧照片。
3. 后台按纳秒查找对应矫正单目图片。每个像素维护最近深度，当前点超过最近深度 0.035 m 加自身深度的 0.8% 时跳过。历史未着灰点按视锥和深度筛选，深度容差为 0.025 m。首次通过即记录灰度和点 ID，黑色 0 也算有效。待处理增加时，先缩减历史搜索预算，保留本扫直接投影。历史补灰没有遍历所有历史点的保证。
4. 回环结果只读。每块从关键帧延续到下一关键帧之前，首块包含第一个锚点之前的扫描。使用 `T_WB_optimized · inverse(T_WB_native)` 作为绝对变换，对激光点、相机、轨迹统一生效。显示按最新块到最早块最多分 16 批过渡。上色计算用同一完整版本对齐相机和候选点，已经取到的灰度随点移动，不重新融合。终态快照可以只补齐末尾块，零回环时不播放伪回环。
5. 录制目录内的 `points.ply` 存原生 XYZ 和占位色，`intensity.f32` 存强度，`updates.bin` 存点 ID 和灰度，`corrections.jsonl` 存分块版本。**要在普通点云软件中查看最终灰度和回环后坐标，请先执行下方导出。** `camera.bin` 是有损预览，原分辨率训练请保留回放数据库，见 [NeRF 导入](../nerf-mapping/README.md)。

## 导出和检查

```bash
"$ONLINE_PYTHON" -Bs online-mapping/export.py "$RUN/cloud" "$RUN/export" \
  --calibration "$RUN/run/data/calibration.json"
"$ONLINE_PYTHON" -Bs online-mapping/export.py "$RUN/cloud" "$RUN/before" --before
```

仅导出已完成的格式 2 录制。默认使用最终分块坐标。加 `--before` 时保留相同灰度并改用原生坐标。输出 `map.ply` 含 XYZ、RGB、灰度、是否观测和反射强度，`trajectory.csv` 记录逐扫相机位姿及从 0 起算的左闭右开点区间。提供标定会多写一份 `body_trajectory.csv`。请使用新目录。

录制采用稀疏内存映射文件，结束时按实际长度截断。按每点 20 字节、每着灰点另加 8 字节及相机预览估算磁盘空间，另需定位输出和共享环。导出为每点 21 字节，另需临时分桶空间。中断运行可能遗留未截断的文件。

验收时同时检查定位退出码、`verify_run.py`、地图的 `complete` 与 `summary.json`。以时间戳联结 `run/data/posterior_map_pipeline.csv` 和 `cloud/frames.csv`。从 prediction_done_ns 到 laser_ns 是几何可用时间，到 published_ns 是本扫上色结果提交时间。copy_ns 是定位线程复制耗时。waiting 与 backlog 分别记录上色开始与结束时后续已到达的扫描数，不含正在处理的扫描。显示时延还包括光栅化、编码、浏览器解码和绘制。测试命令为 `python3 -B tools/check.py online`，可通过 ONLINE_PYTHON 指定环境。
