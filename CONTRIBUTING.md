# 提交和检查

从仓库根目录执行以下命令。修改前请阅读[定位规范](lvi/CONTRIBUTING.md)、[在线建图接口](online-mapping/README.md)、[语义建图规范](semantic-mapping/CONTRIBUTING.md)、[离线 NeRF](nerf-mapping/README.md) 和[第三方记录](THIRD_PARTY.md)。提交的内容须有明确来源和贡献权限。

独立自研贡献须允许按[非商业研究许可](LICENSE)分发。上游衍生部分保留适用条款。请注明来源、改动和日期，勿将不同许可统一替换为研究许可。仓库媒体限于[原创系统架构图](docs/figures/ros2-pipeline.svg)、[LAB 演示](docs/demo/README.md)和[实测图表](docs/results.md#轨迹图的读法与来源)，新增或替换媒体需复核数据权限、署名、隐私与校验值。

## 按模块验证

按照各模块文档在仓库外准备构建目录、环境与数据。下列示例中的变量指向相应解释器的可执行文件。在线地图可以共用语义包的科学计算环境。NeRF 的完整校验另需 PyTorch。定位环境依照 [LVI 构建指南](lvi/README.md)准备。

```bash
export LVI_PYTHON="$LVI_WORK/lvi-python/bin/python3"
export SEMANTIC_PYTHON="$LVI_WORK/semantic-python/bin/python"
export ONLINE_PYTHON="$SEMANTIC_PYTHON"
export NERF_PYTHON="$LVI_WORK/nerf-python/bin/python"

python3 tools/check.py layout
python3 tools/check.py lvi
python3 tools/check.py online
python3 tools/check.py semantic
python3 tools/check.py nerf-plan
python3 tools/check.py nerf
```

`python3 tools/check.py` 默认依次检查全部四个模块。只检查目录与源码时运行 `layout`，它不构建 ROS 或运行回放。LVI 检查会构建回环后端并运行 CTest。在线建图测试使用 C++17 编译器及合成扫描。语义检查覆盖离线软件包、安装后的 wheel 和[交接测试](tests/test_handoff.py)。`nerf-plan` 只核对预算和射线生成，需要 NumPy 和 OpenCV，不进行参数更新。`nerf` 检查用 CPU 从合成曝光训练小模型，评估留出图，重新加载网络并导出三维表面。

## 记录影响

- 修改滤波、视觉、回环或位姿输入后，另做完整 ROS 构建和同输入回放，记录配置、命令、使用环境和已知限制。
- 修改在线路径时，分别在关闭和开启建图的相同定位配置下核对扫描、点数、图像、回环及位姿精度。分别报告前端输出、建图等待、上色、浏览器绘制的计时范围，保留峰值与结束积压。回环修正应从当前向历史推进，最终几何应相对原始点逐块应用绝对变换。
- 修改导出接口、时间匹配、相机投影或回环表时，核验两个离线模块读取的世界坐标和时间戳。NeRF 验证应记录曝光分组、留出范围、训练预算、有效深度覆盖与测试指标。实景测量和合成检查分别说明。

## 提交和发布

1. 实景标定、数据、模型、原图、轨迹、日志、地图和私人运行地址请留在源码树外。新增根目录、在线建图或 NeRF 文件时同步检查 [tools/check.py](tools/check.py) 中的清单。定位和语义另保留各自的锁定文件和[语义包清单](semantic-mapping/scripts/check_release.py)。
2. 查看 `git status --short` 并逐项暂存。检查使用索引确定文件名单，读取工作区的实际内容。核对 `git diff`、`git diff --cached --check` 和 `git diff --cached`，避免检查结果与拟提交内容不一致。
3. 用 `git archive` 从已核验提交生成源码包，在干净目录解包，复核脚本权限、依赖通知和 `python3 tools/check.py layout`。源码快照不含 Git 历史。公开 Git 历史前另查早期提交中的敏感内容、作者邮箱和数据来源，不要把快照检查结论套用到历史。自动化检查不能替代权利人授权或对外部资料的逐项核验。

## 上游代码和通知

修改外部来源时，请记录完整提交、路径、原始哈希和适用声明。改动受上游许可约束的文件时，保留原始作者、许可及修改日期。更新[来源记录](lvi/docs/upstream.json)、[依赖锁](lvi/sources.lock.json)、[通知记录](lvi/docs/notices.json)与[修改说明](lvi/docs/changes.md)前，先审阅版本差异和相应许可。仅刷新哈希不能核定使用权。

使用 `python3 -B lvi/scripts/notices.py` 核对仓库通知。组装后另用 `python3 -B lvi/scripts/notices.py --assembled "$LVI_LOCAL"` 核对本地依赖和许可。GitHub 源码快照从已验证的仓库提交生成，排除下载目录、链接产物、私有素材、个人历史和本机环境。
