# CPU demo · 本地快速验证

This is a **noncommercial research** distribution. Check the [license](../LICENSE) and [component terms](../THIRD_PARTY.md) before use. To watch the real [LAB replay](demo/README.md), open `docs/demo/index.html` from the downloaded project. No installation is needed for the video.

## Run from the repository root

Test platform for the synthetic demo is Ubuntu 22.04, Linux x86_64, CPython 3.10, glibc 2.28+, CMake 3.20+ and a C++17 compiler. Allow about 1 GB of free space. The first command below is only for missing system packages.

```bash
sudo apt install build-essential cmake python3.10-venv libgl1 libglib2.0-0
bash tools/quickstart.sh --open
```

Omit `--open` on a server. Every run creates a separate directory in `../lpli-demos`. The script prints the output location and the command to reopen the map. The viewer binds to localhost. Use Ctrl+C to stop it. No ROS, GPU, training, model weights, or service credentials are needed. To remove a demo, stop the viewer and remove only its generated room directory.

| Result | What to inspect |
| --- | --- |
| `retrieval.json` | Loop candidate retrieval in a synthetic corridor. Full front-end localization requires [ROS 2 and sensor input](lab.md). |
| `cloud/` | A synthetic room at 48 known poses. Rotate the map, drag the timeline, or select 跟随相机 and 滑动对比 to compare the camera and cloud. Blue points have no gray value yet. |
| `export/map.ply`, `export/trajectory.csv` | 921,600 points and per-scan poses. |
| `objects/index.html`, `objects/objects.ply` | Independent object fusion example with generated observations. |
| `scene/`, `plan.json` | NeRF input prepared from the synthetic room and its sampling plan. Use calibrated originals for training. |

## Offline wheels · 离线安装

在相同 Linux 平台上预先下载锁定轮子，把目录复制到离线机。离线机仍需上面的编译器和系统库。`--work` 必须指向仓库外，每次运行都会新建一个子目录。

```bash
python3.10 -m pip download --only-binary=:all: --require-hashes \
  -r semantic-mapping/requirements/linux-cp310.txt -d ../demo-wheels
bash tools/quickstart.sh --work ../lpli-demos --wheels ../demo-wheels --open
```

The [localization guide](../lvi/README.md) and [LAB walkthrough](lab.md) cover full replay. The sensor configuration produced from the public calibration uses nominal IMU noise. The archived benchmark used a refined transform. The demo does not establish benchmark accuracy.
