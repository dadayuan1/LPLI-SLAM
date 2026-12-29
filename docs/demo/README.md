# LAB Survey 2 · 在线点云回放

[![LPLI-SLAM 在实验室内累积去畸变点云和相机灰度，绿色为轨迹，橙色为当前位置](lab-survey-2.jpg)](lab-survey-2.mp4)

[播放或下载 MP4](lab-survey-2.mp4) · [完整截图](lab-survey-2.jpg) · [用原始数据运行](../lab.md)

下载仓库后，双击本目录的 `index.html` 可离线播放并按章节定位。视频为 H.264、1440 × 960、12 fps，时长 25.75 秒，无音轨。若网页仅显示文件信息，可下载后用本地播放器打开。

| 片段 | 画面 |
| --- | --- |
| 00:00 | 全景逐步展开，起点、轨迹和同步相机画面随扫描推进。已有灰度的点显示灰度，仍未赋值的点保留蓝色。 |
| 00:10 | 停在第 684 次有效扫描，滑动分隔线对照相同视角的点云和实拍图像。序号按记录中的后验计数。 |
| 00:14 | 回到全景，累积到第 1,353 扫。 |
| 00:23.5 | 俯视最终地图。记录含 139,354,074 个点，其中 52,930,112 个已有灰度，约占 38.0%。 |

这是同一次 LAB 记录在项目查看器中的加速回放。运动段通常每 6 扫取一个显示时刻，约 7.2 倍速，包含暂停和视角切换。地图保留中间扫描，画面按视角、去顶选项和屏幕分辨率绘制。视频帧率不能用于推算实时吞吐、时延或定位误差。这次记录没有触发回环修正。

## 来源与许可 · Attribution

- 原始数据为 [Hilti SLAM Challenge 2021](https://hilti-challenge.com/dataset-2021) 的 LAB Survey 2。数据版权归原发布方所有。[Hilti Research 数据页](https://huggingface.co/datasets/Hilti-Research/hilti-slam-challenge-2021)。
- Michael Helmberger, Kristian Morin, Beda Berner, Nitish Kumar, Danwei Wang, Yufeng Yue, Giovanni Cioffi, Davide Scaramuzza. [The Hilti SLAM Challenge Dataset](https://doi.org/10.1109/LRA.2022.3183759). IEEE Robotics and Automation Letters, 7(3), 7518–7525, 2022.
- LPLI-SLAM 对图像去畸变，估计位姿，将激光点变换至世界系并投影取灰度，叠加界面与轨迹，截取静帧并剪辑加速演示。项目组制作了这些改编，原数据发布方未参与项目背书。
- 本目录的 `lab-survey-2.mp4` 与 `lab-survey-2.jpg` 按 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 提供。分享时请保留原作和改编署名、来源及许可链接，注明进一步修改，仅用于非商业目的，改编按相同许可分享。代码许可不覆盖这两个文件。

LAB Survey 2, Hilti SLAM Challenge 2021, Helmberger et al. (2022). LPLI-SLAM adapted the data into a rectified camera and point cloud replay, added trajectory and interface overlays, and edited the video and still. Both media files are shared under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
