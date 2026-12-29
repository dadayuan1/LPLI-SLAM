# 依赖和范围

本目录是 LPLI-SLAM 的独立离线实现，训练、渲染、测试代码和示例均在本仓库编写。没有嵌入预训练模型、采集图像、相机标定、第三方 NeRF 实现或 CUDA 扩展。独立自研部分适用[仓库非商业研究许可](../LICENSE)。使用已有软件包的机器应保留对应包中的许可和通知。

| 运行依赖 | 本机核验版本 | 本机安装包中的声明 |
| --- | --- | --- |
| NumPy | 2.2.6 | 主项目 BSD-3-Clause，发行包附带的库另见其 LICENSE.txt |
| OpenCV Python | 4.13.0.92 | Python 打包代码 MIT，OpenCV 4.13 主库 Apache-2.0，其余组件见 LICENSE-3RD-PARTY.txt |
| PyTorch | 2.12.1 | 主项目 BSD-3-Clause，另见该版本的 licenses/LICENSE、licenses/NOTICE 及相应组件说明 |

[参考环境](requirements.txt)列出顶层包版本。实际安装包随 Python 版本、操作系统、CPU 和 CUDA 环境变化。本目录没有打包二进制依赖或其传递依赖，部署集成环境时请独立核对这些组件及其通知要求。命令行的数据包读取调用仓库[公共 CDR 读取工具](../tools/export_semantic_inputs.py)的时间戳和消息读取函数。

相机原图、扫描点、语义内容与权重均留在用户自己的工作目录。模型文件包含学习到的外观、位置和相机参数，若另行分发需自行确认相关数据的权限和隐私处理。
