# 定位源码的上游版本与许可

2026-12-29 核对。这份清单覆盖仓库内的源码和组装器按版本获取的文件。各文件头、许可原文和原作者声明优先。独立自研代码的[非商业研究许可](../LICENSE)不限制 GPL、BSD、MIT 或 Apache 许可已经授予的权利。

## 仓库中的代码

[逐文件清单](docs/upstream.json)给出比较提交、上游路径、上游与本地 SHA-256 及修改状态。[修改记录](docs/changes.md)补充改动目的。比对关系不等同于最初分叉点。下表计数按本地文件计算，同一个上游文件可对应多个本地路径。

| 上游 | 包含的内容与适用文件 |
| --- | --- |
| [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3/tree/4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4) | 178 个一致，38 个已改，含以下 g2o、Sophus 子集。主体位于 `src/orb`、`src/owner` 和 `src/ba/native_imu`。项目保留 [GPL v3](src/orb/LICENSE)，文件头写有 or later 的部分保留该选择。`src/owner/PointSeedProfile.cc` 中的关键帧处理和地图点筛选来自 `src/LocalMapping.cc`。|
| [ORB-SLAM3 依赖说明](https://github.com/UZ-SLAMLab/ORB_SLAM3/blob/4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4/Dependencies.md) | g2o 子集保留 [BSD 两条款](src/orb/Thirdparty/g2o/license-bsd.txt)，Sophus 子集保留 [MIT](src/orb/Thirdparty/Sophus/LICENSE.txt)。[ORBextractor.cc](src/orb/src/ORBextractor.cc) 和 [MLPnPsolver.cpp](src/orb/src/MLPnPsolver.cpp) 分别保留 Willow Garage 和 Steffen Urban 的通知。|
| [FAST_LIO_ROS2](https://github.com/Ericsii/FAST_LIO_ROS2/tree/2fffc570a25d0df172720bac034fbdb6a13d2162) | 16 个一致，7 个已改。包级源码与其受约束的修改按 [GPL v2](src/fast_lio/LICENSE) 分发。保留 LOAM 等文件内的 BSD 声明。版本选择的依据见下节。|
| [IKFoM 和 MTK](https://github.com/Ericsii/FAST_LIO_ROS2/tree/2fffc570a25d0df172720bac034fbdb6a13d2162/include/IKFoM_toolkit) | 上行统计中的 11 个工具头保留香港大学或不来梅大学的 BSD 三条款通知。局部 BA 使用 MTK 的类型和流形头，不包含上游 FAST-LIO 的 `use-ikfom.hpp`。|
| [ELSED](https://github.com/iago-suarez/ELSED/tree/1878213b2f5f06a9261d8b1838f53d48e5fd128d) | 7 个代码文件和 [Apache-2.0 许可](src/guide/elsed/LICENSE)逐字节一致。上游该提交无独立 NOTICE。仅视觉组件编译 ELSED。|
| [Livox ROS Driver 2](https://github.com/Livox-SDK/livox_ros_driver2/tree/4a1def929e5b59c7a8122d19fce6efba581ce9f7) | 两个 Custom 消息文件与[厂商许可原文](src/livox/LICENSE.txt)均一致。使用厂商清单中明确列入 MIT 的消息定义，不带驱动、固件或 SDK。|
| [lvi_interfaces](src/interfaces/package.xml) | 原工程的本地 ROS 接口包，已声明 MIT。归档包的 5 个消息和 1 个服务与本版逐字节一致。保留原许可，补齐 [MIT 文本](src/interfaces/LICENSE)，按贡献者集体署名。原包只有维护者字段，没有单独的版权行，新署名不代表对维护者身份或雇主权属的推断。|

接口的 MIT 范围限于该接口包。使用消息的其他实现仍按各自条款提供。包的安装规则将相应声明放在本机的 `share/<package>/`。

## FAST-LIO 包级声明的处理

- [上游初始提交](https://github.com/Ericsii/FAST_LIO_ROS2/commit/3bc66ff15aefdc3eaf0c89d3656fb83dcb6011ff) 已包含 GPL v2 全文。[首次加入 package.xml 的提交](https://github.com/Ericsii/FAST_LIO_ROS2/commit/9172e2d95362c074ac2682912605fb39f3072218) 增加 BSD 字段，根许可保留至[本次比较版本](https://github.com/Ericsii/FAST_LIO_ROS2/blob/2fffc570a25d0df172720bac034fbdb6a13d2162/LICENSE)。
- 本地许可与这三个版本以及 [HKU FAST_LIO](https://github.com/hku-mars/FAST_LIO/blob/7cc4175de6f8ba2edf34bab02a42195b141027e9/LICENSE) 的根许可逐字节相同。[上游 ROS 清单](https://github.com/Ericsii/FAST_LIO_ROS2/blob/2fffc570a25d0df172720bac034fbdb6a13d2162/package.xml) 与根许可仍有差异，作者并未在这几个版本中明确授予全包可任选 BSD 的权利。
- 本版保留 [GPL-2.0-only 和 BSD-3-Clause 两个包清单标识](src/fast_lio/package.xml)，按文件分别适用。对包级衍生部分使用 GPL v2，无整包 BSD 选项，无自行升级到 GPL v3 的假设。嵌入文件原有的宽松许可仍然有效。

## 只在使用者本地组装的代码

[来源锁](sources.lock.json)固定 19 项，包括两份上游许可原文。下载地址指向完整提交号。使用离线镜像时，镜像须包含同版本的两份许可和全部源码。任何内容校验失败都会阻止新工作目录生效。

### ikd-Tree

使用 [HKU 主线 b983106](https://github.com/hku-mars/ikd-Tree/tree/b98310623744517400102c2a0badce316cbfbcd3) 的两个源文件及同提交的 [GPL v2](https://github.com/hku-mars/ikd-Tree/blob/b98310623744517400102c2a0badce316cbfbcd3/LICENSE)。[作者说明](https://github.com/hku-mars/ikd-Tree/blob/b98310623744517400102c2a0badce316cbfbcd3/README.md)列出 Yixi Cai 等贡献者和商业联系信息。修改基于这个有许可的版本。旧的 fast_lio 子模块指针不再参与组装。

[行修改清单](loop/adapters/ikd/edits.json)及[五邻点扩展](loop/adapters/ikd/exact_five.inc)作为该树的改动按 GPL v2 提供。组装器保留原作者说明，写入修改日期，并把上游许可同时放在原版和改版目录。两种定位构建目标共用同一份改版。修改后的源码另按[结果哈希](loop/adapters/ikd/sha256.json)验收。

### DBoW2 和 DUtils

[ORB-SLAM3 的版本说明](https://github.com/UZ-SLAMLab/ORB_SLAM3/blob/4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4/Thirdparty/DBoW2/README.txt)指向 ORB-SLAM2。其[依赖说明](https://github.com/UZ-SLAMLab/ORB_SLAM3/blob/4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4/Dependencies.md)将该目录列为 BSD。按实际文件核对后采用下列来源。

1. 从 [ORB-SLAM2 的目录](https://github.com/raulmur/ORB_SLAM2/tree/f2e6f51cdc8d067655d90a78c06261378e07e8f3/Thirdparty/DBoW2)直接取得 12 个代码文件、README 和配套的 [BSD 三条款原文](https://github.com/raulmur/ORB_SLAM2/blob/f2e6f51cdc8d067655d90a78c06261378e07e8f3/Thirdparty/DBoW2/LICENSE.txt)。前 13 项与 ORB-SLAM3 的对应文件完全一致。保留 Dorian Galvez-Lopez 的署名、限制背书条款和免责声明。
2. 从 [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3/tree/4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4/Thirdparty/DBoW2/DBoW2)取得 `BowVector.h` 和 `FeatureVector.h`。两个头分别增加 3 行头文件引入与 7 行 Boost 序列化支持。组装时校验完整文件，再从内存副本移除这两段并对照 ORB-SLAM2 的原文件 SHA-256。两份实际编译文件保持原样。
3. 该分支的[许可更新记录](https://github.com/raulmur/ORB_SLAM2/commit/8aa48e0c7ca6e46d36b3a95e080df4969bd4eaec)与 [Dorian 的独立 DBoW2](https://github.com/dorian3d/DBoW2/blob/3924753db6145f12618e7de09b7e6b258db93c6e/LICENSE.txt)、[DLib](https://github.com/dorian3d/DLib/blob/16ceae3e5e6bfcc67d52297f1b0ce9c0072bb0d4/LICENSE.txt)许可文本有别。后两份含再分发通知要求，本工程不取用这两个独立版本。替换依赖后需按所选副本重新核验。

按上游学术引用请求，请引用 Dorian Gálvez-López 和 Juan D. Tardós 的 [Bags of Binary Words for Fast Place Recognition in Image Sequences](https://doi.org/10.1109/TRO.2012.2197158)，IEEE Transactions on Robotics，2012。

## 发行范围和核验

本次只提供未组装的源码。仓库内的 GPL 组件及其受约束的修改以相应 GPL 提供。授权范围见[目录许可](LICENSE)和[回环清单](loop/THIRD_PARTY.md)。[协议说明](../docs/wire.md)列出进程边界、文件与共享内存格式。独立进程本身不能证明两个作品在法律上彼此独立，尤其要注意内部状态交换和紧密结合的扩展。

[GPL v2 第 2、6 条](https://spdx.org/licenses/GPL-2.0-only.html)和 [GPL v3 第 5、10 条](https://spdx.org/licenses/GPL-3.0-or-later.html)限制对相应作品施加额外条件。ROS 2 Humble 的 [rclcpp](https://github.com/ros2/rclcpp/blob/humble/rclcpp/package.xml) 等使用 Apache-2.0。参阅 [Apache 与 GPL 兼容性说明](https://www.apache.org/licenses/GPL-compatibility.html)。本版不附两套前端链接产物、系统库、容器或整套安装镜像。分发二进制前须另外核对链接关系、许可兼容性和对应源码义务。

使用者独立取得词典、标定、原图和回放包。数据按 [Hilti 2021](https://hilti-challenge.com/dataset-2021)、[Oxford Spires](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/) 等发布方条款使用。仓库中的[两份 LAB 媒体](../docs/demo/README.md)单独授权。

从仓库根目录运行以下核验。前两行不需要网络。最后一行检查已完成的本地组装，使用在定位构建步骤中设置的变量。

```bash
python3 -B lvi/scripts/check_sources.py
python3 -B lvi/scripts/notices.py
python3 -B lvi/scripts/notices.py --assembled "$LVI_LOCAL"
```

[许可核验记录](docs/notices.json)固定需保留的文件、版本来源和头文件差异范围。文件哈希用于发现内容变化，不能替代授权。
