---
name: code-scifi-short
description: >-
  指导纯代码科幻 CG 短片制作，适用于程序化资产、Cycles 与 GLSL 混合渲染、跨尺度长镜头和锚点帧迭代。 Guides code-only sci-fi CG shorts when a project needs procedural assets, a hybrid Cycles and GLSL pipeline, scale transitions, or anchor-frame reviews.
---

# 纯代码科幻 CG 短片

从一个可审阅的原创长镜头开始。每个阶段用可复跑的参数、相机数据和锚点帧交付。需要查看 BV1wY1gzhEFo 的时间码、画面证据或作者披露时，读 [案例拆解](./references/bv1wy1gzhefo-breakdown.md)。

## 1. 镜头圣经与跨尺度交接规划

- 写一页镜头圣经（Shot Bible），记录动作节拍、镜头关注点、运动方向、前中后景、帧率、分辨率和尺度区间。先用代理几何确定相机轨迹、垂直 FOV 和关键帧，再细化资产。
- 史诗长镜头使用稀疏、单调平滑的宏弧线关键帧（7–10 个控制点）与平滑插值，关闭无意义的手持抖动，避免过山车式俯冲。
- 在雪尘、烟柱、云层或前景构件遮满画面时安排尺度交接。交接前后核对运动方向、屏幕速度、轮廓、曝光和光源位置。两套场景都能输出时，留几帧重叠验证深度和遮挡。
- 选入场、尺度交接前后、关键揭示和收尾帧为锚点。为每帧记录预期构图、验收问题和可复跑的帧号。已有参考素材时，可用 COLMAP 或手工匹配形成相机代理，并用线框叠加检查。

## 2. 工具链检查与工程脚手架

```sh
command -v blender
command -v ffmpeg
python3 -c 'import numpy, PIL'
python3 -c 'import moderngl'
```

Python 起步脚本使用 NumPy 和 Pillow。缺少 Blender 或 ModernGL 时，先导出 OBJ、做低成本代理图和比较图。Blender 安装后在其 Python 环境中调用 `to_blender()`。ModernGL 启用前另外确认所需的 GL 上下文可以创建。

项目按 `wlib/`（资产生成器）、`shaders/`（GLSL）、`sim/`（模拟及体素缓存）、`renders/anchors/`（锚点版本）分工。相机、帧号、世界单位、随机种子和色彩设置由各阶段共同读取。

## 3. MeshBuilder 与变换代数程序化建模

用 [mesh_builder.py](./scripts/mesh_builder.py) 将局部顶点通过 NumPy 成批变换，复用共享顶点与面索引，再按需一次导入 Blender。用 `T @ R @ S` 放置构件，用 `frame_from_axis(p0, p1)` 对齐支撑杆。批量建网格能减少逐件 `bpy.ops` 触发的上下文检查和场景更新。

生成器接收固定的 `default_rng(seed)` 或按资产分配稳定的种子。用整数材料槽标记外壳、连接件和细节，保留部件分组以便诊断。把齿轮、电机、齿轮箱和链传动封装成可复用的 `stkit` 风格细节库。先做轮廓和结构，再按镜头投影尺寸分配细节。

## 4. 双渲染器、离线质感与 GPU 流体分工

- 把硬表面、大规模实例（Blender Geometry Nodes + 稳定点 ID）和需要精确照明、遮挡的几何交给 Cycles；近景主角地表（厚雪、沙丘、碎石）优先用细分 3D 几何 + 次表面散射（SSS）雕琢真实体量，而非仅靠平面贴图。
- 开启 Cycles 直接/间接光钳制（如 `sample_clamp_direct = 10`）并在合成器 Glare 前钳制 RGB，防止低采样 firefly 引发整帧绿屏；体积雾盒底面须下沉至地表以下并关闭 `visible_shadow`，防止共面 Z-fighting。
- 把喷口、烟羽、云海、光柱和行星交给 ModernGL GLSL 光线步进（无 ModernGL 时可提供等价 NumPy 离线贴图回退）。GPU 流体输出每帧三维体素密度场，用同一缓存生成侧视/俯视最大值投影、轴切片和新视角图。
- 两端共用相机 FOV、变换、像素采样位置和单位。在线性光空间按深度、预乘辐亮度及透射率合成，再统一应用显示变换。数据约定和 GLSL 核心模式见 [管线与着色器](./references/architecture-and-shaders.md)，离线渲染避坑与物理可信度模式见 [生产经验与避坑指南](./references/production-pitfalls-and-patterns.md)。

## 5. 锚点帧回归循环（V1 → Vn）

固定帧号、相机、种子和显示设置，按问题选择通道。用线框查相机与轮廓，逐部件着色查分组，白模查造型和光影，原始渲染查材质与照明，特效通道查眩光与体积，最终调色查全镜头连续性。

用 [anchor_sheet.py](./scripts/anchor_sheet.py) 横排同帧版本，或用 `--columns` 排成网格。从技能目录运行下例时，将输入路径替换为已有的锚点图。

```sh
python3 ./scripts/anchor_sheet.py f200-v4.png f200-v17.png f200-v45.png \
  --out f200-review.png --labels V4 V17 V45 --frame-tag f200
```

在相关生成器旁保留可定位的短备注，例如 `# (review check04 f157: 龙门架提前遮满画面，推迟烟层交接)`。重新出问题帧及其相邻交接帧，确认版本改动。

## 6. 低清全片预览与 FFmpeg 成片交付

锚点通过后，先渲染带真实配乐的**完整时长低清低帧率预览**（如 `640×360`、`6 fps`、`8 samples + OIDN`）核验全片运镜平滑度、天气/光影连续性与音画卡点，再按 24 fps 渲染高清母带。

- **帧编号必须至少 4–6 位零填充**（如 `f%04d.png` / `f%06d.png`），严禁 3 位补零跨 1000 帧后使用 `-pattern_type glob`（字典序会将 `f1000` 插在 `f100` 与 `f104` 之间导致画面错乱）。
- 封装前逐帧运行自动化检查：文件编号连续、可解码、尺寸与色彩一致、无异常单通道色偏/绿帧，且总帧数等于 `end - start + 1`。

下例输入从 0 编号，PNG 已输出为全范围 BT.709 RGB，尺寸为偶数。按项目设置替换起始编号和色彩转换。音频对齐后，用 `apad` 补足短音轨，并以画面结束点截断。

```sh
ffmpeg -framerate 24 -start_number 0 -i 'renders/final/f%06d.png' \
  -i audio/final.wav -map 0:v:0 -map 1:a:0 \
  -vf 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p' \
  -c:v libx264 -crf 18 -color_primaries bt709 -color_trc bt709 \
  -colorspace bt709 -color_range tv -c:a aac -af apad -shortest \
  -movflags +faststart short.mp4
ffprobe -v error -show_entries stream=codec_type,avg_frame_rate,nb_frames,duration,color_space \
  -of compact short.mp4
```

## 验证起步脚本

从技能目录运行，暂存与安装后都适用。

```sh
python3 ./scripts/test_skill_scripts.py -v
python3 ./scripts/mesh_builder.py --demo-out /tmp/test_rig.obj && head -n 20 /tmp/test_rig.obj
```

安装到 `.agents/skills/code-scifi-short/` 后，也可从工作区根目录运行。

```sh
python3 .agents/skills/code-scifi-short/scripts/test_skill_scripts.py -v
python3 .agents/skills/code-scifi-short/scripts/mesh_builder.py --demo-out /tmp/test_rig.obj && head -n 20 /tmp/test_rig.obj
```
