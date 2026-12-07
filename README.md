# Code-Only Sci-Fi CG Short (`skill/` + `human_computer/`)

纯代码驱动的离线三维科幻 CG 短片制作技能与完整实战工程：**《三体 · 人列计算机》**（48 秒一镜到底，Blender 5.3 / Cycles + Python 程序化建模与仿真）。

## 仓库结构

```text
.
├── skill/                  # 普适纯代码科幻 CG 短片制作 Agent Skill
│   ├── SKILL.md            # 核心工作流（镜头圣经、程序化建模、混合渲染、锚点迭代、交付）
│   ├── references/
│   │   ├── architecture-and-shaders.md
│   │   ├── production-pitfalls-and-patterns.md
│   │   └── bv1wy1gzhefo-breakdown.md
│   └── scripts/
│       ├── mesh_builder.py
│       ├── anchor_sheet.py
│       └── test_skill_scripts.py
└── human_computer/         # 《三体 · 人列计算机》48s 长镜头完整代码工程
    ├── scenes/             # 主渲染管线、平滑运镜轨迹、预检脚本
    ├── shaders/            # Cycles 材质、3D 立体雪堆 SSS、三日凌空大气与 GLSL
    ├── sim/                # 定点三体轨道仿真、VLSI 布局、50 支传令骑兵路由
    ├── wlib/               # 程序化金字塔/长城/烽火台/3D雪堆/双手持旗士兵生成器
    ├── audio/              # 音画节拍分析脚本
    ├── assets/LICENSES.md  # 公开 3D 资产来源与开源许可清单
    └── docs/               # 镜头圣经、电影级升级路线、审阅记录与锚点展示
```

## 实战效果展示（`human_computer/`）

| Beat 1 · 暴风雪与 3D 立体积雪 (`f120`) | Beat 2 · 沙暴与 18 m/s 传令骑兵冲锋 (`f350`) |
| :---: | :---: |
| ![Beat 1 Blizzard and 3D Snowdrifts](human_computer/docs/showcase/f120.jpg) | ![Beat 2 Thawing Basin and Cavalry](human_computer/docs/showcase/f260.jpg) |

| Beat 3 · 倾盆暴雨、分叉落雷与 6.1 万实例芯片盆地 (`f768`) | Beat 4 · 终幕压迫感三日凌空与长城烽火 (`f1020`) |
| :---: | :---: |
| ![Beat 3 CPU Pyramid and God Rays](human_computer/docs/showcase/f720.jpg) | ![Beat 4 Great Wall Beacons and Triple Suns](human_computer/docs/showcase/f1020.jpg) |

## 快速开始

### 1. 使用普适 Skill
将 `skill/` 目录复制到你的 Agent Skill 目录（如 `.agents/skills/code-scifi-short/`），运行自带单元测试验证脚本：

```bash
python3 skill/scripts/test_skill_scripts.py -v
```

### 2. 运行 `human_computer/` 渲染
需安装 Blender 5.x（支持 Metal / CUDA / CPU）与 `ffmpeg`；公开第三方 3D 资产（0 A.D.、Three.js Horse、Poly Haven）与许可说明见 `human_computer/assets/LICENSES.md`。

```bash
blender --background --python human_computer/scenes/build_and_render.py -- \
  --frames 120,260,420,720,1020 --samples 24 --res 1280x720 --device METAL \
  --out-dir human_computer/renders/anchors/final
```
