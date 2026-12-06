# 管线与着色器

这里的接口、数据布局和着色器代码用于新项目。GLSL 片段分别嵌入宿主程序，需接上相机、深度和纹理输入。

## 几何生成和细节件

用矩形或圆形截面建立杆件、筒体和外壳。局部几何通过列向量约定放置，`T @ R @ S` 对点依次做缩放、旋转、平移。网格使用形状为 `(N, 3)` 的顶点数组时，等价的批量运算是 `local @ X[:3, :3].T + X[:3, 3]`。`R` 接收弧度和轴向量或轴名。`frame_from_axis` 把原点放在两端中点，将局部 +Z 指向终点。杆件长度为两端距离，圆柱两端盖便能落到连接点上。

从 [起步实现](../scripts/mesh_builder.py) 复用 `MeshBuilder`。每次 `add` 重用该部件内部的零基索引，入队时加全局顶点偏移。每个面保留整数材料槽。批量导入用 `mesh.from_pydata` 写几何，再用 `mesh.polygons.foreach_set("material_index", ...)` 写材料索引。生产场景可按资产、空间区块或可见范围分批，重复构件可用实例。导出 OBJ 时，`usemtl` 记录槽名，实际材质定义由消费端提供。在 `scripts/` 目录启动 Python 可运行下例。

```python
import numpy as np

from mesh_builder import MeshBuilder, R, T, box_truss, spur_gear

rng = np.random.default_rng(73)
mb = MeshBuilder()
box_truss(mb, (0, 0, 0), (0, 0, 5), width=0.8, height=0.6, bays=4)
mount = T(0.4, 0, 3.0) @ R("y", np.pi / 2)
spur_gear(mb, mount, radius=0.30, thickness=0.08, teeth=16, mat_id=1)
mb.box(rng.uniform([0.15, 0.1, 0.1], [0.3, 0.2, 0.2]), mount @ T(0, 0, 0.22), mat_id=2)
mb.to_obj("assembly.obj", ("structure", "gear", "housing"))
```

按 `stkit` 风格组织可复用细节件。齿轮、电机和齿轮箱共享局部轴、安装点和材料槽。链传动可沿两段切线和两段圆弧按弧长放置重复链节。近景用完整链节和螺栓，远景用低段数几何或合并轮廓。示例齿轮是四个轮廓点一齿的装饰造型。需要跨版本固定局部随机结果时，按稳定资产 ID 派生独立种子并记录到场景清单。

## 诊断通道

| 通道 | 输出与核对项 |
| --- | --- |
| `wireframe` | 同一相机渲染代理或模型线框。通过叠加或并排图核对透视、路径、轮廓。 |
| `parts` | 按稳定部件 ID 输出平面色，查漏件、接缝和重复件。批处理场景可另输出 ID AOV，再让显示端映射调色板。 |
| `clay` | 用中性材质覆盖，固定灯光及曝光，查投影、体块和比例。 |
| `raw` | 输出线性 beauty 与深度，记录曝光、采样和降噪设置。 |
| `fx` | 保留眩光、体积辐亮度和透射率，检查遮挡与能量叠加。 |
| `final` | 统一显示变换与调色，连同前后交接帧回看。 |

可用 `renders/anchors/f00200/v04/clay.png` 一类路径记录帧号、版本和通道。把机位、分辨率、种子、显示设置和场景版本与输出一起记录。以 `anchor_sheet.py` 横排同帧版本或并排诊断通道。

## 三维密度场导出与核对

- 每帧写一个内存连续的 `float32` 密度数组，形状固定为 `(nz, ny, nx)`，X 最快变化。清单记录 `frame`、`fps`、整数尺寸、数据类型、轴序、世界空间盒的最小/最大角和密度标定。盒边界对应 UVW 0 与 1，各体素中心在 `(i + 0.5) / n`。
- 参考案例尺寸为 480 × 480 × 200，每帧为 46,080,000 个体素，裸 `float32` 约 176 MiB。可在交互预览时降采样，或验证低密度烟层的误差后采用 `float16` 缓存。
- 对轴对齐的盒子，用同一帧数据计算侧向最大值投影 `rho.max(axis=1)`（Z、X），俯视最大值投影 `rho.max(axis=0)`（Y、X），以及穿过中心轴的切片 `rho[:, :, nx // 2]`（Z、Y）。三张图共用密度显示范围，并标记坐标方向。新机位用同一缓存做实际积分。
- ModernGL 上传时沿 `(nx, ny, nz)` 指定纹理尺寸。用线性滤波，将三轴 `repeat` 关闭。先检查射线与盒的交段，再采样，避免盒外雾重复。

```python
rho = np.ascontiguousarray(rho, dtype=np.float32)
nz, ny, nx = rho.shape
density_tex = ctx.texture3d((nx, ny, nz), 1, rho.tobytes(), alignment=1, dtype="f4")
density_tex.repeat_x = density_tex.repeat_y = density_tex.repeat_z = False
```

## 相机同步和深度

逐帧导出 `camera_to_world`、与输出画幅一致的投影矩阵、相机裁剪面和渲染尺寸。Blender 相机局部 +X 向右、+Y 向上、−Z 朝前。对称透视可以传垂直 FOV 和宽高比。有镜头偏移、非方形像素或画幅裁切时，用包含这些设置的逆投影矩阵。把 NumPy 矩阵按 GLSL uniform 接口的列主序写入，并用相机前方的三个世界空间标记点核对两个渲染器的像素位置。以下以 OpenGL NDC、透视相机和全画幅 viewport 为例，`gl_FragCoord` 自带像素中心位置。

```glsl
vec2 ndc = 2.0 * (gl_FragCoord.xy / resolution) - 1.0;
vec4 view = invProjection * vec4(ndc, -1.0, 1.0);
vec3 ro = cameraToWorld[3].xyz;
vec3 rd = normalize(mat3(cameraToWorld) * (view.xyz / view.w));
```

用同一画面原点约定比较输出。若 EXR 读入端以左上为原点，在贴图读写的一个边界做 Y 翻转。跨越行星尺度时可传共同的相机相对原点和单位比例，减少 GPU 浮点误差。用测试平面确认深度定义。若输入是相机轴向正深度 `z`，沿单位射线的距离为 `z / -rdView.z`。若输入已是沿射线距离，可直接用于体积裁剪。

## 云层与烟羽的 Beer–Lambert 步进

用 slab 求射线与体素盒的进入/离开距离。某轴方向接近零时，单独检测原点是否位于该轴的范围内。将进入距离裁到近裁剪面，离开距离裁到最近不透明几何或远裁剪面。空区间直接返回零辐亮度和全透射。步长以世界单位计，先用约一个体素宽度的步长，再通过锚点验证误差。

```glsl
// t0/t1 form a clipped ray segment, and stepLength is positive.
// densityTex stores nonnegative density. sourceRgb(p) supplies linear
// in-scattered source color for the sample, including lighting.
vec4 marchVolume(vec3 ro, vec3 rd, float t0, float t1, float stepLength) {
    vec3 L = vec3(0.0);
    float Tr = 1.0;
    float span = max(t1 - t0, 0.0);
    int stepCount = int(ceil(span / stepLength));
    vec3 entry = ro + rd * t0;
    for (int i = 0; i < stepCount && Tr > 0.001; ++i) {
        float offset = float(i) * stepLength;
        float ds = max(0.0, min(stepLength, span - offset));
        vec3 p = entry + rd * (offset + 0.5 * ds);
        vec3 uvw = (p - volumeMin) / (volumeMax - volumeMin);
        float rho = max(texture(densityTex, uvw).r, 0.0);
        float segmentTr = exp(-rho * extinctionScale * ds);
        L += Tr * (1.0 - segmentTr) * sourceRgb(p);
        Tr *= segmentTr;
    }
    return vec4(L, 1.0 - Tr);
}
```

`extinctionScale` 负责标定每世界单位的消光。可先用已照亮的常量颜色做通路验证，再让 `sourceRgb` 使用光源颜色、相函数、散射反照率和向光透射率。预览可用低分辨率光照缓存近似向光透射。将相交的云和烟在同一射线积分中合并消光与散射，交错遮挡才会随相机变化。

## 行星边缘大气与光柱

用同心球表示地表和大气外壳。先求外壳射线区间，再用射线与地表的最近前向交点或场景深度裁剪远端。在区间内按高度 `h = max(length(p - center) - surfaceRadius, 0.0)` 取密度 `exp(-h / scaleHeight)`。积分沿视线的消光和入射太阳光的散射。边缘的掠射线在薄层中的积分更长，形成较亮的气辉。对每个采样点做太阳方向的地表遮挡测试，可建立昼夜交界。若仅做远景预览，可用解析球轮廓加渐变边缘作为代理。

光柱可用有界圆柱或圆锥定义，在局部径向用高斯或 `smoothstep` 控制核心和边缘。弱消光光柱在场景线性空间按 `beamRadiance += Tr * emission * ds` 积分。与烟羽共用射线时，在每步乘当前透射率并结合不透明深度裁剪。镜头眩光从高亮合成图提取，便于单独调节强度。

## 线性合成

固定两端的场景线性原色、工作白点和曝光约定。对体积结果采用预乘辐亮度 `L` 和透射率 `Tr`，依次组合。下式适用于体积位于不透明背景前面，已单独积分的 `L_beam` 须带完整遮挡和沿程透射。

```text
C_linear = L_volume + Tr_volume * C_background + L_beam
```

把 HDR beauty 与体积中间结果存成线性 EXR，检查高亮、边缘与透射率后再做显示映射。比较图可用常规 PNG/JPEG。所有锚点版本使用同一显示设置，便于辨认相机、模型和光照的变化。
