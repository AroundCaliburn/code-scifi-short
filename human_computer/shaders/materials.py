"""Scene-linear Cycles materials and the shared circuit-atlas lookup."""
import bpy

from sim.circuit_sim import (ATLAS_SIZE, CELL, COURT_TILE, DETAIL_GRID, MACRO_CELL, MACRO_SIZE, ORIGIN,
                             PYRAMID_ATLAS_CELL, PYRAMID_ATLAS_ORIGIN, RANK_ORIGIN, RANK_SPACING,
                             REGIMENT_FADE, VLSI_BUS_X, VLSI_BUS_Y, VLSI_CELL, VLSI_ORIGIN,
                             VLSI_RANK_SPACING, VLSI_SIZE)
from sim.stage_layout import PYRAMID_CENTER, PYRAMID_HALF, PYRAMID_TOP, PYRAMID_TREAD
from wlib.dae_loader import ASSETS

IVORY = (.89, .85, .77, 1.0)
INK = (.025, .025, .030, 1.0)


def image_file(path, data=False):
    image = bpy.data.images.load(str(path), check_existing=True)
    if data:
        image.colorspace_settings.name = "Non-Color"
    return image


def set_input(tree, target, value):
    if isinstance(value, bpy.types.NodeSocket):
        tree.links.new(value, target)
    else:
        target.default_value = value


def math(tree, op, a, b=0.0):
    node = tree.nodes.new("ShaderNodeMath")
    node.operation = op
    set_input(tree, node.inputs[0], a)
    set_input(tree, node.inputs[1], b)
    return node.outputs[0]


def combine(tree, a, b, c=0.0):
    node = tree.nodes.new("ShaderNodeCombineXYZ")
    for socket, value in zip(node.inputs, (a, b, c)):
        set_input(tree, socket, value)
    return node.outputs[0]


def split(tree, vector):
    node = tree.nodes.new("ShaderNodeSeparateXYZ")
    set_input(tree, node.inputs[0], vector)
    return tuple(node.outputs)


def remap(tree, value, lo, hi, a=0.0, b=1.0):
    node = tree.nodes.new("ShaderNodeMapRange")
    node.clamp = True
    node.interpolation_type = "SMOOTHSTEP"
    for socket, setting in zip(node.inputs, (value, lo, hi, a, b)):
        set_input(tree, socket, setting)
    return node.outputs[0]


def mix(tree, factor, a, b, blend="MIX"):
    node = tree.nodes.new("ShaderNodeMixRGB")
    node.blend_type = blend
    for socket, value in zip(node.inputs, (factor, a, b)):
        set_input(tree, socket, value)
    return node.outputs[0]


def noise(tree, vector, scale, detail=2.0, roughness=0.58):
    node = tree.nodes.new("ShaderNodeTexNoise")
    set_input(tree, node.inputs["Vector"], vector)
    node.inputs["Scale"].default_value = scale
    node.inputs["Detail"].default_value = detail
    node.inputs["Roughness"].default_value = roughness
    return node.outputs["Fac"]


def _new(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    return mat, mat.node_tree, mat.node_tree.nodes.get("Principled BSDF")


def solid(name, color, metal=0.0, rough=0.60, texture=0.0, emission=0.0, *, rain=False):
    mat, tree, shader = _new(name)
    rgba = (*color, 1)
    mat.diffuse_color = rgba
    shader.inputs["Base Color"].default_value = rgba
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = rough
    if emission:
        shader.inputs["Emission Color"].default_value = rgba
        shader.inputs["Emission Strength"].default_value = emission
    if texture:
        coord = tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]
        grain = noise(tree, coord, texture)
        dark = (*(0.57 * v for v in color), 1)
        light = (*(1.37 * v for v in color), 1)
        set_input(tree, shader.inputs["Base Color"], mix(tree, grain, dark, light))
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.24
        bump.inputs["Distance"].default_value = 0.042 if texture < 24 else 0.008
        set_input(tree, bump.inputs["Height"], grain)
        set_input(tree, shader.inputs["Normal"], bump.outputs[0])
    if rain:
        base = shader.inputs["Base Color"]
        color = base.links[0].from_socket if base.is_linked else rgba
        _rain_soak(tree, shader, color, rough, shader.inputs["Specular IOR Level"].default_value, .26)
    return mat


def _image_node(tree, image, coords):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    set_input(tree, node.inputs["Vector"], coords)
    return node.outputs["Color"]


def _normal_map(tree, color, strength):
    node = tree.nodes.new("ShaderNodeNormalMap")
    node.inputs["Strength"].default_value = strength
    set_input(tree, node.inputs["Color"], color)
    return node.outputs[0]


def asset_material(name, albedo, *, normal=None, spec=None, tint=(1, 1, 1, 1), rough=0.72):
    mat, tree, shader = _new(name)
    directory = ASSETS / "0ad/textures"
    uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    color = _image_node(tree, image_file(directory / albedo), uv)
    set_input(tree, shader.inputs["Base Color"], mix(tree, 1.0, color, tint, "MULTIPLY"))
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Specular IOR Level"].default_value = 0.24
    if normal:
        normal_color = _image_node(tree, image_file(directory / normal, data=True), uv)
        set_input(tree, shader.inputs["Normal"], _normal_map(tree, normal_color, 0.68))
    if spec:
        reflectivity = _image_node(tree, image_file(directory / spec, data=True), uv)
        set_input(tree, shader.inputs["Specular IOR Level"], remap(tree, reflectivity, 0, 1, 0.12, 0.45))
    return mat


def _band(tree, value, low, high):
    return math(tree, "MULTIPLY", math(tree, "GREATER_THAN", value, low),
                math(tree, "LESS_THAN", value, high))


def _frac_distance(tree, value, stride, origin=0.0):
    cells = math(tree, "MULTIPLY", math(tree, "SUBTRACT", value, origin), 1 / stride)
    return math(tree, "ABSOLUTE", math(tree, "SUBTRACT", math(tree, "FRACT", cells), 0.5))


def _tile_signal(tree, image, x, y, origin, step, slot):
    u = math(tree, "ADD", math(tree, "MULTIPLY", math(tree, "SUBTRACT", x, origin[0]),
                              1 / (step * ATLAS_SIZE[0])), slot / ATLAS_SIZE[0])
    v = math(tree, "MULTIPLY", math(tree, "SUBTRACT", y, origin[1]), 1 / (step * ATLAS_SIZE[1]))
    sample = tree.nodes.new("ShaderNodeTexImage")
    sample.image, sample.interpolation, sample.extension = image, "Linear", "CLIP"
    set_input(tree, sample.inputs["Vector"], combine(tree, u, v))
    channel = tree.nodes.new("ShaderNodeSeparateColor")
    set_input(tree, channel.inputs[0], sample.outputs["Color"])
    return channel.outputs[0]


def _court_signal(tree, image, x, y):
    """Address the nine packed court tiles without interpolation across adjacent courts."""
    def axis(coord, first, pitch, meters, pixels, offset):
        relative = math(tree, "SUBTRACT", coord, first)
        index = math(tree, "FLOOR", math(tree, "ADD", .50, math(tree, "DIVIDE", relative, pitch)))
        index = math(tree, "MINIMUM", 2, math(tree, "MAXIMUM", 0, index))
        inside = math(tree, "SUBTRACT", relative, math(tree, "MULTIPLY", index, pitch))
        local = math(tree, "MULTIPLY", math(tree, "ADD", inside, meters * .5), pixels / meters)
        local = math(tree, "MINIMUM", pixels - .001, math(tree, "MAXIMUM", .001, local))
        origin = math(tree, "MULTIPLY_ADD", index, pixels)
        origin.node.inputs[2].default_value = offset
        return math(tree, "ADD", local, origin)

    u = math(tree, "DIVIDE", axis(x, -219, 219, 172, COURT_TILE[0], MACRO_SIZE), ATLAS_SIZE[0])
    v = math(tree, "DIVIDE", axis(y, 126.5, 122, 92, COURT_TILE[1], DETAIL_GRID), ATLAS_SIZE[1])
    return _die_sample(tree, image, combine(tree, u, v), "Closest")[0]


def flag_cloth(white, hem=False, *, detail=False):
    """Dry two-sided linen. White has a fraction of real transmitted light."""
    name = ("Warm ivory linen" if white else "Ink-black linen") + (" / sewn hem" if hem else "")
    if detail:
        name += " / hero"
    mat, tree, shader = _new(name)
    color = IVORY if white else INK
    if hem:
        color = (*(c * .67 for c in color[:3]), 1)
    mat.diffuse_color = color
    uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    u, v, _ = split(tree, uv)
    warp = math(tree, "SINE", math(tree, "MULTIPLY", u, 558.0))
    weft = math(tree, "SINE", math(tree, "MULTIPLY", v, 417.0))
    weave = math(tree, "MULTIPLY", warp, weft)
    mottle = noise(tree, uv, 7.5, 2.0)
    dark = (*(c * .86 for c in color[:3]), 1)
    textile = mix(tree, mottle, dark, color)
    normal = tree.nodes.new("ShaderNodeBump")
    normal.inputs["Strength"].default_value = .28
    normal.inputs["Distance"].default_value = .0025 if hem else .00145
    set_input(tree, normal.inputs["Height"], weave)
    if detail:
        grain = noise(tree, uv, 184, 1.5)
        broad = noise(tree, uv, 23.0, 2.0)
        fray = remap(tree, math(tree, "ADD", v, math(tree, "MULTIPLY", broad, .11)), .06, .34, .72, 0)
        dirt = (.23, .154, .086, 1) if white else (.051, .035, .023, 1)
        textile = mix(tree, fray, textile, dirt)
        textile = mix(tree, .27, textile, mix(tree, broad, dark, color))
        under = tree.nodes.new("ShaderNodeBump")
        under.inputs["Strength"].default_value = .25
        under.inputs["Distance"].default_value = .0045
        set_input(tree, under.inputs["Height"], broad)
        set_input(tree, normal.inputs["Normal"], under.outputs[0])
        normal.inputs["Strength"].default_value = .52
        height = math(tree, "ADD", math(tree, "MULTIPLY", weave, .52), grain)
        if hem:
            edge_u = math(tree, "MINIMUM", u, math(tree, "SUBTRACT", 1, u))
            edge_v = math(tree, "MINIMUM", v, math(tree, "SUBTRACT", 1, v))
            along = math(tree, "LESS_THAN", edge_u, math(tree, "MULTIPLY", edge_v, .63))
            cross = mix(tree, along, math(tree, "MULTIPLY", edge_v, .63), edge_u)
            thread = remap(tree, math(tree, "ABSOLUTE", math(tree, "SUBTRACT", cross, .014)), .001, .004, 1, 0)
            stitch_u = remap(tree, _frac_distance(tree, u, .010), .22, .40, 1, 0)
            stitch_v = remap(tree, _frac_distance(tree, v, .016), .22, .40, 1, 0)
            stitches = math(tree, "MULTIPLY", thread, mix(tree, along, stitch_u, stitch_v))
            height = math(tree, "ADD", height, math(tree, "MULTIPLY", stitches, .65))
            textile = mix(tree, math(tree, "MULTIPLY", stitches, .63), textile,
                          (.65, .54, .39, 1) if white else (.075, .051, .033, 1))
        set_input(tree, normal.inputs["Height"], height)
    set_input(tree, shader.inputs["Base Color"], textile)
    set_input(tree, shader.inputs["Normal"], normal.outputs[0])
    shader.inputs["Roughness"].default_value = .82 if white else .90
    shader.inputs["Specular IOR Level"].default_value = .13 if white else .10
    if white:
        lit = tree.nodes.new("ShaderNodeBsdfTranslucent")
        set_input(tree, lit.inputs["Color"], textile)
        set_input(tree, lit.inputs["Normal"], normal.outputs[0])
        cloth = tree.nodes.new("ShaderNodeMixShader")
        cloth.inputs[0].default_value = .30 if detail else .28
        set_input(tree, cloth.inputs[1], shader.outputs[0])
        set_input(tree, cloth.inputs[2], lit.outputs[0])
        set_input(tree, tree.nodes.get("Material Output").inputs["Surface"], cloth.outputs[0])
    return mat


def atlas_coords(tree, position):
    x, y, _ = split(tree, position)

    def axis(coord, origin, size):
        return math(tree, "MULTIPLY", math(tree, "SUBTRACT", coord, origin), 1 / (MACRO_CELL * size))

    return combine(tree, axis(x, ORIGIN[0], ATLAS_SIZE[0]), axis(y, ORIGIN[1], ATLAS_SIZE[1]))


def _atlas(tree, image, position, interpolation):
    tile = tree.nodes.new("ShaderNodeTexImage")
    tile.image = image
    tile.interpolation = interpolation
    tile.extension = "CLIP"
    uv = atlas_coords(tree, position)
    set_input(tree, tile.inputs["Vector"], uv)
    channels = tree.nodes.new("ShaderNodeSeparateColor")
    set_input(tree, channels.inputs[0], tile.outputs["Color"])
    inside = math(tree, "LESS_THAN", split(tree, uv)[0], MACRO_SIZE / ATLAS_SIZE[0])
    return tuple(math(tree, "MULTIPLY", channel, inside)
                 for channel in (*channels.outputs[:3], tile.outputs["Alpha"]))


def _formation(tree, base, x, y, width, depth, origin, distance, coverage, state, point, *, die=False):
    """Filter soldier silhouettes, cast shadows and reflective cloth at the image footprint."""
    perturb = math(tree, "MULTIPLY", math(tree, "SUBTRACT", noise(tree, point, .26, 1.0), .5), .44)
    shifted_x = math(tree, "ADD", x, perturb)
    shifted_y = math(tree, "ADD", y, math(tree, "MULTIPLY", perturb, .62))
    shadow_y = _frac_distance(tree, math(tree, "ADD", shifted_y, .42), depth, origin[1])
    shadow_x = _frac_distance(tree, math(tree, "ADD", shifted_x, .20), width, origin[0])
    shadow = math(tree, "MULTIPLY", remap(tree, shadow_x, .034, .19, 1, 0),
                  remap(tree, shadow_y, .09, .42, 1, 0))
    cloth_x = _frac_distance(tree, math(tree, "SUBTRACT", shifted_x, .22), width, origin[0])
    cloth_y = _frac_distance(tree, math(tree, "SUBTRACT", shifted_y, .28), depth, origin[1])
    cloth = math(tree, "MULTIPLY", remap(tree, cloth_x, .142, .337, 1, 0),
                 remap(tree, cloth_y, .10, .277, 1, 0))
    # Blend to analytical area coverage as a rank moves below the pixel footprint.
    resolved_near, resolved_far = (920, 2850) if die else (1190, 3250)
    unresolved = remap(tree, distance, resolved_near, resolved_far, 0, 1)
    shadow = math(tree, "ADD", shadow, math(tree, "MULTIPLY", unresolved, math(tree, "SUBTRACT", .12, shadow)))
    cloth = math(tree, "ADD", cloth, math(tree, "MULTIPLY", unresolved, math(tree, "SUBTRACT", .129, cloth)))
    state = math(tree, "ADD", state, math(tree, "MULTIPLY", perturb, .26))
    color = mix(tree, remap(tree, state, .445, .555), INK, IVORY)
    grounded = mix(tree, math(tree, "MULTIPLY", coverage, shadow), base, (.024, .018, .015, 1))
    painted = mix(tree, math(tree, "MULTIPLY", coverage, cloth), grounded, color)
    relief = math(tree, "MULTIPLY", coverage, math(tree, "MULTIPLY", cloth, .59))
    shoulder_x = _frac_distance(tree, math(tree, "ADD", shifted_x, .08), width, origin[0])
    shoulder_y = _frac_distance(tree, math(tree, "ADD", shifted_y, .13), depth, origin[1])
    shoulder = math(tree, "MULTIPLY", remap(tree, shoulder_x, .056, .17, 1, 0),
                    remap(tree, shoulder_y, .055, .14, 1, 0))
    glint = math(tree, "MULTIPLY", coverage, math(tree, "MULTIPLY", shoulder,
                 remap(tree, distance, 835, 2550, .83, .10)))
    painted = mix(tree, glint, painted, (.42, .229, .104, 1))
    return painted, relief, glint


def _die_sample(tree, image, uv, interpolation):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image, node.interpolation, node.extension = image, interpolation, "CLIP"
    set_input(tree, node.inputs["Vector"], uv)
    channels = tree.nodes.new("ShaderNodeSeparateColor")
    set_input(tree, channels.inputs[0], node.outputs["Color"])
    return (*channels.outputs[:3], node.outputs["Alpha"])


def _die_uv(tree, x, y):
    scale = 1 / (VLSI_SIZE * VLSI_CELL)
    u = math(tree, "MULTIPLY", math(tree, "SUBTRACT", x, VLSI_ORIGIN[0]), scale)
    v = math(tree, "MULTIPLY", math(tree, "SUBTRACT", y, VLSI_ORIGIN[1]), scale)
    return u, v


def _die_ranks(tree, signal, module, point, x, y, soil, distance, exposed):
    state, level, _, ranks = signal
    terrace = remap(tree, level, .16, .84, 0, 1)
    bank_tone = mix(tree, _band(tree, module, .20, .30), (.068, .048, .036, 1), (.151, .108, .075, 1))
    bay = mix(tree, .75, soil, bank_tone)
    bay = mix(tree, terrace, (.024, .018, .015, 1), bay)
    rank_mask = math(tree, "MULTIPLY", ranks, math(tree, "MULTIPLY", terrace, exposed))
    bay, micro, bronze = _formation(tree, bay, x, y, VLSI_RANK_SPACING, VLSI_RANK_SPACING,
                                   VLSI_ORIGIN, distance, rank_mask, state, point, die=True)
    return bay, micro, bronze, terrace


def _die_paving(tree, x, y, module, packet):
    # Each routed texel is a 9 m lane. The transverse break leaves a hard slate joint
    # between lanes, with isolated amber reflections on the shared divider.
    east_west = _band(tree, module, VLSI_BUS_X - .025, VLSI_BUS_Y - .025)
    north_south = _band(tree, module, VLSI_BUS_Y - .025, .97)
    junction = math(tree, "GREATER_THAN", module, .97)
    lane_x = _frac_distance(tree, x, VLSI_CELL, VLSI_ORIGIN[0] + VLSI_CELL * .5)
    lane_y = _frac_distance(tree, y, VLSI_CELL, VLSI_ORIGIN[1] + VLSI_CELL * .5)
    x_joint = remap(tree, lane_x, .055, .15, 1, 0)
    y_joint = remap(tree, lane_y, .055, .15, 1, 0)
    divider = math(tree, "ADD", math(tree, "MULTIPLY", x_joint, north_south),
                   math(tree, "MULTIPLY", y_joint, east_west))
    slate = mix(tree, divider, (.043, .034, .027, 1), (.012, .010, .008, 1))
    slate = mix(tree, junction, slate, (.058, .044, .033, 1))
    lane_center = math(tree, "MAXIMUM",
                       math(tree, "MULTIPLY", east_west, remap(tree, lane_y, .20, .42, 1, 0)),
                       math(tree, "MULTIPLY", north_south, remap(tree, lane_x, .20, .42, 1, 0)))
    lane_center = math(tree, "MAXIMUM", lane_center, math(tree, "MULTIPLY", junction, .67))
    packets = math(tree, "MULTIPLY", lane_center, remap(tree, packet, .26, .92, .07, .86))
    slate = mix(tree, packets, slate, (.43, .273, .125, 1))
    run_x = remap(tree, _frac_distance(tree, x, 26.2, VLSI_ORIGIN[0]), .013, .043, 1, 0)
    run_y = remap(tree, _frac_distance(tree, y, 28.8, VLSI_ORIGIN[1]), .013, .043, 1, 0)
    spot_x = math(tree, "MULTIPLY", run_x, math(tree, "MULTIPLY", y_joint, east_west))
    spot_y = math(tree, "MULTIPLY", run_y, math(tree, "MULTIPLY", x_joint, north_south))
    spots = math(tree, "MULTIPLY", math(tree, "MAXIMUM", spot_x, spot_y),
                 remap(tree, packet, .31, .88, .08, .72))
    slate = mix(tree, spots, slate, (.68, .285, .051, 1))
    return slate, spots


def _die_surface(tree, image, point, soil, distance):
    """Recessed courtyards, parallel routing and 1.6 m rank detail for the outer die."""
    x, y, _ = split(tree, point)
    u, v = _die_uv(tree, x, y)
    uv = combine(tree, u, v)
    _, packet, module, _ = _die_sample(tree, image, uv, "Closest")
    border = math(tree, "MAXIMUM", math(tree, "ABSOLUTE", math(tree, "SUBTRACT", u, .5)),
                  math(tree, "ABSOLUTE", math(tree, "SUBTRACT", v, .5)))
    inside = remap(tree, border, .447, .4999, 1, 0)
    strength = tree.nodes.new("ShaderNodeValue")
    strength.name = "Wide shot floorplan strength"
    strength.outputs[0].default_value = 1
    blend = math(tree, "MULTIPLY", strength.outputs[0],
                 math(tree, "MULTIPLY", inside, math(tree, "GREATER_THAN", module, .08)))

    signal = _die_sample(tree, image, uv, "Linear")
    bay, micro, bronze, terrace = _die_ranks(tree, signal, module, point, x, y, soil, distance, 1.0)
    slate, spots = _die_paving(tree, x, y, module, packet)
    route = math(tree, "GREATER_THAN", module, .78)
    height = math(tree, "MULTIPLY", math(tree, "SUBTRACT", 1, route),
                  math(tree, "ADD", micro, math(tree, "MULTIPLY", terrace, 2.85)))
    return blend, mix(tree, route, bay, slate), height, math(tree, "MAXIMUM", bronze, spots), strength.outputs[0]


def _stone_pavers(tree, position, distance):
    x, y, _ = split(tree, position)
    grain = noise(tree, position, .71, 2.0)
    longitudinal = _frac_distance(tree, x, 2.45)
    transverse = _frac_distance(tree, y, 1.48)
    seam = remap(tree, math(tree, "MAXIMUM", longitudinal, transverse), .46, .497)
    joint = math(tree, "MULTIPLY", seam, remap(tree, distance, 150, 490, 1, 0))
    slate = mix(tree, grain, (.033, .026, .022, 1), (.088, .069, .050, 1))
    return mix(tree, joint, slate, (.025, .019, .016, 1))


def _rain_soak(tree, shader, color, roughness, dry_specular, pooled_roughness):
    """Darken the substrate and let water-smoothed highlights read through the storm."""
    rain = tree.nodes.new("ShaderNodeValue")
    rain.name = "Rain wetness"
    wetness = rain.outputs[0]
    wetness.default_value = 0.
    geo = tree.nodes.new("ShaderNodeNewGeometry")
    point = geo.outputs["Position"]
    broad = noise(tree, point, .080, 2.6, .61)
    patches = noise(tree, point, .55, 2.0, .60)
    basin = math(tree, "ADD", math(tree, "MULTIPLY", broad, .73), math(tree, "MULTIPLY", patches, .27))
    up = remap(tree, split(tree, geo.outputs["True Normal"])[2], .61, .94)
    puddle = math(tree, "MULTIPLY", up, remap(tree, basin, .52, .71))
    pooling = math(tree, "MULTIPLY", wetness, puddle)
    color = mix(tree, wetness, color, (.76, .76, .76, 1.), "MULTIPLY")
    color = mix(tree, pooling, color, (.75, .79, .83, 1.), "MULTIPLY")
    rough = tree.nodes.new("ShaderNodeMix")
    rough.data_type = "FLOAT"
    wet_roughness = remap(tree, puddle, 0., 1., .52, pooled_roughness)
    for index, value in ((0, wetness), (2, roughness), (3, wet_roughness)):
        set_input(tree, rough.inputs[index], value)
    specular = math(tree, "ADD", dry_specular, math(tree, "ADD", math(tree, "MULTIPLY", wetness, .035),
                                                   math(tree, "MULTIPLY", pooling, .11)))
    set_input(tree, shader.inputs["Base Color"], color)
    set_input(tree, shader.inputs["Roughness"], rough.outputs[0])
    set_input(tree, shader.inputs["Specular IOR Level"], specular)
    return color, pooling


def spine_paving():
    mat, tree, shader = _new("Central spine / trodden dark slate")
    geo = tree.nodes.new("ShaderNodeNewGeometry")
    position = geo.outputs["Position"]
    normal_z = split(tree, geo.outputs["True Normal"])[2]
    distance = tree.nodes.new("ShaderNodeCameraData").outputs["View Distance"]
    base = _stone_pavers(tree, position, distance)
    color, rough, normal = _apply_snow_blanket(tree, base, .93, geo.outputs["Normal"], position, normal_z, scale=.08)
    _rain_soak(tree, shader, color, rough, .08, .26)
    set_input(tree, shader.inputs["Normal"], normal)
    return mat


def die_plinth_material(floorplan):
    """The lifted deck reads the same animated world-space ranks as the loess below."""
    mat, tree, shader = _new("Die plinth deck / clocked micro-ranks")
    point = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    x, y, _ = split(tree, point)
    uv = combine(tree, *_die_uv(tree, x, y))
    module = _die_sample(tree, floorplan, uv, "Closest")[2]
    signal = _die_sample(tree, floorplan, uv, "Linear")
    distance = tree.nodes.new("ShaderNodeCameraData").outputs["View Distance"]
    bed = mix(tree, noise(tree, point, .19, 1.5), (.067, .056, .047, 1), (.136, .109, .083, 1))
    bay, micro, bronze, _ = _die_ranks(tree, signal, module, point, x, y, bed, distance, 1.0)
    set_input(tree, shader.inputs["Base Color"], bay)
    set_input(tree, shader.inputs["Roughness"], math(tree, "SUBTRACT", .91, math(tree, "MULTIPLY", bronze, .50)))
    set_input(tree, shader.inputs["Metallic"], math(tree, "MULTIPLY", bronze, .62))
    shader.inputs["Specular IOR Level"].default_value = .12
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .35
    bump.inputs["Distance"].default_value = .15
    set_input(tree, bump.inputs["Height"], micro)
    set_input(tree, shader.inputs["Normal"], bump.outputs[0])
    return mat


def _apply_snow_blanket(tree, color, roughness, bump_normal, point, normal_z, scale=.32):
    """Thick wind-drifted snow blanket that covers the ground completely in winter and melts organically."""
    snow_cover = tree.nodes.new("ShaderNodeValue")
    snow_cover.name = "Winter snow"
    snow_cover.outputs[0].default_value = 0.0
    cover = snow_cover.outputs[0]

    macro = noise(tree, point, scale, 3.0, .58)
    detail = noise(tree, point, scale * 4.2, 2.5, .55)
    drift = math(tree, "ADD", math(tree, "MULTIPLY", macro, .68), math(tree, "MULTIPLY", detail, .32))

    # Threshold recedes smoothly as snow_cover drops 1 -> 0; at cover=1.0 the entire shelf is 100% blanketed.
    threshold = math(tree, "SUBTRACT", 1.05, math(tree, "MULTIPLY", cover, 1.25))
    raw_mask = remap(tree, math(tree, "SUBTRACT", drift, threshold), -.09, .14, 0.0, 1.0)
    shelf = remap(tree, normal_z, .22, .68, 0.0, 1.0)
    # Full blanket on upward-facing surfaces during deep winter, gradually breaking into drifts during thaw.
    presence = remap(tree, cover, .0, .06, 0.0, 1.0)
    mask = math(tree, "MULTIPLY", presence, math(tree, "MULTIPLY", shelf, raw_mask))

    # Damp dark melt-water fringe along receding snow edges during the thaw.
    wet_band = remap(tree, math(tree, "SUBTRACT", drift, threshold), -.28, -.04, 0.0, 1.0)
    wet_mask = math(tree, "MULTIPLY", math(tree, "MULTIPLY", wet_band, math(tree, "SUBTRACT", 1.0, raw_mask)),
                    math(tree, "MULTIPLY", presence, math(tree, "SUBTRACT", 1.0, remap(tree, cover, .88, 1.0, 0.0, 1.0))))
    wet_color = mix(tree, math(tree, "MULTIPLY", wet_mask, .48), color, (.04, .035, .03, 1.0))

    # Thick wind-packed snow albedo with subtle blue-white shadow drift variation and soft pillowy normal.
    snow_albedo = mix(tree, remap(tree, macro, .22, .78), (.74, .82, .93, 1.0), (.92, .95, .99, 1.0))
    final_color = mix(tree, mask, wet_color, snow_albedo)

    wet_rough_node = tree.nodes.new("ShaderNodeMix")
    wet_rough_node.data_type = "FLOAT"
    set_input(tree, wet_rough_node.inputs[0], math(tree, "MULTIPLY", wet_mask, .65))
    set_input(tree, wet_rough_node.inputs[2], roughness)
    set_input(tree, wet_rough_node.inputs[3], .38)
    sparkle = remap(tree, noise(tree, point, 85.0, 2.0, .65), .62, .88, .82, .22)
    final_rough_node = tree.nodes.new("ShaderNodeMix")
    final_rough_node.data_type = "FLOAT"
    set_input(tree, final_rough_node.inputs[0], mask)
    set_input(tree, final_rough_node.inputs[2], wet_rough_node.outputs[0])
    set_input(tree, final_rough_node.inputs[3], sparkle)
    final_rough = final_rough_node.outputs[0]

    # Anisotropic wind-sculpted sastrugi dunes + powdery snow clumps.
    sastrugi = noise(tree, combine(tree, math(tree, "MULTIPLY", split(tree, point)[0], .35),
                                   math(tree, "MULTIPLY", split(tree, point)[1], 1.15),
                                   split(tree, point)[2]), scale * 1.8, 4.0, .64)
    powder = noise(tree, point, scale * 18.0, 3.0, .70)
    snow_h = math(tree, "ADD", math(tree, "MULTIPLY", sastrugi, .72), math(tree, "MULTIPLY", powder, .28))
    snow_bump = tree.nodes.new("ShaderNodeBump")
    snow_bump.inputs["Strength"].default_value = .44
    snow_bump.inputs["Distance"].default_value = .24
    set_input(tree, snow_bump.inputs["Height"], snow_h)
    # Blend surface normal smoothly toward soft snowdrift normal so thick snow buries rock texture.
    blend_normal = tree.nodes.new("ShaderNodeMix")
    blend_normal.data_type = "VECTOR"
    set_input(tree, blend_normal.inputs[0], mask)
    set_input(tree, blend_normal.inputs[4], bump_normal)
    set_input(tree, blend_normal.inputs[5], snow_bump.outputs[0])
    return final_color, final_rough, blend_normal.outputs[1]


def snow_drift_material():
    """Photorealistic offline Cycles deep snow with glacial subsurface scattering, sastrugi, and crystal glints."""
    mat, tree, shader = _new("Display Array / sculpted deep snowdrifts")
    point = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    x, y, z = split(tree, point)
    # Wind-carved sastrugi coordinates stretched along the blizzard direction.
    wind_vec = combine(tree, math(tree, "MULTIPLY", x, .42), math(tree, "MULTIPLY", y, 1.35), z)
    dunes = noise(tree, wind_vec, .68, 4.5, .62)
    clumps = noise(tree, point, 5.2, 4.0, .68)
    grains = noise(tree, point, 64.0, 2.5, .72)
    glints = noise(tree, point, 210.0, 1.5, .50)

    # Cool glacial-blue in drift troughs, luminous powdery white on crests.
    albedo = mix(tree, remap(tree, dunes, .20, .80), (.78, .85, .95, 1.0), (.95, .97, 1.0, 1.0))
    albedo = mix(tree, .18, albedo, mix(tree, clumps, (.72, .80, .91, 1.0), (1.0, 1.0, 1.0, 1.0)))
    set_input(tree, shader.inputs["Base Color"], albedo)

    # True subsurface scattering gives snow soft, powdery translucency instead of chalky white paint.
    shader.inputs["Subsurface Weight"].default_value = .72
    shader.inputs["Subsurface Scale"].default_value = .085
    shader.inputs["Subsurface Radius"].default_value = (.42, .70, 1.0)
    set_input(tree, shader.inputs["Roughness"], remap(tree, glints, .58, .86, .74, .16))
    shader.inputs["Specular IOR Level"].default_value = .52
    set_input(tree, shader.inputs["Coat Weight"], remap(tree, glints, .68, .88, .05, .85))
    shader.inputs["Coat Roughness"].default_value = .08

    # Layered 3D bump: macro wind-carved sastrugi + medium snow clumps + fine crystalline powder.
    height = math(tree, "ADD", math(tree, "MULTIPLY", dunes, .55),
                  math(tree, "ADD", math(tree, "MULTIPLY", clumps, .30),
                       math(tree, "MULTIPLY", grains, .15)))
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .52
    bump.inputs["Distance"].default_value = .075
    set_input(tree, bump.inputs["Height"], height)
    set_input(tree, shader.inputs["Normal"], bump.outputs[0])
    return mat


def die_slate_material(floorplan):
    mat, tree, shader = _new("Die viaduct / jointed slate")
    geo = tree.nodes.new("ShaderNodeNewGeometry")
    point = geo.outputs["Position"]
    normal_z = split(tree, geo.outputs["True Normal"])[2]
    x, y, _ = split(tree, point)
    _, packet, module, _ = _die_sample(tree, floorplan, combine(tree, *_die_uv(tree, x, y)), "Closest")
    paving, _ = _die_paving(tree, x, y, module, packet)
    distance = tree.nodes.new("ShaderNodeCameraData").outputs["View Distance"]
    base_color = mix(tree, .26, paving, _stone_pavers(tree, point, distance))
    color, rough, normal = _apply_snow_blanket(tree, base_color, .88, geo.outputs["Normal"], point, normal_z, scale=.06)
    _rain_soak(tree, shader, color, rough, .13, .26)
    set_input(tree, shader.inputs["Normal"], normal)
    return mat


def ground_material(image, floorplan):
    mat, tree, shader = _new("Dry Poly Haven loess / rank shadows and footpaths")
    position = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    white, _, _, present = _atlas(tree, image, position, "Linear")
    _, _, module, _ = _atlas(tree, image, position, "Closest")
    x, y, _ = split(tree, position)
    distance = tree.nodes.new("ShaderNodeCameraData").outputs["View Distance"]
    shale = noise(tree, position, .008, 3.0)
    sand = ASSETS / "polyhaven"
    uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    albedo = _image_node(tree, image_file(sand / "aerial_sand_Diffuse.jpg"), uv)
    nor = _image_node(tree, image_file(sand / "aerial_sand_nor_gl.jpg", data=True), uv)
    rough = _image_node(tree, image_file(sand / "aerial_sand_Rough.jpg", data=True), uv)
    dirt = mix(tree, shale, (.33, .26, .19, 1), (.72, .61, .49, 1))
    dirt = mix(tree, 1.0, albedo, dirt, "MULTIPLY")
    dirt = mix(tree, remap(tree, distance, 95, 380), dirt, (.37, .35, .32, 1), "MULTIPLY")

    # Wide roads resolve as dark slate, with physical lanterns for the isolated warm dots.
    cx = _frac_distance(tree, x, CELL, ORIGIN[0])
    cy = _frac_distance(tree, y, CELL, ORIGIN[1])
    horizontal = math(tree, "MAXIMUM", _band(tree, module, .91, .945),
                      math(tree, "GREATER_THAN", module, .98))
    vertical = math(tree, "GREATER_THAN", module, .945)
    along_x = math(tree, "MULTIPLY", horizontal, remap(tree, cy, .165, .325, 1, 0))
    along_y = math(tree, "MULTIPLY", vertical, remap(tree, cx, .165, .325, 1, 0))
    road = math(tree, "MAXIMUM", along_x, along_y)
    old_path = mix(tree, shale, (.073, .055, .041, 1), (.115, .085, .060, 1))
    paving = mix(tree, remap(tree, distance, 165, 385), old_path, _stone_pavers(tree, position, distance))
    dirt = mix(tree, road, dirt, paving)
    coverage = math(tree, "MULTIPLY", present, remap(tree, distance, *REGIMENT_FADE))
    # The plaza has actual pits, decks and treads with their own distant relief.
    in_core = math(tree, "MULTIPLY", _band(tree, x, -319, 319), _band(tree, y, 72, 421))
    coverage = math(tree, "MULTIPLY", coverage, math(tree, "SUBTRACT", 1, math(tree, "MAXIMUM", road, in_core)))
    start_x, start_y = RANK_ORIGIN
    dx, dy = RANK_SPACING
    color, relief, glint = _formation(tree, dirt, x, y, dx, dy, (start_x - dx/2, start_y - dy/2),
                                      distance, coverage, white, position)
    # The floorplan reserves the occupied courtyards and pyramid in atlas space.
    # It supplies ranks throughout the basin at every distance.
    amount, chip, trenches, shine, strength = _die_surface(tree, floorplan, position, dirt, distance)
    color = mix(tree, amount, color, chip)
    values = []
    for base, upgrade in ((relief, trenches), (glint, shine)):
        blended = math(tree, "MULTIPLY_ADD", math(tree, "SUBTRACT", upgrade, base), amount)
        set_input(tree, blended.node.inputs[2], base)
        values.append(blended)
    relief, glint = values

    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .22
    bump.inputs["Distance"].default_value = .22
    set_input(tree, bump.inputs["Height"], relief)
    set_input(tree, bump.inputs["Normal"], _normal_map(tree, nor, .46))
    sand_rough = remap(tree, rough, 0, 1, .90, .96)
    base_rough = math(tree, "SUBTRACT", sand_rough, math(tree, "MULTIPLY", glint, .53))
    normal_z = split(tree, tree.nodes.new("ShaderNodeNewGeometry").outputs["True Normal"])[2]
    color, final_rough, final_normal = _apply_snow_blanket(
        tree, color, base_rough, bump.outputs[0], position, normal_z, scale=.055,
    )
    color, pooling = _rain_soak(tree, shader, color, final_rough, .13, .30)
    set_input(tree, shader.inputs["Normal"], final_normal)
    set_input(tree, shader.inputs["Metallic"], math(tree, "MULTIPLY", glint, .62))
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    set_input(tree, diffuse.inputs["Color"], color)
    set_input(tree, diffuse.inputs["Normal"], final_normal)
    surface = tree.nodes.new("ShaderNodeMixShader")
    matte = remap(tree, distance, 65, 410, .04, 1)
    matte = math(tree, "MULTIPLY", matte, math(tree, "SUBTRACT", 1, math(tree, "MULTIPLY", pooling, .61)))
    set_input(tree, surface.inputs[0], math(tree, "MULTIPLY", matte, math(tree, "SUBTRACT", 1, glint)))
    set_input(tree, surface.inputs[1], shader.outputs[0])
    set_input(tree, surface.inputs[2], diffuse.outputs[0])
    set_input(tree, tree.nodes.get("Material Output").inputs["Surface"], surface.outputs[0])
    return mat, strength


def stone_material(name, tone, image=None, formation=None):
    """Flaked sandstone, with reflected micro-flags on the distant treads and pit floors."""
    mat, tree, shader = _new(name)
    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    point = geometry.outputs["Position"]
    x, y, z = split(tree, point)
    low, high = (*(c * .53 for c in tone), 1), (*(c * 1.46 for c in tone), 1)
    grain = noise(tree, point, 2.1, 3.0, .65)
    patches = noise(tree, point, .18, 2.5)
    stone = mix(tree, remap(tree, patches, .19, .78), low, high)
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .36
    bump.inputs["Distance"].default_value = .108
    set_input(tree, bump.inputs["Height"], grain)
    set_input(tree, shader.inputs["Normal"], bump.outputs[0])
    base_rough = .94
    base_normal = bump.outputs[0]
    if formation:
        dist = tree.nodes.new("ShaderNodeCameraData").outputs["View Distance"]
        blend_distance = math(tree, "SUBTRACT", dist, 62.0) if formation == "terrace" else dist
        active = remap(tree, blend_distance, *REGIMENT_FADE)
        up = math(tree, "GREATER_THAN", split(tree, geometry.outputs["True Normal"])[2], .74)
        active = math(tree, "MULTIPLY", active, up)
        if formation == "terrace":
            relative_y = math(tree, "SUBTRACT", y, PYRAMID_CENTER[1])
            ax, ay = math(tree, "ABSOLUTE", x), math(tree, "ABSOLUTE", relative_y)
            side = math(tree, "GREATER_THAN", ax, ay)
            across = math(tree, "ADD", math(tree, "MULTIPLY", side, relative_y),
                          math(tree, "MULTIPLY", math(tree, "SUBTRACT", 1, side), x))
            radius = math(tree, "MAXIMUM", ax, ay)
            aisles = math(tree, "GREATER_THAN", math(tree, "ABSOLUTE", across), 6.5)
            active = math(tree, "MULTIPLY", active, aisles)
            active = math(tree, "MULTIPLY", active, math(tree, "LESS_THAN", z, PYRAMID_TOP + .06))
            white = _tile_signal(tree, image, x, y, PYRAMID_ATLAS_ORIGIN, PYRAMID_ATLAS_CELL,
                                 MACRO_SIZE + DETAIL_GRID)
            stone, relief, glint = _formation(tree, stone, across, radius, 1.56, PYRAMID_TREAD,
                                              (0, PYRAMID_HALF), dist, active, white, point)
        else:
            white = _court_signal(tree, image, x, y)
            stone, relief, glint = _formation(tree, stone, x, y, 2.0, 2.3, (0, 0), dist, active, white, point)
        set_input(tree, shader.inputs["Metallic"], math(tree, "MULTIPLY", glint, .72))
        base_rough = math(tree, "SUBTRACT", .94, math(tree, "MULTIPLY", glint, .57))
        micro = tree.nodes.new("ShaderNodeBump")
        micro.inputs["Strength"].default_value = .24
        micro.inputs["Distance"].default_value = .16
        set_input(tree, micro.inputs["Height"], relief)
        set_input(tree, micro.inputs["Normal"], bump.outputs[0])
        base_normal = micro.outputs[0]
    normal_z = split(tree, geometry.outputs["True Normal"])[2]
    stone, final_rough, final_normal = _apply_snow_blanket(
        tree, stone, base_rough, base_normal, point, normal_z, scale=.085,
    )
    _rain_soak(tree, shader, stone, final_rough, .09, .28)
    set_input(tree, shader.inputs["Normal"], final_normal)
    return mat


def display_stone(*, mortar=False):
    """World-space sandstone grain with dark mortar and contact dust in the cut joints."""
    name = "Display Array / recessed mortar" if mortar else "Display Array / carved sandstone"
    mat, tree, shader = _new(name)
    point = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    sand = ASSETS / "polyhaven"
    coords = tree.nodes.new("ShaderNodeVectorMath")
    coords.operation = "SCALE"
    coords.inputs["Scale"].default_value = .74
    set_input(tree, coords.inputs[0], point)
    diffuse = tree.nodes.new("ShaderNodeTexImage")
    diffuse.image = image_file(sand / "aerial_sand_Diffuse.jpg")
    diffuse.projection, diffuse.projection_blend = "BOX", .23
    set_input(tree, diffuse.inputs["Vector"], coords.outputs[0])
    weather = noise(tree, point, 3.6, 4.0, .68)
    tones = ((.042, .033, .026, 1), (.091, .073, .055, 1)) if mortar else (
        (.24, .178, .127, 1), (.55, .443, .321, 1))
    base = mix(tree, remap(tree, weather, .21, .76), *tones)
    base = mix(tree, 1.0, base, diffuse.outputs["Color"], "MULTIPLY")
    pores = noise(tree, point, 51.0, 2.2, .61)
    chipped = noise(tree, point, 16.0, 3.0, .70)
    height = math(tree, "ADD", math(tree, "MULTIPLY", chipped, .65), math(tree, "MULTIPLY", pores, .20))
    height = math(tree, "ADD", height, math(tree, "MULTIPLY", diffuse.outputs["Color"], .18))
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .59 if mortar else .67
    bump.inputs["Distance"].default_value = .033 if mortar else .056
    set_input(tree, bump.inputs["Height"], height)
    cavity = tree.nodes.new("ShaderNodeAmbientOcclusion")
    cavity.samples = 5
    cavity.only_local = True
    cavity.inputs["Distance"].default_value = .15
    sediment = remap(tree, cavity.outputs["AO"], .19, .95, .57, 0)
    dirt = mix(tree, pores, (.025, .020, .016, 1), (.096, .073, .049, 1))
    color = mix(tree, sediment, base, dirt)
    normal_z = split(tree, tree.nodes.new("ShaderNodeNewGeometry").outputs["True Normal"])[2]
    color, final_rough, final_normal = _apply_snow_blanket(
        tree, color, .93, bump.outputs[0], point, normal_z, scale=.38,
    )
    set_input(tree, shader.inputs["Base Color"], color)
    set_input(tree, shader.inputs["Normal"], final_normal)
    set_input(tree, shader.inputs["Roughness"], final_rough)
    shader.inputs["Specular IOR Level"].default_value = .15
    return mat


def hero_brazier_material():
    mat, tree, shader = _new("Display cauldron / cast bronze and soot")
    uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    atlas = image_file(ASSETS / "0ad/textures/han_temple_cauldron.png")
    albedo = _image_node(tree, atlas, uv)
    flecks = noise(tree, uv, 112, 2.0)
    oxide = noise(tree, uv, 19, 3.2)
    bronze = mix(tree, 1, albedo, (.77, .54, .34, 1), "MULTIPLY")
    patina = mix(tree, remap(tree, oxide, .43, .68, 0, .66), bronze, (.067, .087, .066, 1))
    set_input(tree, shader.inputs["Base Color"], patina)
    shader.inputs["Metallic"].default_value = .71
    set_input(tree, shader.inputs["Roughness"], remap(tree, oxide, .18, .79, .32, .71))
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = .012
    bump.inputs["Strength"].default_value = .40
    set_input(tree, bump.inputs["Height"], math(tree, "ADD", flecks, math(tree, "MULTIPLY", albedo, .32)))
    set_input(tree, shader.inputs["Normal"], bump.outputs[0])
    return mat


def ridge_material(snowline):
    mat, tree, shader = _new(f"Eroded mountains / snowline {snowline} m")
    geo = tree.nodes.new("ShaderNodeNewGeometry")
    position = geo.outputs["Position"]
    x, y, elevation = split(tree, position)
    projected = tree.nodes.new("ShaderNodeVectorMath")
    projected.operation = "SCALE"
    set_input(tree, projected.inputs[0], position)
    projected.inputs["Scale"].default_value = .012
    sand = tree.nodes.new("ShaderNodeTexImage")
    sand.image = image_file(ASSETS / "polyhaven/aerial_sand_Diffuse.jpg")
    sand.projection = "BOX"
    sand.projection_blend = .43
    set_input(tree, sand.inputs["Vector"], projected.outputs[0])

    fractures = tree.nodes.new("ShaderNodeTexVoronoi")
    fractures.feature = "DISTANCE_TO_EDGE"
    fractures.inputs["Scale"].default_value = .044
    columns = combine(tree, math(tree, "ADD", x, math(tree, "MULTIPLY", elevation, .22)),
                      math(tree, "SUBTRACT", y, math(tree, "MULTIPLY", elevation, .13)),
                      math(tree, "MULTIPLY", elevation, .43))
    set_input(tree, fractures.inputs["Vector"], columns)
    crags = remap(tree, fractures.outputs["Distance"], .018, .12)
    cracks = noise(tree, position, .019, 5.0, .68)
    scree = noise(tree, position, .13, 3.0, .61)
    runoff = noise(tree, columns, .027, 3.0, .69)
    slope = split(tree, geo.outputs["Normal"])[2]
    exposed = remap(tree, slope, .30, .85, 1, 0)
    sandstone = mix(tree, remap(tree, scree, .24, .79), (.14, .091, .064, 1), (.43, .315, .227, 1))
    rock = mix(tree, math(tree, "MULTIPLY", crags, runoff), (.051, .060, .074, 1), (.26, .245, .21, 1))
    colored = mix(tree, exposed, sandstone, rock)
    base = mix(tree, .59, colored, sand.outputs["Color"], "MULTIPLY")
    weathered_line = math(tree, "ADD", elevation, math(tree, "MULTIPLY", math(tree, "SUBTRACT", cracks, .5), 88))
    high = remap(tree, weathered_line, snowline, snowline + 129)
    shelf = remap(tree, slope, .33, .91, 0, 1)
    gully = remap(tree, runoff, .31, .65, 1., .24)
    drifts = math(tree, "MULTIPLY", high, math(tree, "MULTIPLY", shelf, gully))
    frost = mix(tree, remap(tree, cracks, .25, .75), (.33, .43, .51, 1), (.75, .80, .81, 1))
    set_input(tree, shader.inputs["Base Color"], mix(tree, drifts, base, frost))
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .52
    bump.inputs["Distance"].default_value = 6.7
    chisel = math(tree, "ADD", math(tree, "MULTIPLY", crags, .41), math(tree, "MULTIPLY", scree, .16))
    set_input(tree, bump.inputs["Height"], math(tree, "ADD", cracks, chisel))
    set_input(tree, shader.inputs["Normal"], bump.outputs[0])
    shader.inputs["Roughness"].default_value = .94
    shader.inputs["Specular IOR Level"].default_value = .105
    return mat


def cauldron_volume(ignition, wind):
    """Turbulent, wind-sheared blackbody flame and soot over the coal bed."""
    mat, tree, _ = _new("Display hearth / turbulent blackbody fire and soot")
    clock = tree.nodes.new("ShaderNodeValue").outputs[0]
    position = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    generated = tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"]
    x, y, z = (math(tree, "SUBTRACT", axis, origin) for axis, origin in zip(split(tree, position), ignition))
    downwind = math(tree, "ADD", math(tree, "MULTIPLY", x, wind[0]), math(tree, "MULTIPLY", y, wind[1]))
    across = math(tree, "SUBTRACT", math(tree, "MULTIPLY", y, wind[0]), math(tree, "MULTIPLY", x, wind[1]))
    height = math(tree, "MAXIMUM", z, 0)
    bend = math(tree, "MULTIPLY", math(tree, "POWER", height, 1.42), 1.25)
    center = math(tree, "SUBTRACT", downwind, bend)
    advected = combine(tree, math(tree, "SUBTRACT", center, math(tree, "MULTIPLY", clock, .087)),
                       across, math(tree, "SUBTRACT", z, math(tree, "MULTIPLY", clock, .058)))
    cells = noise(tree, advected, 5.8, 2.3, .67)
    fine = noise(tree, advected, 14.2, 1.7, .61)
    turbulent = math(tree, "ADD", math(tree, "MULTIPLY", cells, .72), math(tree, "MULTIPLY", fine, .28))
    radial = math(tree, "SQRT", math(tree, "ADD", math(tree, "MULTIPLY", center, center),
                                    math(tree, "MULTIPLY", across, across)))
    fire_core = math(tree, "ADD", radial, math(tree, "MULTIPLY", height, .24))
    taper = remap(tree, fire_core, .038, .272, 1., 0.)
    tongues = remap(tree, turbulent, .355, .708)
    edge = remap(tree, z, -.045, .035)
    for axis in split(tree, generated):
        bounds = math(tree, "MULTIPLY", remap(tree, axis, .04, .16), remap(tree, axis, .79, .96, 1., 0.))
        edge = math(tree, "MULTIPLY", edge, bounds)
    flame = math(tree, "MULTIPLY", edge, math(tree, "MULTIPLY", taper, tongues))
    roll = noise(tree, advected, 2.6, 2.8, .64)
    smoke_curve = math(tree, "SUBTRACT", center, math(tree, "MULTIPLY", height, .23))
    radius = math(tree, "SQRT", math(tree, "ADD", math(tree, "MULTIPLY", smoke_curve, smoke_curve),
                                     math(tree, "MULTIPLY", across, across)))
    spread = math(tree, "ADD", .13, math(tree, "MULTIPLY", height, .39))
    envelope = remap(tree, math(tree, "DIVIDE", radius, spread), .16, 1.25, 1., 0.)
    soot = math(tree, "MULTIPLY", remap(tree, z, .07, .36), remap(tree, roll, .36, .72))
    smoke = math(tree, "MULTIPLY", edge, math(tree, "MULTIPLY", envelope, soot))

    volume = tree.nodes.new("ShaderNodeVolumePrincipled")
    for attribute in ("Density Attribute", "Temperature Attribute"):
        volume.inputs[attribute].default_value = ""
    volume.inputs["Color"].default_value = (.24, .20, .18, 1)
    volume.inputs["Anisotropy"].default_value = .36
    set_input(tree, volume.inputs["Density"], math(tree, "ADD", math(tree, "MULTIPLY", flame, .16),
                                                    math(tree, "MULTIPLY", smoke, 3.6)))
    set_input(tree, volume.inputs["Temperature"], remap(tree, flame, 0., .68, 1200., 3400.))
    set_input(tree, volume.inputs["Blackbody Intensity"], math(tree, "MULTIPLY", flame, 2.2))
    output = tree.nodes.get("Material Output")
    tree.links.remove(output.inputs["Surface"].links[0])
    set_input(tree, output.inputs["Volume"], volume.outputs[0])
    mat.cycles.volume_sampling = "DISTANCE"
    mat.cycles.volume_step_rate = .46
    return mat, clock


def drifting_dust(name, strength, frequency, speed, gate):
    """Procedural suspended loess, pinned to zero density at the domain boundary."""
    mat, tree, _ = _new(name)
    normalized = tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"]
    position = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    x, y, z = split(tree, normalized)
    edge = math(tree, "MULTIPLY", remap(tree, x, 0, .24), remap(tree, x, .76, 1, 1, 0))
    edge = math(tree, "MULTIPLY", edge, remap(tree, y, 0, .24))
    edge = math(tree, "MULTIPLY", edge, remap(tree, y, .76, 1, 1, 0))
    ceiling = remap(tree, z, .58, 1, 1, 0)
    edge = math(tree, "MULTIPLY", edge, math(tree, "MULTIPLY", remap(tree, z, 0, .085), ceiling))

    gate_dist = tree.nodes.new("ShaderNodeVectorMath")
    gate_dist.operation = "DISTANCE"
    set_input(tree, gate_dist.inputs[0], position)
    gate_dist.inputs[1].default_value = gate
    clearance = remap(tree, gate_dist.outputs["Value"], 25.0, 65.0)
    frame = tree.nodes.new("ShaderNodeValue")
    frame.name = "Dust advection frame"
    drift = combine(tree, *(math(tree, "MULTIPLY", frame.outputs[0], rate) for rate in speed))
    wind = tree.nodes.new("ShaderNodeVectorMath")
    wind.operation = "SUBTRACT"
    set_input(tree, wind.inputs[0], position)
    set_input(tree, wind.inputs[1], drift)
    wx, wy, wz = split(tree, wind.outputs[0])
    shear = math(tree, "ADD", wx, math(tree, "MULTIPLY", wz, 1.75))
    turbulence = combine(tree, math(tree, "MULTIPLY", shear, frequency[0]),
                         math(tree, "MULTIPLY", wy, frequency[1]), math(tree, "MULTIPLY", wz, frequency[2]))
    cloud = noise(tree, turbulence, 1.0, 3.3, .61)
    along, across, height = split(tree, turbulence)
    gusts = combine(tree, math(tree, "MULTIPLY", along, .58),
                    math(tree, "ADD", math(tree, "MULTIPLY", across, 2.55),
                         math(tree, "MULTIPLY", cloud, .63)), math(tree, "MULTIPLY", height, 1.32))
    filament = noise(tree, gusts, 1.7, 1.9, .58)
    clouds = math(tree, "ADD", math(tree, "MULTIPLY", cloud, .67), math(tree, "MULTIPLY", filament, .33))
    banks = remap(tree, clouds, .445, .748)
    density = math(tree, "MULTIPLY", edge, math(tree, "MULTIPLY", clearance, banks))
    volume = tree.nodes.new("ShaderNodeVolumePrincipled")
    volume.inputs["Density Attribute"].default_value = ""
    volume.inputs["Color"].default_value = (.73, .58, .40, 1)
    volume.inputs["Anisotropy"].default_value = .69
    output = tree.nodes.get("Material Output")
    tree.links.remove(output.inputs["Surface"].links[0])
    set_input(tree, output.inputs["Volume"], volume.outputs[0])
    mat.cycles.volume_sampling = "DISTANCE"
    mat.cycles.volume_step_rate = .82
    gain = tree.nodes.new("ShaderNodeValue")
    gain.name = "Weather dust density"
    gain.outputs[0].default_value = 1
    set_input(tree, volume.inputs["Density"], math(tree, "MULTIPLY", gain.outputs[0],
                                                   math(tree, "MULTIPLY", strength, density)))
    return mat, (frame.outputs[0], gain.outputs[0], volume.inputs["Color"])


def _face_mask(tree, exponent):
    facing = tree.nodes.new("ShaderNodeLayerWeight").outputs["Facing"]
    return math(tree, "POWER", math(tree, "SUBTRACT", 1., facing), exponent)


def airborne_mote(*, ember=False):
    name = "Airborne embers / incandescent orange" if ember else "Airborne dust / sunlit mineral grains"
    mat, tree, shader = _new(name)
    output = tree.nodes.get("Material Output")
    if ember:
        variation = tree.nodes.new("ShaderNodeObjectInfo").outputs["Random"]
        glow = tree.nodes.new("ShaderNodeEmission")
        set_input(tree, glow.inputs["Color"], mix(tree, variation, (1, .13, .025, 1), (1, .55, .12, 1)))
        set_input(tree, glow.inputs["Strength"], remap(tree, variation, 0, 1, 3.0, 8.8))
        set_input(tree, output.inputs["Surface"], glow.outputs[0])
        mat.cycles.emission_sampling = "NONE"
    else:
        frost = tree.nodes.new("ShaderNodeValue")
        frost.name = "Winter flurries"
        set_input(tree, shader.inputs["Base Color"], mix(tree, frost.outputs[0],
                  (.48, .34, .21, 1), (.95, .98, 1., 1)))
        shader.inputs["Roughness"].default_value = .90
        shader.inputs["Specular IOR Level"].default_value = .08
        transmission = tree.nodes.new("ShaderNodeBsdfTranslucent")
        set_input(tree, transmission.inputs["Color"], mix(tree, frost.outputs[0],
                  (.63, .48, .31, 1), (.95, .98, 1.0, 1)))
        light_through = tree.nodes.new("ShaderNodeMixShader")
        light_through.inputs[0].default_value = .55
        set_input(tree, light_through.inputs[1], shader.outputs[0])
        set_input(tree, light_through.inputs[2], transmission.outputs[0])
        ice_bounce = tree.nodes.new("ShaderNodeEmission")
        ice_bounce.inputs["Color"].default_value = (.78, .88, 1., 1)
        set_input(tree, ice_bounce.inputs["Strength"], math(tree, "MULTIPLY", frost.outputs[0], .34))
        lit = tree.nodes.new("ShaderNodeAddShader")
        set_input(tree, lit.inputs[0], light_through.outputs[0])
        set_input(tree, lit.inputs[1], ice_bounce.outputs[0])
        clear = tree.nodes.new("ShaderNodeBsdfTransparent")
        softness = tree.nodes.new("ShaderNodeMixShader")
        uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
        radius = tree.nodes.new("ShaderNodeVectorMath")
        radius.operation = "DISTANCE"
        set_input(tree, radius.inputs[0], uv)
        radius.inputs[1].default_value = (.5, .5, 0.)
        edge = remap(tree, radius.outputs["Value"], .14, .5, .90, 0.)
        glint = math(tree, "MAXIMUM", 0., math(tree, "SINE", math(tree, "MULTIPLY", radius.outputs["Value"], 32.)))
        set_input(tree, shader.inputs["Specular IOR Level"], remap(tree, glint, 0., 1., .08, .19))
        tumble = remap(tree, _face_mask(tree, 1.8), 0., 1., .45, 1.)
        feather = math(tree, "MULTIPLY", edge, tumble)
        set_input(tree, softness.inputs[0], remap(tree, frost.outputs[0], 0., 1., .58, feather))
        set_input(tree, softness.inputs[1], clear.outputs[0])
        set_input(tree, softness.inputs[2], lit.outputs[0])
        set_input(tree, output.inputs["Surface"], softness.outputs[0])
        mat.cycles.emission_sampling = "NONE"
    return mat


def rain_water():
    """Watery head glints and a tail that feathers to transparency along the ribbon UV."""
    mat, tree, shader = _new("Monsoon / tapered silver water")
    tree.nodes.remove(shader)
    u, v, _ = split(tree, tree.nodes.new("ShaderNodeTexCoord").outputs["UV"])
    head = math(tree, "MULTIPLY", remap(tree, v, .19, .85), remap(tree, v, .94, 1., 1., 0.))
    edge = remap(tree, math(tree, "ABSOLUTE", math(tree, "SUBTRACT", u, .5)), .19, .5, 1., 0.)
    glossy = tree.nodes.new("ShaderNodeBsdfAnisotropic")
    glossy.inputs["Color"].default_value = (.67, .81, 1., 1.)
    glossy.inputs["Roughness"].default_value = .06
    fresnel = tree.nodes.new("ShaderNodeFresnel")
    fresnel.inputs["IOR"].default_value = 1.333
    diffuse = tree.nodes.new("ShaderNodeBsdfTranslucent")
    diffuse.inputs["Color"].default_value = (.51, .65, .83, 1.)
    scatter = tree.nodes.new("ShaderNodeMixShader")
    set_input(tree, scatter.inputs[0], remap(tree, fresnel.outputs[0], 0., .36, .18, .86))
    set_input(tree, scatter.inputs[1], diffuse.outputs[0])
    set_input(tree, scatter.inputs[2], glossy.outputs[0])
    flash = tree.nodes.new("ShaderNodeValue")
    flash.name = "Lightning on rainfall"
    rim = tree.nodes.new("ShaderNodeEmission")
    rim.inputs["Color"].default_value = (.63, .79, .98, 1.)
    glint = math(tree, "MULTIPLY_ADD", flash.outputs[0], .952)
    glint.node.inputs[2].default_value = .561
    set_input(tree, rim.inputs["Strength"], math(tree, "MULTIPLY", glint, head))
    water = tree.nodes.new("ShaderNodeAddShader")
    set_input(tree, water.inputs[0], scatter.outputs[0])
    set_input(tree, water.inputs[1], rim.outputs[0])
    ray = tree.nodes.new("ShaderNodeCameraData").outputs["View Distance"]
    random = tree.nodes.new("ShaderNodeObjectInfo").outputs["Random"]
    coverage = remap(tree, random, .16, .91, .12, .34)
    coverage = math(tree, "MULTIPLY", coverage, remap(tree, ray, .8, 8., .14, 1.))
    face = remap(tree, _face_mask(tree, .7), 0., 1., .22, 1.)
    opacity = math(tree, "MULTIPLY", coverage, math(tree, "MULTIPLY", head, math(tree, "MULTIPLY", edge, face)))
    clear = tree.nodes.new("ShaderNodeBsdfTransparent")
    veil = tree.nodes.new("ShaderNodeMixShader")
    set_input(tree, veil.inputs[0], opacity)
    set_input(tree, veil.inputs[1], clear.outputs[0])
    set_input(tree, veil.inputs[2], water.outputs[0])
    set_input(tree, tree.nodes.get("Material Output").inputs["Surface"], veil.outputs[0])
    mat.cycles.emission_sampling = "NONE"
    return mat, flash.outputs[0]


def lightning_plasma():
    """Direct plasma core and tendrils with a smooth, front-only ionized sheath."""
    descriptors = (("White-blue core", (.95, .98, 1.), 10.),
                   ("Blue-violet corona", (.24, .50, 1.), 3.1),
                   ("Blue tendrils", (.58, .78, 1.), 4.2))
    palette, controls = [], []
    for slot, (label, color, peak) in enumerate(descriptors):
        mat, tree, shader = _new(f"Lightning / {label}")
        tree.nodes.remove(shader)
        plasma = tree.nodes.new("ShaderNodeEmission")
        plasma.inputs["Color"].default_value = (*color, 1.)
        plasma.inputs["Strength"].default_value = 0.
        surface = plasma.outputs[0]
        if slot == 1:
            clear = tree.nodes.new("ShaderNodeBsdfTransparent")
            blend = tree.nodes.new("ShaderNodeMixShader")
            geometry = tree.nodes.new("ShaderNodeNewGeometry")
            front = math(tree, "SUBTRACT", 1., geometry.outputs["Backfacing"])
            density = math(tree, "MULTIPLY", .53, math(tree, "MULTIPLY", _face_mask(tree, 3.55), front))
            set_input(tree, blend.inputs[0], density)
            set_input(tree, blend.inputs[1], clear.outputs[0])
            set_input(tree, blend.inputs[2], surface)
            surface = blend.outputs[0]
        set_input(tree, tree.nodes.get("Material Output").inputs["Surface"], surface)
        mat.cycles.emission_sampling = "NONE"
        palette.append(mat)
        controls.append((plasma.inputs["Strength"], peak))
    return palette, controls


def hoof_dust():
    """Soft translucent loess with a broken edge and a per-puff age envelope."""
    mat, tree, shader = _new("Courier trail / suspended hoof dust")
    uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    info = tree.nodes.new("ShaderNodeObjectInfo")
    u, v, _ = split(tree, uv)
    point = combine(tree, math(tree, "ADD", u, math(tree, "MULTIPLY", v, .35)), v,
                    math(tree, "MULTIPLY", info.outputs["Random"], 8))
    radius = tree.nodes.new("ShaderNodeVectorMath")
    radius.operation = "DISTANCE"
    set_input(tree, radius.inputs[0], uv)
    radius.inputs[1].default_value = (.5, .5, 0)
    edge = remap(tree, radius.outputs["Value"], .08, .49, 1, 0)
    curls = noise(tree, point, 3.6, 3.0, .68)
    wisps = noise(tree, combine(tree, math(tree, "MULTIPLY", u, .65), v, curls), 7.2, 2.0, .62)
    billows = math(tree, "ADD", math(tree, "MULTIPLY", curls, .77), math(tree, "MULTIPLY", wisps, .23))
    clouds = remap(tree, billows, .26, .72, .015, 1)
    density = math(tree, "MULTIPLY", edge, math(tree, "MULTIPLY", clouds, info.outputs["Alpha"]))
    shader.inputs["Base Color"].default_value = (.53, .42, .29, 1)
    shader.inputs["Roughness"].default_value = 1
    shader.inputs["Specular IOR Level"].default_value = 0
    translucency = tree.nodes.new("ShaderNodeBsdfTranslucent")
    translucency.inputs["Color"].default_value = (.70, .54, .36, 1)
    scatter = tree.nodes.new("ShaderNodeMixShader")
    scatter.inputs[0].default_value = .58
    set_input(tree, scatter.inputs[1], shader.outputs[0])
    set_input(tree, scatter.inputs[2], translucency.outputs[0])
    clear = tree.nodes.new("ShaderNodeBsdfTransparent")
    veil = tree.nodes.new("ShaderNodeMixShader")
    set_input(tree, veil.inputs[0], math(tree, "MULTIPLY", density, .38))
    set_input(tree, veil.inputs[1], clear.outputs[0])
    set_input(tree, veil.inputs[2], scatter.outputs[0])
    set_input(tree, tree.nodes.get("Material Output").inputs["Surface"], veil.outputs[0])
    return mat


def cloud_gobo(sun):
    """Three drifting cloud breaks cast continuous beams through the dust and onto the basin."""
    mat, tree, _ = _new("Sun stencil / three cloud breaks")
    position = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    x, y, z = split(tree, position)
    drift = tree.nodes.new("ShaderNodeValue")
    drift.outputs[0].default_value = 0
    px = math(tree, "SUBTRACT", x, math(tree, "MULTIPLY", z, float(sun[0] / sun[2])))
    py = math(tree, "SUBTRACT", y, math(tree, "MULTIPLY", z, float(sun[1] / sun[2])))
    px = math(tree, "ADD", px, drift.outputs[0])
    py = math(tree, "SUBTRACT", py, math(tree, "MULTIPLY", drift.outputs[0], .29))
    coords = combine(tree, px, py)
    cloud = noise(tree, coords, .00135, 2.0, .55)
    crosswind = math(tree, "SUBTRACT", math(tree, "MULTIPLY", px, .95),
                     math(tree, "MULTIPLY", py, .31))
    wavering = math(tree, "MULTIPLY", math(tree, "SUBTRACT", cloud, .50), 220)
    crosswind = math(tree, "ADD", crosswind, wavering)
    breaks = []
    for center, half_width in ((-756, 130), (-116, 166), (526, 142)):
        offset = math(tree, "ABSOLUTE", math(tree, "SUBTRACT", crosswind, center))
        breaks.append(remap(tree, offset, .61 * half_width, half_width, 1, 0))
    opening = math(tree, "MAXIMUM", math(tree, "MAXIMUM", breaks[0], breaks[1]), breaks[2])
    shaded = remap(tree, cloud, .28, .74, .095, .24)
    clearing = tree.nodes.new("ShaderNodeValue")
    clearing.name = "Sky clearing"
    shaded = math(tree, "ADD", shaded, clearing.outputs[0])
    transmit = math(tree, "ADD", shaded,
                    math(tree, "MULTIPLY", opening, math(tree, "SUBTRACT", .99, shaded)))
    shadow = tree.nodes.new("ShaderNodeBsdfTransparent")
    set_input(tree, shadow.inputs["Color"], transmit)
    set_input(tree, tree.nodes.get("Material Output").inputs["Surface"], shadow.outputs[0])
    return mat, (drift.outputs[0], clearing.outputs[0])


def wire_material():
    mat, tree, shader = _new("Diagnostic wireframe")
    shader.inputs["Base Color"].default_value = (0.025, 0.037, 0.052, 1)
    wire = tree.nodes.new("ShaderNodeWireframe")
    wire.use_pixel_size = True
    wire.inputs["Size"].default_value = 0.73
    glow = tree.nodes.new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = (0.82, 0.56, 0.28, 1)
    glow.inputs["Strength"].default_value = 0.8
    mix_shader = tree.nodes.new("ShaderNodeMixShader")
    for socket, value in zip(mix_shader.inputs, (wire.outputs[0], shader.outputs[0], glow.outputs[0])):
        set_input(tree, socket, value)
    set_input(tree, tree.nodes.get("Material Output").inputs["Surface"], mix_shader.outputs[0])
    return mat
