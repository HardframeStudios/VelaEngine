"""Run in an isolated background Blender. Never save changes to the source."""
import collections
import math
import pathlib
import struct
import sys

import bpy
from mathutils import Matrix

out = pathlib.Path(sys.argv[-1])
if not bpy.data.filepath or not pathlib.Path(bpy.data.filepath).samefile(sys.argv[-2]):
    raise RuntimeError('Blender did not load the requested scene')
scene = bpy.context.scene
graph = bpy.context.evaluated_depsgraph_get()
axes = Matrix.Rotation(-math.pi / 2, 4, 'X')
counts = collections.Counter()


def component(stream, name, matrix, kind, rgb, power, a=0, b=0, aspect=0):
    position, q, _ = (axes @ matrix).decompose()
    label = name.encode()
    stream.write(struct.pack('<II14f', len(label), kind, *position, q.x, q.y, q.z, q.w,
                             *rgb, power, a, b, aspect))
    stream.write(label)


with (out / 'components').open('wb') as stream:
    for source in sorted(scene.objects, key=lambda o: o != scene.camera):
        if source.hide_render or source.name not in graph.objects:
            continue
        obj = source.evaluated_get(graph)
        data = obj.data
        if obj.type == 'CAMERA':
            if data.type != 'PERSP':
                raise ValueError('Only perspective cameras are supported: ' + obj.name)
            r = scene.render
            proj = obj.calc_matrix_camera(graph, x=r.resolution_x, y=r.resolution_y,
                                          scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y)
            fov = math.degrees(2 * math.atan(1 / proj[1][1]))
            component(stream, obj.name, obj.matrix_world, 5, (0, 0, 0), fov,
                      data.clip_start, data.clip_end, proj[1][1] / proj[0][0])
            counts['cameras'] += 1
        elif obj.type == 'LIGHT':
            kind = {'SUN': 1, 'POINT': 2, 'SPOT': 3, 'AREA': 4}[data.type]
            a, b = 0, 0
            if kind == 1:
                a = data.angle / 2
            elif kind == 3:
                a, b = data.spot_size / 2, data.spot_blend
            elif kind == 4:
                a = data.size
                b = data.size_y if data.shape in {'RECTANGLE', 'ELLIPSE'} else a
            component(stream, obj.name, obj.matrix_world, kind, data.color,
                      data.energy * 2 ** getattr(data, 'exposure', 0), a, b)
            counts[data.type] += 1
        elif obj.type in {'MESH', 'CURVE', 'FONT', 'SURFACE'}:
            mesh = obj.to_mesh()
            counts['triangles'] += len(mesh.loop_triangles)
            obj.to_mesh_clear()
    if scene.world and scene.world.node_tree:
        bg = next((n for n in scene.world.node_tree.nodes if n.type == 'BACKGROUND'), None)
        if bg and not any(i.is_linked for i in bg.inputs):
            component(stream, scene.world.name, Matrix.Identity(4), 6,
                      bg.inputs['Color'].default_value[:3], bg.inputs['Strength'].default_value)

if (out / 'blend_shaders.py').exists():
    sys.path.insert(0, str(out))
    from blend_shaders import bake_colors
    counts['Cycles color bakes'] = bake_colors(scene, graph)

# glTF recognizes direct Principled connections, not arbitrary procedural
# groups. Recover the underlying PBR inputs without changing the saved file.
for mat in bpy.data.materials:
    tree = mat.node_tree
    if not tree:
        continue
    for shader in [n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED']:
        for socket, types in [('Base Color', {'TEX_IMAGE'}), ('Normal', {'NORMAL_MAP'}),
                              ('Roughness', {'SEPARATE_COLOR'}), ('Metallic', {'SEPARATE_COLOR'})]:
            target = shader.inputs[socket]
            if not target.is_linked or target.links[0].from_node.type in types:
                continue
            counts['approximated inputs'] += 1
            source = target.links[0].from_node
            if socket == 'Base Color' and source.type == 'VALTORGB':
                tree.links.remove(target.links[0])
                target.default_value = source.color_ramp.evaluate(0.5)
                continue
            pending = collections.deque([target.links[0]])
            seen = set()
            while pending:
                link = pending.popleft()
                node = link.from_node
                if node in seen:
                    continue
                seen.add(node)
                if node.type in types:
                    tree.links.new(link.from_socket, target)
                    break
                if node.type not in {'TEX_IMAGE', 'NORMAL_MAP', 'SEPARATE_COLOR'}:
                    pending.extend(i.links[0] for i in node.inputs if i.is_linked)

print('Blender source:', dict(counts), flush=True)
result = bpy.ops.export_scene.gltf(
    filepath=str(out / 'scene.glb'), export_format='GLB', use_active_scene=True,
    use_renderable=True, export_apply=True, export_animations=False,
    export_skins=False, export_morph=False, export_vertex_color='ACTIVE',
    export_yup=True, export_lights=False, export_cameras=False)
if 'FINISHED' not in result:
    raise RuntimeError('Blender export cancelled')
