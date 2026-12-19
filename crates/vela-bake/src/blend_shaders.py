"""Cycles color bake for procedural, unwrapped-in-place static props."""
import bpy
import numpy as np


def ramp_shader(mat):
    if mat and mat.node_tree:
        output = next((n for n in mat.node_tree.nodes
                       if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
        if output and output.inputs['Surface'].is_linked:
            shader = output.inputs['Surface'].links[0].from_node
            if shader.type == 'BSDF_PRINCIPLED':
                base = shader.inputs['Base Color']
                if base.is_linked and base.links[0].from_node.type == 'VALTORGB':
                    return shader, output
    return None


def bake_colors(scene, graph):
    materials = {m for m in bpy.data.materials if ramp_shader(m)}
    objects = [o for o in scene.objects if o.type == 'MESH' and not o.hide_render
               and o.visible_get() and not o.data.uv_layers and o.material_slots
               and all(s.link == 'DATA' and s.material in materials for s in o.material_slots)]
    if not objects:
        return 0

    # Make a single world-space bake target. Tag corners before joining: the
    # active object comes first and Blender can reorder the remaining meshes.
    bpy.ops.object.select_all(action='DESELECT')
    view = bpy.context.view_layer
    pieces = []
    copies = {}
    offset = 0
    for obj in objects:
        mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
        for i, mat in enumerate(mesh.materials):
            if mat not in copies:
                copies[mat] = mat.copy()
            mesh.materials[i] = copies[mat]
        pieces.append((obj, mesh, offset))
        clone = bpy.data.objects.new('Atlas part', mesh.copy())
        scene.collection.objects.link(clone)
        clone.matrix_world = obj.matrix_world
        clone.select_set(True)
        ids = clone.data.attributes.new('vela_corner', 'INT', 'CORNER')
        end = offset + len(mesh.loops)
        ids.data.foreach_set('value', np.arange(offset, end, dtype=np.int32))
        offset = end
    view.objects.active = clone
    if len(pieces) > 1:
        bpy.ops.object.join()
    joined = view.objects.active
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(island_margin=0.001, scale_to_bounds=True)
    bpy.ops.object.mode_set(mode='OBJECT')
    indices = np.empty(offset, dtype=np.int32)
    joined.data.attributes['vela_corner'].data.foreach_get('value', indices)
    corners = np.empty((offset, 2), dtype=np.float32)
    joined.data.uv_layers.active.uv.foreach_get('vector', corners.ravel())
    uv = np.empty_like(corners)
    uv[indices] = corners
    for obj, mesh, start in pieces:
        mesh.uv_layers.new().uv.foreach_set('vector', uv[start:start + len(mesh.loops)].ravel())
        obj.modifiers.clear()
        obj.data = mesh

    # EMIT isolates linear pigment from scene lighting. A shared image keeps
    # the runtime layer count independent of the number of objects.
    atlas = bpy.data.images.new('Procedural pigment', width=2048, height=2048)
    targets = []
    for mat in copies.values():
        shader, output = ramp_shader(mat)
        tree = mat.node_tree
        emit = tree.nodes.new('ShaderNodeEmission')
        tree.links.new(shader.inputs['Base Color'].links[0].from_socket, emit.inputs[0])
        tree.links.new(emit.outputs[0], output.inputs['Surface'])
        image = tree.nodes.new('ShaderNodeTexImage')
        image.image = atlas
        tree.nodes.active = image
        targets.append((tree, shader, output, emit, image))
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 1
    scene.cycles.device = 'CPU'
    if 'FINISHED' not in bpy.ops.object.bake(type='EMIT', margin=4, use_clear=True):
        raise RuntimeError('Procedural color bake failed')
    atlas.pack()
    for tree, shader, output, emit, image in targets:
        tree.nodes.remove(emit)
        tree.links.new(shader.outputs[0], output.inputs['Surface'])
        tree.links.new(image.outputs[0], shader.inputs['Base Color'])
    bpy.data.objects.remove(joined, do_unlink=True)
    return len(pieces)
