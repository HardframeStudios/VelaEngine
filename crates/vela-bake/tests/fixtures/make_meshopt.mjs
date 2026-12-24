// Writes packed.glb and plain.glb, the files of tests/suite/meshopt.rs.
//
//   npm i meshoptimizer @gltf-transform/core @gltf-transform/extensions @gltf-transform/functions
//   node make_meshopt.mjs <directory for the two files>
//
// packed.glb holds every mode and filter of EXT_meshopt_compression. Its fallback buffer
// is what the decoder of meshoptimizer makes of the streams. plain.glb is the same scene
// in floats, decoded and dequantized by glTF Transform.
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { dequantize } from '@gltf-transform/functions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';

const out = process.argv[2] ?? '.';
await MeshoptDecoder.ready;
await MeshoptEncoder.ready;

const EXT = 'EXT_meshopt_compression';
const packed = [];
const plain = [];
const sizes = [0, 0];
const views = [];
const accessors = [];
function append(parts, which, bytes) {
	const pad = (4 - (sizes[which] % 4)) % 4;
	parts.push(new Uint8Array(pad), bytes);
	sizes[which] += pad + bytes.length;
	return sizes[which] - bytes.length;
}
const bytesOf = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
/** Compress `data` as `count` elements, keep the decoded bytes, add an accessor. */
function stream(data, count, mode, filter, accessor) {
	const source = bytesOf(data);
	const stride = source.length / count;
	const code = MeshoptEncoder.encodeGltfBuffer(source, count, stride, mode, 0);
	const decoded = new Uint8Array(count * stride);
	MeshoptDecoder.decodeGltfBuffer(decoded, count, stride, code, mode, filter);
	const extension = { buffer: 0, byteOffset: append(packed, 0, code), byteLength: code.length, byteStride: stride, count, mode };
	if (filter) extension.filter = filter;
	const view = { buffer: 1, byteOffset: append(plain, 1, decoded), byteLength: decoded.length, extensions: { [EXT]: extension } };
	const vertex = mode === 'ATTRIBUTES' && accessor.type !== 'SCALAR' && !accessor.animation;
	if (vertex) view.byteStride = stride;
	delete accessor.animation;
	views.push(view);
	accessors.push({ bufferView: views.length - 1, count, ...accessor });
	return accessors.length - 1;
}

// A bent sheet: 17 x 17 vertices, more than one block of a vertex stream.
const SIDE = 17;
const COUNT = SIDE * SIDE;
const at = (i) => [(i % SIDE) / (SIDE - 1), Math.floor(i / SIDE) / (SIDE - 1)];
const height = (u, v) => 0.4 * Math.sin(3 * u + v) * Math.cos(2 * v);
const rows = (width, f) => Float32Array.from({ length: COUNT * width }, (_, i) => f(...at(Math.floor(i / width)))[i % width]);
const unit = (v) => v.map((c) => c / Math.hypot(...v));
const slope = (u, v) => [0.6 * Math.cos(3 * u + v) * Math.cos(2 * v), 0.2 * Math.cos(3 * u + v) * Math.cos(2 * v) - 0.4 * Math.sin(3 * u + v) * Math.sin(2 * v)];
const normal = (u, v) => unit([-slope(u, v)[0], -slope(u, v)[1], 1]);
const tangent = (u, v) => unit([1, 0, slope(u, v)[0]]);
const position = (u, v) => [2 * u - 1, 2 * v - 1, height(u, v)];
const quantize = (Type, max, width, padded, f) => {
	const a = new Type(COUNT * padded);
	for (let i = 0; i < COUNT; i++) f(...at(i)).forEach((c, k) => (a[i * padded + k] = Math.round(c * max)));
	return a;
};
const bounds = (a, padded) => {
	const min = [Infinity, Infinity, Infinity];
	const max = [-Infinity, -Infinity, -Infinity];
	a.forEach((c, i) => {
		if (i % padded < 3) {
			min[i % padded] = Math.min(min[i % padded], c);
			max[i % padded] = Math.max(max[i % padded], c);
		}
	});
	return { min, max };
};

const list = [];
for (let y = 0; y + 1 < SIDE; y++)
	for (let x = 0; x + 1 < SIDE; x++) {
		const a = y * SIDE + x;
		list.push(a, a + 1, a + SIDE + 1, a, a + SIDE + 1, a + SIDE);
	}
// Shuffled triangles make the index stream use explicit vertices too.
const mixed = [];
for (let i = 0; i < list.length / 3; i++) mixed.push(...list.slice(((i * 7) % (list.length / 3)) * 3).slice(0, 3));

const shorts = quantize(Int16Array, 32767, 3, 4, position);
const integers = quantize(Int16Array, 1000, 3, 4, position);
const oct = (f, stride, bits, w) => MeshoptEncoder.encodeFilterOct(rows(4, (u, v) => [...f(u, v), w(u, v)]), COUNT, stride, bits);
const side = (u) => (u < 0.5 ? 1 : -1);
const signed = { normalized: true, type: 'VEC3' };

const first = {
	POSITION: stream(shorts, COUNT, 'ATTRIBUTES', undefined, { componentType: 5122, ...signed, ...bounds(shorts, 4) }),
	NORMAL: stream(oct(normal, 4, 8, () => 0), COUNT, 'ATTRIBUTES', 'OCTAHEDRAL', { componentType: 5120, ...signed }),
	TANGENT: stream(oct(tangent, 8, 12, side), COUNT, 'ATTRIBUTES', 'OCTAHEDRAL', { componentType: 5122, normalized: true, type: 'VEC4' }),
	TEXCOORD_0: stream(quantize(Uint16Array, 65535, 2, 2, (u, v) => [u, v]), COUNT, 'ATTRIBUTES', undefined, { componentType: 5123, normalized: true, type: 'VEC2' }),
	TEXCOORD_1: stream(MeshoptEncoder.encodeFilterExp(rows(2, (u, v) => [3 * u - 7, v * v]), COUNT, 8, 15), COUNT, 'ATTRIBUTES', 'EXPONENTIAL', { componentType: 5126, type: 'VEC2' }),
	COLOR_0: stream(quantize(Uint8Array, 255, 4, 4, (u, v) => [u, v, 1 - u, 0.5]), COUNT, 'ATTRIBUTES', undefined, { componentType: 5121, normalized: true, type: 'VEC4' }),
};
const triangles = stream(Uint16Array.from(mixed), mixed.length, 'TRIANGLES', undefined, { componentType: 5123, type: 'SCALAR' });
const second = {
	POSITION: stream(integers, COUNT, 'ATTRIBUTES', undefined, { componentType: 5122, type: 'VEC3', ...bounds(integers, 4) }),
	NORMAL: stream(oct(normal, 8, 16, () => 0), COUNT, 'ATTRIBUTES', 'OCTAHEDRAL', { componentType: 5122, ...signed }),
	TEXCOORD_0: stream(quantize(Uint16Array, 4095, 2, 2, (u, v) => [u, v]), COUNT, 'ATTRIBUTES', undefined, { componentType: 5123, type: 'VEC2' }),
};
const strip = Uint32Array.from({ length: SIDE * 2 }, (_, i) => (i >> 1) + (i % 2 ? SIDE : 0));
const sequence = stream(strip, strip.length, 'INDICES', undefined, { componentType: 5125, type: 'SCALAR' });

const KEYS = 20;
const times = Float32Array.from({ length: KEYS }, (_, i) => i / 10);
const turns = Float32Array.from({ length: KEYS * 4 }, (_, i) => {
	const angle = Math.floor(i / 4) * 0.4;
	return [0, 0.6 * Math.sin(angle), 0.8 * Math.sin(angle), Math.cos(angle)][i % 4];
});
const moves = Float32Array.from({ length: KEYS * 3 }, (_, i) => (i % 3) * 5 + Math.sin(i));
const input = stream(times, KEYS, 'ATTRIBUTES', undefined, { componentType: 5126, type: 'SCALAR', min: [0], max: [times[KEYS - 1]] });
const rotation = stream(MeshoptEncoder.encodeFilterQuat(turns, KEYS, 8, 12), KEYS, 'ATTRIBUTES', 'QUATERNION', { componentType: 5122, normalized: true, type: 'VEC4', animation: true });
const translation = stream(MeshoptEncoder.encodeFilterExp(moves, KEYS, 12, 12), KEYS, 'ATTRIBUTES', 'EXPONENTIAL', { componentType: 5126, type: 'VEC3', animation: true });

const join1 = (parts) => Buffer.concat(parts.map((p) => Buffer.from(p)));
const png = 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR42mM4EaWhEXWCAUIBACQmBSkb2QKZAAAAAElFTkSuQmCC';
const map = (texCoord, extensions) => ({ pbrMetallicRoughness: { baseColorTexture: { index: 0, texCoord, ...(extensions && { extensions }) } } });
const extensions = [EXT, 'KHR_mesh_quantization', 'KHR_texture_transform'];
const json = {
	asset: { version: '2.0' },
	extensionsUsed: extensions,
	extensionsRequired: extensions,
	scene: 0,
	scenes: [{ nodes: [0] }],
	nodes: [
		{ children: [1, 2], translation: [3, -1, 2], rotation: [0, 0.6, 0, 0.8], scale: [2, 1, 0.5] },
		{ mesh: 0, translation: [0.25, 0, 0], scale: [1.5, 1.5, 1.5] },
		{ mesh: 1, translation: [0, 4, 0], scale: [0.001, 0.001, 0.001] },
	],
	meshes: [
		{ primitives: [0, 1].map((material) => ({ attributes: first, indices: triangles, material })) },
		{ primitives: [{ attributes: second, indices: sequence, mode: 5, material: 2 }] },
	],
	materials: [map(0), map(1), map(0, { KHR_texture_transform: { offset: [0.5, 0.25], scale: [1 / 4095, 2 / 4095] } })],
	textures: [{ source: 0 }],
	images: [{ uri: `data:image/png;base64,${png}` }],
	animations: [
		{
			samplers: [
				{ input, output: rotation },
				{ input, output: translation },
			],
			channels: [
				{ sampler: 0, target: { node: 1, path: 'rotation' } },
				{ sampler: 1, target: { node: 1, path: 'translation' } },
			],
		},
	],
	accessors,
	bufferViews: views,
	buffers: [
		{ byteLength: sizes[0] },
		{
			byteLength: sizes[1],
			uri: `data:application/octet-stream;base64,${join1(plain).toString('base64')}`,
			extensions: { [EXT]: { fallback: true } },
		},
	],
};
const chunk = (type, data, fill) => {
	const body = Buffer.concat([data, Buffer.alloc((4 - (data.length % 4)) % 4, fill)]);
	const head = Buffer.alloc(8);
	head.writeUInt32LE(body.length, 0);
	head.write(type, 4, 'latin1');
	return Buffer.concat([head, body]);
};
const chunks = Buffer.concat([chunk('JSON', Buffer.from(JSON.stringify(json)), 32), chunk('BIN\0', join1(packed), 0)]);
const head = Buffer.alloc(12);
head.write('glTF', 0, 'latin1');
head.writeUInt32LE(2, 4);
head.writeUInt32LE(12 + chunks.length, 8);
writeFileSync(join(out, 'packed.glb'), Buffer.concat([head, chunks]));

const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder });
const doc = await io.read(join(out, 'packed.glb'));
await doc.transform(dequantize());
for (const e of doc.getRoot().listExtensionsUsed()) if (e.extensionName !== 'KHR_texture_transform') e.dispose();
await io.write(join(out, 'plain.glb'), doc);
