// Writes khr.glb, the streams of KHR_meshopt_compression for tests/suite/meshopt.rs.
//
//   npm i meshoptimizer
//   node make_meshopt_khr.mjs <directory for the file>
//
// Every view is one stream: version 1 of the vertex codec with all its channels and ways to
// store a block, whole and cut short, and the filter COLOR. The fallback buffer is what the
// decoder of meshoptimizer makes of them.
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';

await MeshoptDecoder.ready;
await MeshoptEncoder.ready;
const EXT = 'KHR_meshopt_compression';
let seed = 1;
const random = (n) => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 16) % n;

const parts = [[], []];
const sizes = [0, 0];
const views = [];
function append(which, bytes) {
	const pad = (4 - (sizes[which] % 4)) % 4;
	parts[which].push(Buffer.alloc(pad), Buffer.from(bytes));
	sizes[which] += pad + bytes.length;
	return sizes[which] - bytes.length;
}
function stream(data, stride, filter) {
	const source = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
	const count = source.length / stride;
	const code = MeshoptEncoder.encodeVertexBufferLevel(source, count, stride, 3, 1);
	const decoded = new Uint8Array(source.length);
	MeshoptDecoder.decodeGltfBuffer(decoded, count, stride, code, 'ATTRIBUTES', filter);
	const extension = { buffer: 0, byteOffset: append(0, code), byteLength: code.length, byteStride: stride, count, mode: 'ATTRIBUTES' };
	if (filter) extension.filter = filter;
	views.push({ buffer: 1, byteOffset: append(1, decoded), byteLength: decoded.length, extensions: { [EXT]: extension } });
}
/** An element in words of four bytes: turned bits, steps in shorts and in bytes, noise, nothing. */
function mixed(count, words) {
	const out = new DataView(new ArrayBuffer(count * words * 4));
	const walk = new Int32Array(words * 4);
	for (let i = 0; i < count; i++)
		for (let w = 0; w < words; w++) {
			const at = (i * words + w) * 4;
			if (w % 5 === 0) out.setUint32(at, (walk[w * 4] ^= random(16) << 13) >>> 0, true);
			else if (w % 5 === 1) for (const k of [0, 1]) out.setUint16(at + k * 2, (walk[w * 4 + k] += random(600) - 200) & 65535, true);
			else if (w % 5 === 2) for (const k of [0, 1, 2, 3]) out.setUint8(at + k, (walk[w * 4 + k] += random(k < 2 ? 3 : 24) - 1) & 255);
			else if (w % 5 === 3) out.setUint32(at, (random(65536) << 16) | random(65536), true);
			else out.setUint32(at, 77, true);
		}
	return out;
}
for (const count of [1, 15, 16, 17, 256, 257, 300]) stream(mixed(count, 5), 20);
for (const words of [1, 2]) stream(mixed(290, words), words * 4);
stream(mixed(40, 64), 256);
const colors = Float32Array.from({ length: 290 * 4 }, (_, i) => (i % 4 === 3 ? (i >> 2) / 289 : 0.5 + 0.5 * Math.sin(i * 0.013 + (i % 4))));
for (const [stride, bits] of [[4, 8], [4, 5], [8, 16], [8, 11]]) stream(MeshoptEncoder.encodeFilterColor(colors, 290, stride, bits), stride, 'COLOR');

const json = {
	asset: { version: '2.0' },
	extensionsUsed: [EXT],
	extensionsRequired: [EXT],
	bufferViews: views,
	buffers: [
		{ byteLength: sizes[0] },
		{ byteLength: sizes[1], uri: `data:application/octet-stream;base64,${Buffer.concat(parts[1]).toString('base64')}`, extensions: { [EXT]: { fallback: true } } },
	],
};
const chunk = (type, data, fill) => {
	const body = Buffer.concat([data, Buffer.alloc((4 - (data.length % 4)) % 4, fill)]);
	const head = Buffer.alloc(8);
	head.writeUInt32LE(body.length, 0);
	head.write(type, 4, 'latin1');
	return Buffer.concat([head, body]);
};
const chunks = Buffer.concat([chunk('JSON', Buffer.from(JSON.stringify(json)), 32), chunk('BIN\0', Buffer.concat(parts[0]), 0)]);
const head = Buffer.alloc(12);
head.write('glTF', 0, 'latin1');
head.writeUInt32LE(2, 4);
head.writeUInt32LE(12 + chunks.length, 8);
writeFileSync(join(process.argv[2] ?? '.', 'khr.glb'), Buffer.concat([head, chunks]));
