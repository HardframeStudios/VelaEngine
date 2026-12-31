// Optional replay of a lab.py CPU case on the same ONNX graph and input:
// npm install --prefix target/npu/web --ignore-scripts onnxruntime-web@1.31.1 playwright-core
// CHROME=/path/to/chrome node tests/npu/web.mjs target/npu/sweep/mlp-64x4096-fp16-cpu.json
// Also accepts {shadows,morph,lights}-fp16-cpu.json: the real step-1
// input is replayed for inference only, not the surrounding native Hybrid frame.
// Add --experimental-webnn for an explicit Chromium flag trial. All routes are local.
// https://www.w3.org/TR/webnn/#dom-mlcontextoptions-accelerated is a preference,
// not hardware attestation. Older WebNN and ORT also accept the deviceType hint.
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { basename, dirname, extname, join, resolve } from 'node:path';

const args = process.argv.slice(2);
if (!args[0]) throw new Error('Pass a *-cpu.json request from lab.py');
const { case: test } = JSON.parse(readFileSync(args[0], 'utf8'));
if (!test || test.selection.endpoint) throw new Error('Expected a native ORT CPU reference');
const root = resolve('target/npu/web');
const require = createRequire(join(root, 'package.json'));
const { chromium } = require('playwright-core');
const dist = join(root, 'node_modules/onnxruntime-web/dist');
const experimental = args.includes('--experimental-webnn');
const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: experimental ? ['--enable-features=WebMachineLearningNeuralNetwork'] : [],
});
const assets = new Map([['/model', test.model], ['/input', test.input], ['/reference', test.output]]);
const report = { browser: browser.version(), experimental, model: basename(test.model), cases: [] };
try {
    // Separate pages: ORT uses different WASM bridges for WebGPU and WebNN.
    for (const provider of ['wasm', 'webgpu', 'webnn']) {
        const page = await browser.newPage();
        await page.route('**/*', route => {
            const url = new URL(route.request().url());
            if (url.origin !== 'http://localhost') return route.abort();
            const path = url.pathname;
            if (path === '/') return route.fulfill({ contentType: 'text/html', body:
                `<script type="module">import * as ort from '/ort.all.min.mjs'; globalThis.ort = ort;</script>` });
            if (assets.has(path)) return route.fulfill({ path: resolve(dirname(args[0]), assets.get(path)) });
            if (!/^\/ort[\w.-]+\.(mjs|wasm)$/.test(path)) return route.abort();
            return route.fulfill({ path: join(dist, basename(path)),
                contentType: extname(path) === '.mjs' ? 'text/javascript' : 'application/wasm' });
        });
        await page.goto('http://localhost/');
        const measurement = await page.evaluate(async ({ provider, warmup, samples }) => {
            if (provider === 'webnn' && !navigator.ml) return { unavailable: 'No WebNN' };
            if (provider === 'webgpu' && !navigator.gpu) return { unavailable: 'No WebGPU' };
            ort.env.wasm.numThreads = 1;
            let session;
            try {
                let ep = provider;
                if (provider === 'webnn') {
                    const context = await navigator.ml.createContext({
                        accelerated: true, powerPreference: 'low-power', deviceType: 'npu',
                    });
                    ep = { name: 'webnn', context, deviceType: 'npu' };
                }
                session = await ort.InferenceSession.create('/model', {
                    executionProviders: [ep],
                    extra: { session: { disable_cpu_ep_fallback: provider === 'wasm' ? '0' : '1' } },
                });
            } catch (error) {
                if (provider === 'wasm') throw error;
                return { unavailable: error.message };
            }
            const [{ name, type, shape }] = session.inputMetadata;
            const ArrayType = type === 'float16' ? Float16Array : Float32Array;
            const data = new ArrayType(await (await fetch('/input')).arrayBuffer());
            const reference = new ArrayType(await (await fetch('/reference')).arrayBuffer());
            const input = { [name]: new ort.Tensor(type, data, shape) };
            const times = [];
            for (let i = -warmup; i < samples; i++) {
                const start = performance.now();
                const result = await session.run(input);
                const elapsed = performance.now() - start;
                if (i >= 0) times.push(elapsed);
                result[session.outputNames[0]].dispose();
            }
            const output = (await session.run(input))[session.outputNames[0]].data;
            const actual = new ArrayType(output.buffer, output.byteOffset, output.length);
            if (actual.length !== reference.length) throw new Error('Wrong output size');
            let error = 0, energy = 0;
            for (let i = 0; i < actual.length; i++) {
                error += (actual[i] - reference[i]) ** 2;
                energy += reference[i] ** 2;
            }
            const relative_rmse = Math.sqrt(error / energy);
            if (!Number.isFinite(relative_rmse)) throw new Error('Non-finite output');
            times.sort((a, b) => a - b);
            await session.release();
            return { p50_ms: times[Math.ceil(0.5 * samples) - 1], p95_ms: times[Math.ceil(0.95 * samples) - 1], relative_rmse };
        }, { provider, samples: test.samples, warmup: test.warmup });
        report.cases.push({ requested: provider, ...measurement });
        await page.close();
    }
    console.log(JSON.stringify(report, null, 2));
} finally {
    await browser.close();
}
