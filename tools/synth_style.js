// Usage: node tools/synth_style.js <wasm> <model> <tokens> <out.wav> <pitch> <formant> <speed> <presence_db> <breath>
const fs = require('fs');
const [wasmPath, modelPath, text, outPath, p, f, s, e, b, w, l, a] = process.argv.slice(2);
const mod = new WebAssembly.Module(fs.readFileSync(wasmPath));
const ex = new WebAssembly.Instance(mod, {}).exports;
const mb = fs.readFileSync(modelPath);
ex.wasm_reset_all();
const mptr = ex.wasm_alloc(mb.length);
new Uint8Array(ex.memory.buffer, mptr, mb.length).set(mb);
if (!ex.tts_load(mptr, mb.length)) throw new Error('load failed');
ex.wasm_mark();
ex.wasm_reset();
const u8 = new TextEncoder().encode(text);
const ptr = ex.wasm_alloc(u8.length + 1);
const heap = new Uint8Array(ex.memory.buffer);
heap.set(u8, ptr); heap[ptr + u8.length] = 0;
ex.tts_set_style(parseFloat(p), parseFloat(f), parseFloat(s), parseFloat(e), parseFloat(b), parseFloat(w || '0'), parseFloat(l || '0'), parseFloat(a || '0'));
const n = ex.tts_synth(ptr);
if (n <= 0) throw new Error('synth failed');
const pcm = new Float32Array(ex.memory.buffer, ex.tts_pcm_ptr(), n).slice();
const buf = Buffer.alloc(44 + n * 2);
buf.write('RIFF', 0); buf.writeUInt32LE(36 + n * 2, 4); buf.write('WAVE', 8);
buf.write('fmt ', 12); buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20); buf.writeUInt16LE(1, 22);
buf.writeUInt32LE(24000, 24); buf.writeUInt32LE(48000, 28); buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34);
buf.write('data', 36); buf.writeUInt32LE(n * 2, 40);
for (let i = 0; i < n; i++) { let v = Math.max(-1, Math.min(1, pcm[i])); buf.writeInt16LE(Math.round(v * 32767), 44 + i * 2); }
fs.writeFileSync(outPath, buf);
console.log('ok', n);
