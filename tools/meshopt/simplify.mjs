// Called by tools/simplify.py: node simplify.mjs <in.bin> <out.bin>
// in:  uint32 nv, nf; float32 error (m), colour weight; float32 pos[3nv]; float32 col[3nv]; uint32 tri[3nf]
// out: uint32 tri[…]
import fs from "node:fs";
import { MeshoptSimplifier as M } from "meshoptimizer";
await M.ready; M.useExperimentalFeatures = true;                    // (the version with colours is still marked as experimental)
const b = fs.readFileSync(process.argv[2]), a = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const [nv, nf] = new Uint32Array(a, 0, 2), [err, w] = new Float32Array(a, 8, 2);
const pos = new Float32Array(a, 16, nv * 3), col = new Float32Array(a, 16 + nv * 12, nv * 3), tri = new Uint32Array(a, 16 + nv * 24, nf * 3);
const [out] = M.simplifyWithAttributes(tri, pos, 3, col, 3, [w, w, w], null, 0, err, ["ErrorAbsolute"]);
fs.writeFileSync(process.argv[3], Buffer.from(out.buffer, out.byteOffset, out.byteLength));
