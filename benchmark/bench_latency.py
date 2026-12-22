"""CPU latency of the PAD backbones (ONNX Runtime, batch 1, one thread) and of the subspace head.
Usage: python bench_latency.py ONNX_DIR [threads]
ONNX_DIR holds pad_r18.onnx, pad_mnv2.onnx, pad_mnv3.onnx (any subset).
Latency does not depend on the weights, so untrained exports (export_onnx.py --random) give the same timings."""
import sys, os, time, platform, numpy as np, onnxruntime as ort
D = sys.argv[1]; T = int(sys.argv[2]) if len(sys.argv) > 2 else 1
print('CPU:', platform.processor() or platform.machine(), '| threads:', T)
x = np.random.rand(1, 3, 224, 224).astype(np.float32)
for f in ['pad_r18.onnx', 'pad_mnv2.onnx', 'pad_mnv3.onnx']:
    p = os.path.join(D, f)
    if not os.path.exists(p): continue
    so = ort.SessionOptions(); so.intra_op_num_threads = T; so.inter_op_num_threads = 1
    s = ort.InferenceSession(p, so, providers=['CPUExecutionProvider']); n = s.get_inputs()[0].name
    for _ in range(20): s.run(None, {n: x})
    t = []
    for _ in range(200):
        a = time.perf_counter(); s.run(None, {n: x}); t.append(time.perf_counter() - a)
    print(f'{f:22s} median {1000 * np.median(t):6.1f} ms   p95 {1000 * np.percentile(t, 95):6.1f} ms')
# subspace head: 512-d features, rank 20, 16 classes (11 source + 5 target)
rng = np.random.default_rng(0); F = rng.standard_normal((1700, 512)).astype(np.float32); F /= np.linalg.norm(F, axis=1, keepdims=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from subspace_head import SubspaceHead
h = SubspaceHead(rank=20); t = []
for c in range(16):
    a = time.perf_counter(); h.add_class(F[c * 100:(c + 1) * 100], live=(c in (0, 11))); t.append(time.perf_counter() - a)
q = F[1600:1601]; ts = []
for _ in range(500):
    a = time.perf_counter(); h.score(q); ts.append(time.perf_counter() - a)
print(f'head: enrol one class (100 frames) {1000 * np.median(t):.2f} ms | score one frame {1000 * np.median(ts):.3f} ms | '
      f'parameters {h.nbytes() / 1024:.0f} kB for {len(h.classes)} classes (float32)')
