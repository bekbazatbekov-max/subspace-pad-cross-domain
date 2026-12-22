"""Export the PAD backbones (features + logit head) to ONNX.
Usage: python export_onnx.py OUT_DIR [--random] [--ckpt-dir DIR]
With --ckpt-dir, pad_{arch}y_s0.pt state dicts from the release are loaded; --random keeps untrained weights (for timing only)."""
import sys, os, torch, torch.nn as nn, torchvision
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
ck = sys.argv[sys.argv.index('--ckpt-dir') + 1] if '--ckpt-dir' in sys.argv else None
def make(arch):
    if arch == 'r18': m = torchvision.models.resnet18(weights=None); m.fc = nn.Linear(512, 1)
    elif arch == 'mnv2': m = torchvision.models.mobilenet_v2(weights=None); m.classifier[1] = nn.Linear(1280, 1)
    else: m = torchvision.models.mobilenet_v3_small(weights=None); m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
    return m
for arch in ['r18', 'mnv2', 'mnv3']:
    m = make(arch)
    if ck: m.load_state_dict(torch.load(os.path.join(ck, f'pad_{arch}y_s0.pt'), map_location='cpu'))
    m.eval(); p = os.path.join(out, f'pad_{arch}.onnx')
    torch.onnx.export(m, torch.rand(1, 3, 224, 224), p, input_names=['x'], output_names=['logit'], opset_version=17, dynamo=False)
    print('saved', p)
