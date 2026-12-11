"""Export an LM 5 checkpoint (variant A or B, base size) to ONNX with an external KV cache, same graph layout as
export_onnx_lm4.py (the architecture is unchanged; only the vocabulary grew to 8,302), then make an fp16-weight copy
(weights stored in fp16, Cast to fp32 at run time, so it works in onnxruntime-web WASM) and check both against the
PyTorch model on real validation tokens. CPU only.

Inputs : ids [1,T] int64, pos0 [1] int64, k0..k11 / v0..v11 [P,H,D] float32 (cache so far; P may be 0)
Outputs: logits [V] for the last position, nk0..nk11 / nv0..nv11 [T,H,D] (only the NEW rows; JS appends them)

    py -3.12 export_onnx_lm5.py A     ->  web5\lm5_A_step.onnx, web5\lm5_A_step_fp16.onnx
    py -3.12 export_onnx_lm5.py B
"""
import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch, torch.nn as nn
import onnx
from onnx import numpy_helper, TensorProto, helper
import onnxruntime as ort
from model import GPT, Config

H0 = os.path.dirname(os.path.abspath(__file__))
V = sys.argv[1].upper() if len(sys.argv) > 1 else "B"
CK = os.path.join(H0, f"checkpoints_lm5_{V}_base", "best.pt")
OUTD = os.path.join(H0, "web5"); os.makedirs(OUTD, exist_ok=True)
ck = torch.load(CK, map_location="cpu", weights_only=False)
cfg = ck["cfg"]
L, Hh, E = cfg["n_layer"], cfg["n_head"], cfg["n_embd"]
D = E // Hh


class Step(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, ids, pos0, *past):
        m = self.m
        T = ids.shape[1]
        pos = pos0[0] + torch.arange(T)
        x = m.tok(ids) + m.pos(pos)[None]
        P = past[0].shape[0]
        j = torch.arange(P + T)[None, :]
        i = (P + torch.arange(T))[:, None]
        mask = torch.where(j <= i, 0.0, -1e9)
        new_k, new_v = [], []
        for l, b in enumerate(m.blocks):
            h = b.ln1(x)
            q, k, v = b.attn.qkv(h).split(E, 2)
            q = q.view(T, Hh, D).transpose(0, 1)
            k = k.view(T, Hh, D); v = v.view(T, Hh, D)
            new_k.append(k); new_v.append(v)
            kk = torch.cat([past[l], k], 0).transpose(0, 1)
            vv = torch.cat([past[L + l], v], 0).transpose(0, 1)
            att = (q @ kk.transpose(1, 2)) / (D ** 0.5) + mask
            y = (att.softmax(-1) @ vv).transpose(0, 1).reshape(1, T, E)
            x = x + b.attn.proj(y)
            x = x + b.mlp(b.ln2(x))
        logits = m.head(m.ln(x[:, -1:]))[0, 0]
        return (logits, *new_k, *new_v)


def to_fp16_storage(src, dst):
    m = onnx.load(src)
    inits, nodes, remap = [], [], {}
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 1024:
            t16 = numpy_helper.from_array(arr.astype(np.float16), init.name + "__f16")
            inits.append(t16)
            nodes.append(helper.make_node("Cast", [t16.name], [init.name + "__cast"], to=TensorProto.FLOAT))
            remap[init.name] = init.name + "__cast"
        else:
            inits.append(init)
    for n in m.graph.node:
        for i, nm in enumerate(n.input):
            if nm in remap:
                n.input[i] = remap[nm]
    old = list(m.graph.node)
    del m.graph.initializer[:]; m.graph.initializer.extend(inits)
    del m.graph.node[:]; m.graph.node.extend(nodes + old)
    onnx.save(m, dst)


def main():
    model = GPT(Config(**{k: cfg[k] for k in ("vocab", "block", "n_layer", "n_head", "n_embd", "dropout")}))
    sd = dict(ck["model"]); sd["head.weight"] = sd["tok.weight"]
    model.load_state_dict(sd); model.eval()
    print(f"variant {V} step {ck.get('step')} best {ck.get('best'):.4f} params {sum(p.numel() for p in model.parameters())/1e6:.2f}M vocab {cfg['vocab']}")
    wrap = Step(model).eval()
    ids = torch.randint(3, 8000, (1, 12)); pos0 = torch.tensor([0])
    past = [torch.zeros(0, Hh, D) for _ in range(2 * L)]
    names_in = ["ids", "pos0"] + [f"k{l}" for l in range(L)] + [f"v{l}" for l in range(L)]
    names_out = ["logits"] + [f"nk{l}" for l in range(L)] + [f"nv{l}" for l in range(L)]
    dyn = {"ids": {1: "T"}}
    for l in range(L):
        dyn[f"k{l}"] = {0: "P"}; dyn[f"v{l}"] = {0: "P"}; dyn[f"nk{l}"] = {0: "T"}; dyn[f"nv{l}"] = {0: "T"}
    f32 = os.path.join(OUTD, f"lm5_{V}_step.onnx"); f16 = os.path.join(OUTD, f"lm5_{V}_step_fp16.onnx")
    torch.onnx.export(wrap, (ids, pos0, *past), f32, input_names=names_in, output_names=names_out,
                      dynamic_axes=dyn, opset_version=17, dynamo=False)
    to_fp16_storage(f32, f16)
    print("fp32", round(os.path.getsize(f32) / 1e6, 1), "MB | fp16-weights", round(os.path.getsize(f16) / 1e6, 1), "MB")

    # real tokens: first val songs (variant's own val.bin)
    vb = np.fromfile(os.path.join(H0, "lm5_data", "full", V, "val.bin"), dtype=np.uint16)[:3000].astype(np.int64)
    toks = torch.tensor(vb[:420])[None]
    with torch.inference_mode():
        ref = model(toks)[0][0].float()                            # [420, V] logits at every position
    for tag, path in (("fp32", f32), ("fp16", f16)):
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        cache = [np.zeros((0, Hh, D), np.float32) for _ in range(2 * L)]
        worst, agree, n, pos = 0.0, 0, 0, 0
        for lo, hi in [(0, 360)] + [(t, t + 1) for t in range(360, 420)]:
            feed = {"ids": toks[:, lo:hi].numpy(), "pos0": np.array([pos], np.int64)}
            for l in range(L):
                feed[f"k{l}"], feed[f"v{l}"] = cache[l], cache[L + l]
            outs = sess.run(None, feed)
            for l in range(L):
                cache[l] = np.concatenate([cache[l], outs[1 + l]], 0)
                cache[L + l] = np.concatenate([cache[L + l], outs[1 + L + l]], 0)
            pos += hi - lo
            r = ref[hi - 1].numpy()
            worst = max(worst, float(np.abs(outs[0] - r).max()))
            agree += int(outs[0].argmax() == r.argmax()); n += 1
        print(f"{tag}: max |onnx - torch| logits {worst:.5f} | top-1 agreement {agree}/{n}")


if __name__ == "__main__":
    main()
