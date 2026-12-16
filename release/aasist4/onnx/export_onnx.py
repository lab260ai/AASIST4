"""Export AASIST4 to ONNX (network part) and check it against PyTorch.

    python export_onnx.py                      # -> onnx/aasist4.onnx (+ aasist4.onnx.data), then checks it
    python export_onnx.py --model lab260/AASIST4 --out onnx/aasist4.onnx --opset 17

Graph: input_features (batch, 200, 160) float32 + attention_mask (batch, 200) int64
       -> logits (batch, 2)   [index 0 = spoof, index 1 = bona fide; score = logits[:, 1]]
The batch axis is dynamic. The 200x160 W2V-BERT features come from one 64,600-sample window
(pre-emphasis 0.97, first 64,200 samples into SeamlessM4TFeatureExtractor) exactly as `model.py`
computes them. That feature step stays in Python: it is numpy code in transformers and does not export.
`onnx_inference.py` runs the whole pipeline with onnxruntime and no torch.

The weights (~2.3 GB) exceed protobuf's 2 GB limit, so they live in the external-data file
aasist4.onnx.data next to the graph. Keep the two files together.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


class _Net(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_features, attention_mask):
        h = self.m.ssl_encoder({"input_features": input_features, "attention_mask": attention_mask})
        return self.m.aasist(self.m.bridge(h))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.dirname(HERE), help="hub id or local dir of AASIST4")
    ap.add_argument("--out", default=os.path.join(HERE, "aasist4.onnx"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()

    from model import AASIST4, WINDOW_SIZE
    m = AASIST4.from_pretrained(a.model).eval()
    net = _Net(m).eval()
    rng = np.random.default_rng(0)
    wav = torch.from_numpy(rng.standard_normal((2, WINDOW_SIZE)).astype(np.float32) * 0.1)
    inp = m.ssl_encoder.extract_feats(wav)
    x, mask = inp["input_features"], inp["attention_mask"].long()
    print("features", tuple(x.shape), "mask", tuple(mask.shape))

    import tempfile
    import onnx
    with tempfile.TemporaryDirectory() as td:  # the exporter may spill per-tensor files; keep them out of the repo
        tmp = os.path.join(td, "tmp.onnx")
        with torch.inference_mode():
            torch.onnx.export(net, (x, mask), tmp, input_names=["input_features", "attention_mask"],
                              output_names=["logits"], opset_version=a.opset, do_constant_folding=True,
                              dynamic_axes={"input_features": {0: "batch"}, "attention_mask": {0: "batch"},
                                            "logits": {0: "batch"}}, dynamo=False)
        g = onnx.load(tmp, load_external_data=True)
    for f in (a.out, a.out + ".data"):
        if os.path.exists(f):
            os.remove(f)
    onnx.save_model(g, a.out, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=os.path.basename(a.out) + ".data", size_threshold=1024)
    onnx.checker.check_model(a.out)
    print("wrote", a.out, "+", a.out + ".data")

    if not a.no_check:
        import onnxruntime as ort
        sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
        wav = torch.from_numpy(rng.standard_normal((5, WINDOW_SIZE)).astype(np.float32) * 0.1)
        inp = m.ssl_encoder.extract_feats(wav)
        with torch.inference_mode():
            ref = m(wav).numpy()
        got = sess.run(None, {"input_features": inp["input_features"].numpy(),
                              "attention_mask": inp["attention_mask"].numpy().astype(np.int64)})[0]
        d = float(np.abs(ref - got).max())
        print(f"check (CPU, batch 5): max |logit diff| vs PyTorch = {d:.2e}")
        assert d < 1e-3, d


if __name__ == "__main__":
    main()
