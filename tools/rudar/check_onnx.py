"""1) int8-quantize the ONNX export; 2) run fp32 + int8 ONNX with a Python copy of
Qvault's Rust decoder (src-tauri/src/rudar/mod.rs) on the Slovenian fixtures and
compare with the PyTorch pipeline output.  Usage: onnx_check.py <onnx dir> <fixtures dir>"""
import glob, json, os, re, sys, time
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

D, FX = sys.argv[1], sys.argv[2]
fp32 = os.path.join(D, "rudar_sl_pii.onnx")
int8 = os.path.join(D, "rudar_sl_pii_int8.onnx")
if not os.path.exists(int8):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
print("sizes MB", os.path.getsize(fp32) // 2**20, os.path.getsize(int8) // 2**20)

S = json.load(open(os.path.join(D, "rudar_schema.json"), encoding="utf-8"))
tok = Tokenizer.from_file(os.path.join(D, "tokenizer.json"))
WORD = re.compile(r"(?:https?://\S+|www\.\S+)|[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}|@[a-z0-9_]+|\w+(?:[-_]\w+)*|\S", re.I)
TITLES = re.compile(r"^(?:(?:dr|prof|mag|doc|izr|red|g|ga|gdč|ing|dipl|univ|mr|mrs|ms|sir|gospod|gospa|gospodična|gospe|gospoda|gospodu|gospej)\.?\s+)+", re.I)


def encode(window):
    t = window if window.endswith((".", "!", "?")) else window + "."
    ws = [(m.start(), m.end()) for m in WORD.finditer(t)]
    ids, widx = list(S["schema_ids"]), []
    for s, e in ws:
        widx.append(len(ids))
        ids += tok.encode(t[s:e], add_special_tokens=False).ids
    return ids, widx, ws, len(list(WORD.finditer(window)))


def decode(window, ws, n_real, scores, count):
    if int(np.argmax(count[0])) == 0:
        return []
    L, K = len(ws), S["max_width"]
    cands = []
    for li, tag in enumerate(S["tags"]):
        cells = []
        for s in range(L):
            for w in range(K):
                e = s + w + 1
                if e > L or e > n_real:
                    break
                v = float(scores[li, s, w])
                if v >= S["threshold"]:
                    cells.append((v, ws[s][0], ws[e - 1][1]))
        cells.sort(key=lambda c: -c[0])
        kept = []
        for c in cells:
            if all(not (c[1] < k[2] and k[1] < c[2]) for k in kept):
                kept.append(c)
        for v, st, en in kept:
            if tag in ("NAME_GIVEN", "NAME_FAMILY"):
                m = TITLES.match(window[st:en])
                if m:
                    st += m.end()
                if st >= en:
                    continue
            cands.append((st, en, tag, v))
    pr = {t: i for i, t in enumerate(S["priority"])}
    cands.sort(key=lambda c: (pr.get(c[2], len(pr)), -(c[1] - c[0]), -c[3], c[0]))
    out = []
    for c in cands:
        if all(not (c[0] < o[1] and o[0] < c[1]) for o in out):
            out.append(c)
    return sorted(out)


def windows(text, limit):
    if len(text) <= limit:
        return [(0, len(text))]
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + limit)
        if end < len(text):
            cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if cut > start + limit // 3:
                end = cut + 1
        out.append((start, end)); start = end
    return out


def run(sess, text):
    out = []
    for a, b in windows(text, S["window_chars"]):
        w = text[a:b]
        if not w.strip():
            continue
        ids, widx, ws, n = encode(w)
        sc, cnt = sess.run(None, {"input_ids": np.array([ids], dtype=np.int64),
                                  "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                                  "word_index": np.array(widx, dtype=np.int64),
                                  "schema_index": np.array(S["schema_index"], dtype=np.int64)})
        out += [(s + a, e + a, t, v) for s, e, t, v in decode(w, ws, n, sc, cnt)]
    return out


ref = json.load(open("/root/rudar_ref.json", encoding="utf-8")) if os.path.exists("/root/rudar_ref.json") else None
if ref is None:
    from transformers import pipeline
    pii = pipeline(model="martinkorelic/rudar-gliner2-sl-pii", revision=S["revision"], trust_remote_code=True)
    ref = {}
    for f in sorted(glob.glob(os.path.join(FX, "*sl_*.json"))):
        fx = json.load(open(f, encoding="utf-8"))
        ref[fx["id"]] = [[(p["start"], p["end"], p["entity_group"]) for p in pii(pg["text"])] for pg in fx["pages"]]
    json.dump(ref, open("/root/rudar_ref.json", "w"), ensure_ascii=False)


def b2c(t, b):
    return len(t.encode()[:b].decode())


for name, path in (("fp32", fp32), ("int8", int8)):
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    same = diff = 0; lab = hit = preds = fp = 0; secs = 0.0; diffs = []
    for f in sorted(glob.glob(os.path.join(FX, "*sl_*.json"))):
        fx = json.load(open(f, encoding="utf-8"))
        for pi, pg in enumerate(fx["pages"]):
            t0 = time.time(); got = run(sess, pg["text"]); secs += time.time() - t0
            g = {(s, e, t) for s, e, t, _ in got}; r = {tuple(x) for x in ref[fx["id"]][pi]}
            same += len(g & r); diff += len(g ^ r)
            diffs += [(fx["id"], "onnx-only", pg["text"][s:e], t) for s, e, t in g - r] + [(fx["id"], "torch-only", pg["text"][s:e], t) for s, e, t in r - g]
            spans = [(b2c(pg["text"], s["start"]), b2c(pg["text"], s["end"])) for s in pg["spans"] if not s.get("optional")]
            allsp = [(b2c(pg["text"], s["start"]), b2c(pg["text"], s["end"])) for s in pg["spans"]]
            lab += len(spans); hit += sum(any(a < e and s < b for s, e, _, _ in got) for a, b in spans)
            preds += len(got); fp += sum(not any(s < b and a < e for a, b in allsp) for s, e, _, _ in got)
    R, P = hit / lab, 1 - fp / preds
    print(json.dumps({"model": name, "agree_with_torch": same, "differ": diff, "recall": round(R, 4), "precision": round(P, 4),
                      "f1": round(2 * P * R / (P + R), 4), "seconds": round(secs, 1), "diffs": diffs[:12]}, ensure_ascii=False))
