"""Export rudar-gliner2-sl-pii to ONNX for Qvault's sidecar.

Graph: (input_ids[1,T], attention_mask[1,T], word_index[W], schema_index[22])
   -> scores[21, W, 8] (sigmoid span scores for label, start word, width-1)
      count_logits[1, 20] (count head; argmax 0 = nothing in this window)

Only the first count step is ever read by GLiNER2's entity decoder
(`span_scores[0, ...]`), and the GRU is causal, so exporting a single
count step is exact.
"""
import json, os, sys, torch
from transformers import pipeline

REV = "ad9a7e7d5c5295b2390b36a4d6f8a4c3d2af41d6"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/rudar-onnx"
os.makedirs(OUT, exist_ok=True)
pii = pipeline(model="martinkorelic/rudar-gliner2-sl-pii", revision=REV, trust_remote_code=True)
m = pii.model.eval()


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, word_index, schema_index):
        h = self.m.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[0]
        tok = h.index_select(0, word_index)
        sch = h.index_select(0, schema_index)
        count_logits = self.m.count_pred(sch[0:1])
        proj = self.m.count_embed(sch[1:], 1)  # (1, M, D)
        # Span representations (SpanMarkerV0) written shape-agnostically so
        # the word count stays dynamic in ONNX. Spans running past the text
        # use index 0, exactly as compute_span_rep does; they are masked
        # when decoding.
        L = tok.shape[0]
        K = self.m.max_width
        sr = self.m.span_rep.span_rep_layer
        starts = torch.arange(L).unsqueeze(1).expand(L, K)
        ends = starts + torch.arange(K).unsqueeze(0)
        valid = ends < L
        starts = torch.where(valid, starts, torch.zeros_like(starts))
        ends = torch.where(valid, ends, torch.zeros_like(ends))
        s_rep = sr.project_start(tok)[starts.reshape(-1)]
        e_rep = sr.project_end(tok)[ends.reshape(-1)]
        span = sr.out_project(torch.cat([s_rep, e_rep], dim=-1).relu()).reshape(L, K, -1)
        scores = torch.sigmoid(torch.einsum("lkd,bpd->bplk", span, proj))[0]  # (M, L, K)
        return scores, count_logits


w = Wrap(m).eval()
prompts = [l["prompt"] for l in m.rudar_labels]
text = "Najemnik Žiga Pečnik, EMŠO 0911969500771, stanuje na Celovški cesti 108, 1000 Ljubljana."
batch = m.processor.collate_fn_inference([(text, m.create_schema().entities(prompts))])
ids = batch.input_ids[:1]
mask = batch.attention_mask[:1]
widx = batch.text_word_indices[0, : batch.text_word_counts[0]].long()
sidx = torch.tensor(batch.schema_special_indices[0][0], dtype=torch.long)

with torch.no_grad():
    ref_scores, ref_count = w(ids, mask, widx, sidx)
    # the rewrite must equal GLiNER2's own span representations
    tok0 = m.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[0].index_select(0, widx)
    sch0 = m.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[0].index_select(0, sidx)
    orig = torch.sigmoid(torch.einsum("lkd,bpd->bplk", m.compute_span_rep(tok0)["span_rep"], m.count_embed(sch0[1:], 1)))[0]
    L0 = tok0.shape[0]
    vmask = (torch.arange(L0).unsqueeze(1) + torch.arange(m.max_width).unsqueeze(0)) < L0
    print("rewrite vs gliner2 (valid spans)", float((ref_scores - orig).abs()[:, vmask].max()))

path = os.path.join(OUT, "rudar_sl_pii.onnx")
torch.onnx.export(
    w, (ids, mask, widx, sidx), path,
    input_names=["input_ids", "attention_mask", "word_index", "schema_index"],
    output_names=["scores", "count_logits"],
    dynamic_axes={"input_ids": {1: "T"}, "attention_mask": {1: "T"}, "word_index": {0: "W"},
                  "scores": {1: "W"}},
    opset_version=17, dynamo=False,
)
# The schema prefix is constant: save its ids and marker positions so the app
# only tokenizes the document text.
n_schema = int(batch.mapped_indices[0].index(next(x for x in batch.mapped_indices[0] if x[0] == "sep")))
prefix = {
    "schema_ids": ids[0, : n_schema + 1].tolist(),  # schema + [SEP_TEXT]
    "schema_index": sidx.tolist(),
    "tags": [l["tag"] for l in m.rudar_labels],
    "prompts": prompts,
    "threshold": m.rudar.get("threshold", 0.55),
    "priority": m.rudar.get("priority"),
    "window_chars": (m.rudar.get("window") or {}).get("chars", 1800),
    "max_width": int(m.max_width),
    "revision": REV,
}
json.dump(prefix, open(os.path.join(OUT, "rudar_schema.json"), "w"), ensure_ascii=False, indent=1)
m.processor.tokenizer.backend_tokenizer.save(os.path.join(OUT, "tokenizer.json"))

import onnxruntime as ort
s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
o = s.run(None, {"input_ids": ids.numpy(), "attention_mask": mask.numpy(),
                 "word_index": widx.numpy(), "schema_index": sidx.numpy()})
print("max abs diff scores", float(abs(o[0] - ref_scores.numpy()).max()),
      "count", float(abs(o[1] - ref_count.numpy()).max()))
# a second, longer text checks the dynamic axes
text2 = text + " Tožnica Ana Kralj, davčna številka 44556675, tel. 041 555 019, ana.kralj@example.si."
b2 = m.processor.collate_fn_inference([(text2, m.create_schema().entities(prompts))])
w2 = b2.text_word_indices[0, : b2.text_word_counts[0]].long()
with torch.no_grad():
    r2, _ = w(b2.input_ids[:1], b2.attention_mask[:1], w2, sidx)
o2 = s.run(None, {"input_ids": b2.input_ids[:1].numpy(), "attention_mask": b2.attention_mask[:1].numpy(),
                  "word_index": w2.numpy(), "schema_index": sidx.numpy()})
print("dynamic diff", float(abs(o2[0] - r2.numpy()).max()), o2[0].shape)
print("schema prefix tokens", len(prefix["schema_ids"]), "first", prefix["schema_ids"][:4])
