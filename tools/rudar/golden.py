"""Golden ids for the Rust port: schema prefix + per-word text tokenization."""
import json, sys
from transformers import pipeline
REV = "ad9a7e7d5c5295b2390b36a4d6f8a4c3d2af41d6"
pii = pipeline(model="martinkorelic/rudar-gliner2-sl-pii", revision=REV, trust_remote_code=True)
m = pii.model
prompts = [l["prompt"] for l in m.rudar_labels]
texts = [
    "Najemnik Žiga Pečnik, EMŠO 0911969500771, stanuje na Celovški cesti 108, 1000 Ljubljana.",
    "Tel.: 01 555 01 23; e-pošta: info@mlakar-petek.example.si; https://portal.example.si/a?b=1 — IBAN SI56 1910 0000 1234 573",
    "ŠTRUKELJ Luka, rojen 17. 10. 1992 (EMŠO 1710925053210)\nKontakt: +386 40 555 318",
    "Gospa Mojca Horvat-Novak, d.o.o., s.p., 1.560,00 €, „narekovaji“ in ’apostrofi’ … ½ ﬁ",
]
out = []
for t in texts:
    b = m.processor.collate_fn_inference([(t, m.create_schema().entities(prompts))])
    n = int(b.text_word_counts[0])
    words = [(tok, s, e) for tok, s, e in m.processor.word_splitter(t if t.endswith(('.', '!', '?')) else t + ".", lower=False)]
    out.append({
        "text": t,
        "input_ids": b.input_ids[0].tolist(),
        "word_index": b.text_word_indices[0, :n].tolist(),
        "words": [[s, e] for _, s, e in words],
        "word_tokens": [m.processor.tokenizer.tokenize(w) for w, _, _ in words],
    })
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False)
print("ok", [len(o["input_ids"]) for o in out])
