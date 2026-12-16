# Rudar (Slovenian PII) for Qvault

[`martinkorelic/rudar-gliner2-sl-pii`](https://huggingface.co/martinkorelic/rudar-gliner2-sl-pii)
(Apache-2.0) is a ~300M GLiNER2 span model (mDeBERTa-v3) trained on
Slovenian personal data. This fork uses it as the default Layer 3 detector
(`detection_layer = "rudar"`, code in `src-tauri/src/rudar/`).

The model is published as PyTorch only, so Qvault runs an ONNX export in the
QVAC sidecar (`@qvac/onnx`, method `spans`). Everything else (word
splitting, SentencePiece tokenization, span decoding, label mapping) is in
Rust.

## Build the model files

Python 3.10–3.14, CPU is enough (≈2 min):

```bash
python -m venv rv && . rv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.*"
pip install gliner2==2.0.0 peft "transformers>=4.57,<5" sentencepiece protobuf onnx onnxruntime
python tools/rudar/export_onnx.py out/rudar      # rudar_sl_pii.onnx, tokenizer.json, rudar_schema.json
python tools/rudar/golden.py out/rudar/golden.json  # golden ids for the Rust tokenizer test
```

`torch 2.15+` removed `torch.jit.script`, which `transformers` 4.57's
DeBERTa still uses: pin `torch==2.14.*`.

The export pins revision `ad9a7e7` and checks itself: the rewritten span
layer equals GLiNER2's (max diff 0), ONNX equals PyTorch to ~1e-7, and the
input length is dynamic. Expected SHA-256 (what the catalog accepts):

| File | Bytes | SHA-256 |
|---|---:|---|
| `rudar_sl_pii.onnx` | 1,224,533,465 | `437c2fc829574cbe89e5586af411c777930a93fe79bb1203d818a858c7db395b` |
| `tokenizer.json` | 16,337,353 | `a1c7ccb287623cccb7c03150953b6d2a09dd95122933393c9151c3a60095c97e` |
| `rudar_schema.json` | 2,626 | `9281588a2e5bc04503b5589205252c004c68e920d99ef249d9a6659c5389a6f4` |

If your export's ONNX hash differs (different torch/onnx version), it is still
correct when `check_onnx.py` reports `differ: 0`; update the hash in
`src-tauri/src/qvac/catalog.rs`.

Then in Qvault: **Settings → AI Detection → Rudar → Import from file…**, pick
the three files (or the folder).

## Checks

```bash
python tools/rudar/check_onnx.py out/rudar eval/fixtures   # ONNX + Rust-equivalent decoder vs the PyTorch pipeline
python tools/rudar/eval_fixtures.py eval/fixtures          # PyTorch pipeline on the Slovenian fixtures
QVAULT_RUDAR_DIR=out/rudar cargo test --manifest-path src-tauri/Cargo.toml rudar   # Rust tokenizer == Python ids
```

Measured on the five Slovenian eval fixtures (114 required labels, overlap
matching, Rudar alone): recall 94.7 %, precision 85.8 %; ONNX + the Rust
decoder logic agree with the PyTorch pipeline on 176/176 spans. Dynamic int8
quantisation (`onnxruntime.quantization.quantize_dynamic`) produced no spans
at all, so the fp32 export is what ships.
