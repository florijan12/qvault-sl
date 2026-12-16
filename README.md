# Qvault SL — Slovenian Qvault

> **Fork of [santacroce-tech/qvault](https://github.com/santacroce-tech/qvault)
> tuned for Slovenian documents.** Layer 3 uses
> [Rudar GLiNER2 PII](https://huggingface.co/martinkorelic/rudar-gliner2-sl-pii),
> a model trained on Slovenian personal data, and Layers 1–2 know Slovenian
> identifiers, addresses, companies and declined names. See
> [Slovenian version](#slovenian-version) below; everything else works as in
> upstream Qvault.

Local PII detection and redaction for legal documents. Qvault finds personal
data in PDFs, Word files and scanned pages, lets you review every finding, and
exports redacted copies in which the redacted text is really gone. Everything
runs on your computer.

Desktop app for macOS, Windows and Linux, built with Tauri v2, Rust and React.
Free and open source under the [MIT License](LICENSE).

**Upstream website:** <https://santacroce-tech.github.io/qvault/> ·
**Slovenian model:** [rudar-model-v1 release](https://github.com/florijan12/qvault-sl/releases/tag/rudar-model-v1)

## Slovenian version

What this fork adds:

- **Rudar as the default AI detector (Layer 3).**
  [`martinkorelic/rudar-gliner2-sl-pii`](https://huggingface.co/martinkorelic/rudar-gliner2-sl-pii)
  (Apache-2.0, ~300M parameters) finds 21 types of Slovenian personal data,
  including declined names (*Janezu Novaku*), EMŠO, tax numbers, addresses and
  IBANs. It runs as ONNX in the same local sidecar as Privacy Filter; the
  tokenizer and span decoder are ported to Rust (`src-tauri/src/rudar/`). If
  Rudar is not installed or cannot run, Qvault falls back to Privacy Filter
  and then the language model.
- **Slovenian patterns (Layer 1, jurisdiction `si`).** EMŠO and davčna
  številka with checksum validation, ID za DDV, matična številka, ZZZS card
  number, osebna izkaznica, potni list, vozniško dovoljenje, old-style TRR
  accounts, opravilne številke (*I P 412/2024*), sklic and policy numbers,
  licence plates, Slovenian dates (*15. 3. 2024*, *15. marca 2024*), phone
  numbers and addresses (*Celovška cesta 108, 1000 Ljubljana*), and birth-date
  labels (*rojen*, *datum rojstva*).
- **Slovenian heuristics (Layer 2).** Companies ending in d.o.o., d.d., k.d.,
  s.p., o.p.; names after roles (*tožnik*, *direktor*, *kupec*, *najemnik*,
  *ki ga zastopa*) and honorifics (*g.*, *ga.*, *gospod*); č, š, ž, ć, đ in
  names. Courts, ministries, FURS, ZZZS and laws are kept out.
- **Language model option.** A Slovenian prompt (`p3sl`, the default) and
  the Slovenian [GaMS](https://huggingface.co/cjvt/GaMS-9B-Instruct) 2B / 9B
  models in the catalog. OCR reads Slovenian (`langList: sl, en`).

### Install the Slovenian model

Rudar is import-only (≈1.2 GB). Download the three files from the
[`rudar-model-v1` release](https://github.com/florijan12/qvault-sl/releases/tag/rudar-model-v1):

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| [`rudar_sl_pii.onnx`](https://github.com/florijan12/qvault-sl/releases/download/rudar-model-v1/rudar_sl_pii.onnx) | 1,224,533,465 | `437c2fc829574cbe89e5586af411c777930a93fe79bb1203d818a858c7db395b` |
| [`tokenizer.json`](https://github.com/florijan12/qvault-sl/releases/download/rudar-model-v1/tokenizer.json) | 16,337,353 | `a1c7ccb287623cccb7c03150953b6d2a09dd95122933393c9151c3a60095c97e` |
| [`rudar_schema.json`](https://github.com/florijan12/qvault-sl/releases/download/rudar-model-v1/rudar_schema.json) | 2,626 | `9281588a2e5bc04503b5589205252c004c68e920d99ef249d9a6659c5389a6f4` |

Then in Qvault: **Settings → AI Detection → Rudar → Import from file…**, pick
the three files (Qvault recognises them by SHA-256), turn on AI detection and
choose **Rudar** as the detector. The Slovenian patterns run on every scan
(all jurisdictions are always active).

To build the files yourself from Hugging Face, see
[tools/rudar/README.md](tools/rudar/README.md).

### Measured

On five synthetic Slovenian legal documents in `eval/` (114 labelled items;
a lease, a lawsuit, a demand letter, an employment contract and a holdout set
of meeting minutes):

| | Recall | Precision |
|---|---:|---:|
| Layers 1–2 (rules only) | 93.9 % | ≈95 % |
| Rudar alone, end-to-end through the sidecar | 92.1 % | 96.4 % |

The ONNX export matches the original PyTorch model (176/176 spans identical).
Rudar takes about 4–5 s per page on CPU (debug build). These numbers come
from a small synthetic set, not real case files; check every finding before
export, as with upstream Qvault.

Not yet verified: Windows and macOS builds of this fork (tested on Linux),
and the GaMS models and Slovenian prompt (not evaluated).

## Privacy model

- Documents are opened, scanned, reviewed and exported locally. No document,
  extracted text or detection result leaves the device. There is no cloud
  service, account, licence key or telemetry.
- The only network use is an **optional, user-started model download**: Qvault
  shows the file size first, downloads over HTTPS from a pinned Hugging Face
  revision, and verifies the SHA-256 before the model is used. Models can also
  be imported from a file, so air-gapped machines get every feature.
- The AI runtime runs in a bundled sidecar process that talks to the app over
  stdin/stdout and opens no network sockets.

## Features

- **PDF, DOCX and scans.** Text PDFs, Word documents, and scanned PDFs or
  PNG/JPG/TIFF images through on-device OCR.
- **Three detection layers.**
  1. *Patterns*: regular expressions for emails, phone numbers, cards, IBANs,
     IPs, URLs, dates and amounts, with jurisdiction sets for Global, US (SSN,
     EIN), EU (VAT), BR (CPF, CNPJ, CEP), DE (Steuernummer) and SI (EMŠO,
     davčna številka, matična številka, opr. št. and more).
  2. *Heuristics*: names of people, company names with legal suffixes, and
     addresses.
  3. *Local AI (optional)*: Rudar GLiNER2 for Slovenian by default (see
     above); OpenAI Privacy Filter, a PII
     detection model that labels a page in about 0.2 s on CPU, with an
     optional thorough pass by a small LLM (Qwen3-1.7B; 0.6B, 4B and 8B
     also available). Both run through Tether's
     [QVAC](https://github.com/tetherto/qvac) SDK in the bundled sidecar.
     Desktop only.
- **Review first.** Every detection goes to review with its confidence and
  source layer. Nothing is redacted automatically. Manual redactions and a
  metadata-only audit log.
- **Entity groups.** Spellings of the same name, company or number are grouped
  across documents (unambiguous matches automatically, the rest proposed for
  review), with merge and split by hand. Known entities that a new document's
  detectors missed are suggested as pending redactions. An optional embedding
  model (Nomic Embed Text v2) adds similarity proposals; rules alone work
  without it.
- **Learns from your reviews.** Findings you rejected before are marked and
  sorted last (never hidden), with a one-click "reject all previously
  rejected". A "Not personal data" list, filled only by your explicit
  choice, suppresses those strings in later scans (always counted and
  restorable) and can be exported and shared within a firm. Decisions and
  the list are stored unencrypted in the app data folder.
- **OCR.** QVAC OCR (EasyOCR CRAFT text detector + Latin recognizer, GGUF)
  for Latin-script text; recognised text goes through the same layers and
  review.
- **Verified export.**
  - PDF: pages with redactions are rasterized and the boxes burned into the
    pixels; Info, XMP, outlines, forms, attachments and scripts are stripped.
    Export is refused if a redaction cannot be placed.
  - DOCX: run-aware redaction across body, headers, footers, footnotes,
    endnotes, comments and tracked changes; authors and document properties
    blanked.
  - Every export is re-read and refused (file deleted) if any approved string
    survives.
- **Model Manager** (Settings → AI Detection): download LLMs in-app with size,
  progress, cancel and checksum, or import any catalog model from a file.

## Built on

- [QVAC](https://github.com/tetherto/qvac) by Tether (Apache-2.0): local AI SDK; runs Layer 3 and OCR
  in the bundled sidecar.
- [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter) ([GitHub](https://github.com/openai/privacy-filter), Apache-2.0): open-weight
  PII detection model; the default Layer 3 detector, run through QVAC's ONNX
  add-on ([eval report](eval/reports/privacy-filter-layer3.md)). The
  decoder is a port of OpenAI's reference code.
- [Rudar GLiNER2 PII](https://huggingface.co/martinkorelic/rudar-gliner2-sl-pii) by Martin Korelič (Apache-2.0): Slovenian PII span model; the default Layer 3 detector in this fork, exported to ONNX.
- [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) (Apache-2.0): optional thorough Layer 3 pass.
- [GaMS](https://huggingface.co/cjvt/GaMS-9B-Instruct) by CJVT, University of Ljubljana (Gemma Terms of Use): optional Slovenian language models.
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) (Apache-2.0) and [CRAFT](https://github.com/clovaai/CRAFT-pytorch) (MIT): OCR models.
- [Nomic Embed Text v2](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe-GGUF) (Apache-2.0): optional embeddings for entity
  grouping.

## Install

This fork has no installers yet: [build from source](#build-from-source).
Upstream installers (without the Slovenian changes) are on
[upstream releases](https://github.com/santacroce-tech/qvault/releases/latest).

Installers are not yet code-signed. On macOS, if the app "can't be checked",
open System Settings → Privacy & Security → *Open Anyway* (or run
`xattr -cr /Applications/Qvault.app`). On Windows, choose *More info → Run
anyway* in SmartScreen.

## OCR model setup

OCR models are import-only: download them yourself, verify them, and import
them once.

| File | Size (bytes) | SHA-256 | Licence |
|---|---|---|---|
| [`craft_mlt_25k.gguf`](https://github.com/santacroce-tech/qvault/releases/download/ocr-models-v1/craft_mlt_25k.gguf) (CRAFT text detector) | 83,133,856 | `74501993caf4581ce09b280f49a1b3d249c0f5a78496e047718b398457a875aa` | MIT weights; GGUF conversion Apache-2.0 |
| [`latin_g2.gguf`](https://github.com/santacroce-tech/qvault/releases/download/ocr-models-v1/latin_g2.gguf) (EasyOCR Latin recognizer) | 15,396,512 | `dd1c7a436e9175904e63683e939635892f45c8c6377d5e14e87cf8b175e10768` | Apache-2.0 |

1. Download both files into one folder.
2. Verify the checksums:
   ```bash
   # macOS / Linux
   shasum -a 256 craft_mlt_25k.gguf latin_g2.gguf
   ```
   ```bat
   :: Windows
   certutil -hashfile craft_mlt_25k.gguf SHA256
   certutil -hashfile latin_g2.gguf SHA256
   ```
3. In Qvault, open **Settings → AI Detection** (the Model Manager), find
   **OCR models**, click **Import from file…** and pick each file. Qvault
   recognises them by SHA-256.

Air-gapped machines: download and verify the files on a connected computer,
copy them over on removable media, verify again, and import. The Privacy Filter
and Qwen files can be imported the same way. Full instructions:
[Models and setup](https://santacroce-tech.github.io/qvault/models.html).

## Build from source

Prerequisites: Rust (stable), Node.js 20 or newer, and the
[Tauri v2 system dependencies](https://v2.tauri.app/start/prerequisites/)
for your OS (Xcode command line tools on macOS; WebView2 and the MSVC build
tools on Windows; `libwebkit2gtk-4.1-dev` and friends on Linux).

```bash
git clone https://github.com/florijan12/qvault-sl.git
cd qvault-sl
npm install

# Build the QVAC sidecar for this machine (installs sidecar/ deps with
# --legacy-peer-deps, copies the Bare runtime to src-tauri/binaries/ and the
# worker to src-tauri/resources/qvac-worker/). Host platform only.
npm run sidecar:build

npx tauri dev      # run in development
npx tauri build    # release build and installers in src-tauri/target/release/bundle/
```

Without `npm run sidecar:build`, `cargo build`/`cargo test` still work: the
build writes a placeholder, the app reports "AI engine not bundled", and Layers
1–2 run as usual. `npx tauri build` runs the sidecar build itself
(`beforeBuildCommand`).

## Tests

```bash
cargo test --manifest-path src-tauri/Cargo.toml          # unit, pipeline and export-leak tests
npx tsc --noEmit                                         # frontend type check
npm --prefix sidecar test                                # sidecar protocol test (after sidecar deps are installed)

# Opt-in end-to-end test against the real sidecar and models:
QVAC_SIDECAR_IT=1 QVAC_MODELS_DIR=/path/to/models \
  cargo test --manifest-path src-tauri/Cargo.toml --test qvac_sidecar_it -- --nocapture

# Slovenian: Rudar end-to-end through the real sidecar on the Slovenian fixtures
QVAC_SIDECAR_IT=1 QVAULT_RUDAR_DIR=/path/to/rudar-files \
  cargo test --manifest-path src-tauri/Cargo.toml --test rudar_it -- --nocapture
```

The detection eval (`src-tauri/tests/eval_harness.rs`, fixtures and reports in
[eval/](eval/README.md)) runs Layers 1–2 in every `cargo test` and fails if
recall drops below `eval/baseline.json`; Layer 3 runs are opt-in
(`QVAULT_EVAL_L3=1`). CI runs both on Linux.

`src-tauri/tests/redaction_export_test.rs` is the regression gate for export:
it fails if any approved string can be extracted from an exported PDF or DOCX.

## Architecture

```
React UI ──Tauri IPC──▶ Rust backend ──JSON lines over stdio──▶ qvac-sidecar
                          extraction, Layers 1–2,                (Bare + @qvac/inference)
                          export + verification                  OCR, LLM; local files only
```

- `src/`: React + TypeScript frontend (PDF.js viewer, review sidebar, Model Manager).
- `src-tauri/src/pipeline/`: Layers 1–2 (`regex_scanner.rs`, `patterns/`, `heuristic_scanner.rs`).
- `src-tauri/src/llm/`: Layer 3 scanner on QVAC.
- `src-tauri/src/rudar/`: Slovenian Layer 3 (Rudar tokenizer, span decoder, scan).
- `src-tauri/src/pipeline/patterns/si.rs`: Slovenian Layer 1 patterns.
- `tools/rudar/`: ONNX export and checks for the Rudar model.
- `src-tauri/src/qvac/`: sidecar client, pinned model catalog, model store.
- `src-tauri/src/document/`: PDF/DOCX extraction and redacted export.
- `src-tauri/src/storage/`: SQLite database and document file storage.
- `sidecar/`: the Bare worker and its build script.
- `site/`: the website (`node site/build.mjs` → `site/dist`, deployed by
  `.github/workflows/pages.yml`).

Planned and parked work: [ROADMAP.md](ROADMAP.md).

More detail: the [architecture page](https://santacroce-tech.github.io/qvault/architecture.html)
and the design notes in [docs/qvac-integration.md](docs/qvac-integration.md).

Known limits: detection is not exhaustive, and detection quality has been
measured only on a small synthetic eval set written by the developers
([eval/](eval/README.md)); OCR is CPU-bound and imperfect; document files, extracted text
and findings are stored unencrypted in the app data folder (use full-disk
encryption such as FileVault, BitLocker or LUKS); redacted PDF pages become images; on Windows the QVAC runtime needs
a recent Vulkan driver.

## Website

```bash
node site/build.mjs                       # build into site/dist
node site/check-links.mjs                 # check internal links and anchors
python3 -m http.server -d site/dist 8000  # preview at http://localhost:8000
```

## Licence

Qvault is released under the [MIT License](LICENSE), © 2026 Santacroce SL.
The Slovenian changes in this fork are under the same licence. Rudar is
Apache-2.0 (Martin Korelič); GaMS is under the Gemma Terms of Use.

Third-party components (QVAC, the Bare runtime, pdf.js and Rust crates) and the
optional AI models are listed with their licences in
[ATTRIBUTION.txt](ATTRIBUTION.txt). Models are not bundled; each is downloaded
or imported only at your request and is covered by its own licence.
