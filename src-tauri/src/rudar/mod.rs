//! Layer 3 for Slovenian: Rudar GLiNER2 PII
//! ([`martinkorelic/rudar-gliner2-sl-pii`](https://huggingface.co/martinkorelic/rudar-gliner2-sl-pii),
//! Apache-2.0), a ~300M mDeBERTa-v3 span model trained on Slovenian personal
//! data (21 types, tag F1 89.1 on the Slovene PII Anonymization Benchmark).
//!
//! The model runs in the QVAC sidecar through `@qvac/onnx` (exported by
//! `tools/rudar/export_onnx.py`, verified against the PyTorch model to 1e-6);
//! this module does everything around it, in Rust:
//!
//! * [`tokenize`]: GLiNER2's input layout. The text is split into words
//!   (GLiNER2's whitespace splitter, case kept, as Rudar was trained), each
//!   word is tokenized with the model's SentencePiece tokenizer on its own,
//!   and the constant schema prefix (the 21 label prompts) is put in front.
//! * [`decode`]: per label, every (start word, width) cell whose score is at
//!   least the threshold becomes a candidate; GLiNER2 keeps the
//!   highest-scoring non-overlapping ones per label; Rudar's pipeline then
//!   resolves overlaps across labels by tag priority, then length, then
//!   score, and trims titles off names.
//! * [`scan`]: windows of at most 1 800 characters cut at a line or sentence
//!   end (as the model was evaluated), tag → Qvault category, Layer 3's
//!   shared filters, and dropping what Layers 1–2 already found.
//!
//! Detections carry `detection_layer = "rudar"`. Nothing is auto-applied.

use std::path::Path;

use regex::Regex;
use serde::Deserialize;

use crate::llm::llm_scanner::{self, Layer3Error};
use crate::pipeline::types::{PiiCategory, PiiEntity};

/// `detection_layer` of Rudar detections.
pub const LAYER: &str = "rudar";

/// Runs the span model (in the app: `@qvac/onnx` in the sidecar).
pub trait RudarEngine {
    /// Span scores `[labels, words, max_width]` (row-major) and the count
    /// head's logits for one window.
    fn spans(&self, input_ids: &[u32], word_index: &[u32], schema_index: &[u32]) -> Result<(Vec<f32>, Vec<f32>), Layer3Error>;
}

/// `rudar_schema.json`, written by the export script next to the model.
#[derive(Debug, Clone, Deserialize)]
pub struct Schema {
    /// Token ids of the schema prefix including `[SEP_TEXT]`.
    pub schema_ids: Vec<u32>,
    /// Positions of `[P]` and the 21 `[E]` markers in the prefix.
    pub schema_index: Vec<u32>,
    pub tags: Vec<String>,
    pub threshold: f32,
    pub priority: Vec<String>,
    pub window_chars: usize,
    pub max_width: usize,
}

/// The model's tokenizer and schema (read once per app run).
pub struct Assets {
    pub tokenizer: tokenizers::Tokenizer,
    pub schema: Schema,
}

impl Assets {
    pub fn load(tokenizer_json: &Path, schema_json: &Path) -> Result<Self, String> {
        let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_json).map_err(|e| format!("tokenizer: {}", e))?;
        let bytes = std::fs::read(schema_json).map_err(|e| format!("schema: {}", e.kind()))?;
        let schema: Schema = serde_json::from_slice(&bytes).map_err(|e| format!("schema: {}", e))?;
        if schema.schema_index.len() != schema.tags.len() + 1 || schema.max_width == 0 {
            return Err("schema: label count does not match the markers".into());
        }
        Ok(Assets { tokenizer, schema })
    }
}

/// Model input for one window.
#[derive(Debug, Clone, PartialEq)]
pub struct Encoded {
    pub input_ids: Vec<u32>,
    /// Position of each word's first sub-token.
    pub word_index: Vec<u32>,
    /// Character (not byte) offsets of each word in the window.
    pub words: Vec<(usize, usize)>,
}

fn word_re() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    // GLiNER2's WhitespaceTokenSplitter (case-insensitive): URLs, e-mails,
    // @handles, words with inner hyphens/underscores, any other non-space.
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:https?://\S+|www\.\S+)|[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}|@[a-z0-9_]+|\w+(?:[-_]\w+)*|\S").unwrap()
    })
}

/// Words of `text` as byte ranges.
pub fn words(text: &str) -> Vec<(usize, usize)> {
    word_re().find_iter(text).map(|m| (m.start(), m.end())).collect()
}

/// Rudar replaces control characters (except tab and line breaks) with
/// spaces before splitting. C1 controls are two bytes in UTF-8, so they
/// become two spaces: byte offsets stay the same.
fn clean(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let u = c as u32;
        if (u < 0x20 || u == 0x7f) && !matches!(c, '\t' | '\n' | '\r') {
            out.push(' ');
        } else if (0x80..0xa0).contains(&u) {
            out.push_str("  ");
        } else {
            out.push(c);
        }
    }
    out
}

/// GLiNER2's input for one window: schema prefix, then every word
/// tokenized on its own. GLiNER2 appends "." to text that does not end in
/// sentence punctuation; that word is encoded but never part of a span.
pub fn tokenize(assets: &Assets, window: &str) -> Result<(Vec<u32>, Vec<u32>, Vec<(usize, usize)>), String> {
    let cleaned = clean(window);
    let mut text = cleaned.clone();
    if !text.ends_with(['.', '!', '?']) {
        text.push('.');
    }
    let ws = words(&text);
    let mut ids = assets.schema.schema_ids.clone();
    let mut word_index = Vec::with_capacity(ws.len());
    let mut spans = Vec::with_capacity(ws.len());
    for &(s, e) in &ws {
        let enc = assets.tokenizer.encode(&text[s..e], false).map_err(|e| e.to_string())?;
        word_index.push(ids.len() as u32);
        ids.extend_from_slice(enc.get_ids());
        spans.push((s, e));
    }
    Ok((ids, word_index, spans))
}

/// One decoded span (byte offsets into the window).
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub tag: String,
    pub score: f32,
}

fn titles_re() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:(?:dr|prof|mag|doc|izr|red|g|ga|gdč|ing|dipl|univ|mr|mrs|ms|sir|gospod|gospa|gospodična|gospe|gospoda|gospodu|gospej)\.?\s+)+").unwrap()
    })
}

/// Spans from the model's scores (`scores` is `[labels, words, width]`).
/// `count_logits[0]` is the count head: when its argmax is 0 the model sees
/// nothing in the window (GLiNER2 then returns no entities).
pub fn decode(schema: &Schema, text: &str, words: &[(usize, usize)], n_words: usize, scores: &[f32], count_logits: &[f32]) -> Vec<Span> {
    let labels = schema.tags.len();
    let k = schema.max_width;
    let l = words.len();
    if scores.len() != labels * l * k {
        return Vec::new();
    }
    let argmax = count_logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) })
        .0;
    if argmax == 0 {
        return Vec::new();
    }
    let mut candidates: Vec<Span> = Vec::new();
    for (li, tag) in schema.tags.iter().enumerate() {
        // GLiNER2: thresholded cells, then confidence-first greedy without overlap.
        let mut cells: Vec<(f32, usize, usize)> = Vec::new();
        for s in 0..l {
            for w in 0..k {
                let e = s + w + 1;
                // Words past `n_words` are the "." GLiNER2 appended.
                if e > l || e > n_words {
                    break;
                }
                let v = scores[(li * l + s) * k + w];
                if v >= schema.threshold {
                    cells.push((v, words[s].0, words[e - 1].1));
                }
            }
        }
        cells.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut kept: Vec<(f32, usize, usize)> = Vec::new();
        for c in cells {
            if kept.iter().all(|k| !(c.1 < k.2 && k.1 < c.2)) {
                kept.push(c);
            }
        }
        for (score, mut start, end) in kept {
            if tag == "NAME_GIVEN" || tag == "NAME_FAMILY" {
                if let Some(m) = titles_re().find(&text[start..end]) {
                    start += m.end();
                }
                if start >= end {
                    continue;
                }
            }
            candidates.push(Span { start, end, tag: tag.clone(), score });
        }
    }
    // Rudar: one tag per character; priority, then longer, then higher score.
    let rank = |t: &str| schema.priority.iter().position(|p| p == t).unwrap_or(schema.priority.len());
    candidates.sort_by(|a, b| {
        rank(&a.tag)
            .cmp(&rank(&b.tag))
            .then((b.end - b.start).cmp(&(a.end - a.start)))
            .then(b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.start.cmp(&b.start))
    });
    let mut out: Vec<Span> = Vec::new();
    for c in candidates {
        if out.iter().all(|o| !(c.start < o.end && o.start < c.end)) {
            out.push(c);
        }
    }
    out.sort_by_key(|s| s.start);
    out
}

/// Windows of at most `limit` characters, cut at a line break or ". " when
/// one lies in the last two thirds (Rudar's pipeline). Byte ranges.
pub fn windows(text: &str, limit: usize) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte = |ci: usize| if ci >= n { text.len() } else { chars[ci].0 };
    if n <= limit {
        return vec![(0, text.len())];
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < n {
        let mut end = (start + limit).min(n);
        if end < n {
            let slice = &text[byte(start)..byte(end)];
            let cut = slice.rfind('\n').into_iter().chain(slice.rfind(". ")).max();
            if let Some(c) = cut {
                let cut_ci = start + slice[..c].chars().count();
                if cut_ci > start + limit / 3 {
                    end = cut_ci + 1;
                }
            }
        }
        out.push((byte(start), byte(end)));
        start = end;
    }
    out
}

/// Rudar tag → Qvault category. `None` for tags Qvault does not redact
/// as personal data on their own (a town, a product, a bare postcode are
/// kept only as part of an address; see [`scan`]).
pub fn category(tag: &str, span: &str) -> Option<PiiCategory> {
    use PiiCategory::*;
    Some(match tag {
        "NAME_GIVEN" | "NAME_FAMILY" | "USERNAME" => PersonName,
        "DATE_OF_BIRTH" => DateOfBirth,
        "DATE" => Date,
        "LOCATION_ADDRESS" => Address,
        "ORGANIZATION" => CompanyName,
        "SSN" => NationalId,
        // "geslo, PIN ali davčna številka": typed by its digits.
        "SECRET" => {
            let d: String = span.chars().filter(|c| c.is_ascii_digit()).collect();
            if d.len() == 8 && crate::pipeline::patterns::checks::si_davcna_ok(span) {
                TaxId
            } else {
                ClientId
            }
        }
        "BANK_ACCOUNT" => {
            if crate::pipeline::patterns::checks::iban(span).is_some() {
                IBAN
            } else {
                BankAccount
            }
        }
        "CREDIT_CARD" => CreditCard,
        "IP_OR_MAC" => IpAddress,
        "EMAIL_ADDRESS" => Email,
        "PHONE_NUMBER" => PhoneNumber,
        "URL" => Url,
        "INTERNAL_ID" => ClientId,
        "MISC" => ClientId,
        _ => return None,
    })
}

/// Public bodies Rudar tags as ORGANIZATION (courts, ministries, agencies,
/// the state). Legal documents name them freely; they are not personal data.
pub fn public_body(span: &str) -> bool {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:sodišč\w*|sodnij\w*|ministrstv\w*|uprav[aeiou]\w*\s+republike|finančn\w+\s+uprav\w*|furs|zzzs|zavod\w*\s+za\s+zdravstveno|republik\w+\s+slovenij\w*|vlad[aeiou]\w*|državn\w+\s+(?:zbor|svet|pravobranilst)\w*|ustavn\w+|vrhovn\w+|vs\s+rs|us\s+rs|upravn\w+\s+enot\w*|občin\w*|policij\w*|tožilstv\w*|ombudsman|varuh\w*|informacijsk\w+\s+pooblaščen\w*|uradni\s+list|evropsk\w+\s+(?:unij|komisij|sodišč)\w*|zpiz|ajpes|banka\s+slovenije)").unwrap()
    })
    .is_match(span)
}

/// Statute and case-law references Rudar may tag as INTERNAL_ID
/// ("Uradni list RS, št. 69/03", "VS RS II Ips 123/2019").
fn legal_reference(text: &str, start: usize) -> bool {
    let from = text[..start].char_indices().rev().nth(40).map(|(i, _)| i).unwrap_or(0);
    let before = text[from..start].to_lowercase();
    ["uradni list", "ur. l.", "ul rs", "vs rs", "us rs", "sodbo", "sodba", "sklep", "odločb", "člen", "zakon"]
        .iter()
        .any(|k| before.contains(k))
}

/// Per-category confidence for Rudar detections (benchmark tag precision is
/// ~0.91; dates and organisations are the least precise in legal text).
pub fn confidence(category: &PiiCategory) -> f64 {
    use PiiCategory::*;
    match category {
        NationalId | IBAN | Email | PhoneNumber | Url | IpAddress | CreditCard | TaxId => 0.9,
        PersonName | Address | DateOfBirth | BankAccount => 0.85,
        CompanyName | ClientId => 0.7,
        _ => 0.65,
    }
}

#[derive(Debug, Default, Clone)]
pub struct RudarReport {
    pub entities: Vec<PiiEntity>,
    pub spans: usize,
    pub dropped: usize,
}

/// Raw model spans for a page (byte offsets into `text`).
pub fn page_spans(engine: &dyn RudarEngine, assets: &Assets, text: &str) -> Result<Vec<Span>, Layer3Error> {
    let mut out = Vec::new();
    for (ws, we) in windows(text, assets.schema.window_chars) {
        let window = &text[ws..we];
        if window.trim().is_empty() {
            continue;
        }
        let (ids, widx, wspans) = tokenize(assets, window).map_err(Layer3Error::Chunk)?;
        let n_real = words(&clean(window)).len();
        let (scores, count) = engine.spans(&ids, &widx, &assets.schema.schema_index)?;
        for s in decode(&assets.schema, window, &wspans, n_real, &scores, &count) {
            out.push(Span { start: s.start + ws, end: s.end + ws, ..s });
        }
    }
    Ok(out)
}

/// Rudar spans → Qvault detections. Adjacent given name + surname become one
/// name; a street, postcode and town in a row become one address.
pub fn detections(text: &str, page: u32, spans: &[Span], existing: &[(usize, usize)]) -> RudarReport {
    let mut rep = RudarReport { spans: spans.len(), ..Default::default() };
    // Merge neighbours separated only by spaces / ", ".
    let joinable = |a: &Span, b: &Span| -> bool {
        let gap = &text[a.end..b.start];
        let names = |t: &str| t == "NAME_GIVEN" || t == "NAME_FAMILY";
        let place = |t: &str| matches!(t, "LOCATION_ADDRESS" | "LOCATION_ZIP" | "LOCATION_CITY");
        let ok_gap = gap.chars().all(|c| c == ' ' || c == ',' || c == '\t') && gap.len() <= 3;
        ok_gap && ((names(&a.tag) && names(&b.tag) && !gap.contains(',')) || (place(&a.tag) && place(&b.tag) && (a.tag == "LOCATION_ADDRESS" || b.tag != "LOCATION_ADDRESS")))
    };
    let mut merged: Vec<(usize, usize, String, f32, bool)> = Vec::new(); // has_street
    for s in spans {
        if let Some(last) = merged.last_mut() {
            let prev = Span { start: last.0, end: last.1, tag: last.2.clone(), score: last.3 };
            if joinable(&prev, s) {
                last.1 = s.end;
                last.3 = last.3.min(s.score);
                if s.tag == "LOCATION_ADDRESS" {
                    last.4 = true;
                    last.2 = "LOCATION_ADDRESS".into();
                } else if last.2 != "LOCATION_ADDRESS" && s.tag.starts_with("NAME_") {
                    last.2 = "NAME_GIVEN".into();
                }
                continue;
            }
        }
        merged.push((s.start, s.end, s.tag.clone(), s.score, s.tag == "LOCATION_ADDRESS"));
    }
    for (mut start, end, tag, _score, mut has_street) in merged {
        // Rudar often tags only "5000 Nova Gorica": take the street and
        // house number right before it on the same line ("Vojkova cesta 63, ").
        if !has_street && tag != "LOCATION_ADDRESS" && text[start..end].chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
            if let Some(s0) = street_before(text, start) {
                start = s0;
                has_street = true;
            }
        }
        let span_text = &text[start..end];
        // A town or postcode on its own is not redacted (Qvault's rule for
        // every language); with a street it is part of the address.
        let tag = if has_street { "LOCATION_ADDRESS".to_string() } else { tag };
        let Some(mut category) = category(&tag, span_text) else {
            rep.dropped += 1;
            continue;
        };
        if category == PiiCategory::Date && crate::pipeline::regex_scanner::after_dob_label(text, start) {
            category = PiiCategory::DateOfBirth;
        }
        if category == PiiCategory::CompanyName && public_body(span_text) {
            rep.dropped += 1;
            continue;
        }
        if category == PiiCategory::ClientId && legal_reference(text, start) {
            rep.dropped += 1;
            continue;
        }
        // A bare year or "8. dne v mesecu" is not a calendar date.
        if category == PiiCategory::Date && (!span_text.chars().any(|c| c.is_ascii_digit()) || span_text.trim().len() <= 4 || span_text.contains("dne v mesecu")) {
            rep.dropped += 1;
            continue;
        }
        if !llm_scanner::plausible(span_text, &category, 0) || llm_scanner::stoplisted(span_text, &category) {
            rep.dropped += 1;
            continue;
        }
        if existing.iter().any(|(es, ee)| start < *ee && *es < end) {
            rep.dropped += 1;
            continue;
        }
        rep.entities.push(PiiEntity {
            id: uuid::Uuid::new_v4().to_string(),
            text: span_text.to_string(),
            start,
            end,
            page,
            replacement: category.replacement_label().to_string(),
            confidence: confidence(&category),
            category,
            layer: LAYER.to_string(),
        });
    }
    rep
}

/// Start of "Street name 12a, " (or a village "Zgornje Pirniče 12, ") that
/// ends right before `pos`, on the same line.
fn street_before(text: &str, pos: usize) -> Option<usize> {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"\b(?:[\p{Lu}][\p{L}.]*|ulica|cesta|c\.|ul\.|trg|pot|na|ob|pri|v|nad|pod|heroja|IV|[IVX]+)(?:[ ](?:[\p{L}][\p{L}.]*|[IVX]+))*,?[ ]\d{1,4}[a-zA-Z]?,[ \t]*$").unwrap()
    });
    let line_start = text[..pos].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let from = text[..pos].char_indices().rev().nth(60).map(|(i, _)| i).unwrap_or(0).max(line_start);
    let m = re.find(&text[from..pos])?;
    let mut start = from + m.start();
    // Do not swallow a leading role or label ("stanujoč", "naslov:").
    let words: Vec<(usize, &str)> = text[start..pos].split(' ').scan(start, |o, w| {
        let at = *o;
        *o += w.len() + 1;
        Some((at, w))
    }).collect();
    for (at, w) in words {
        if w.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
            start = at;
            break;
        }
    }
    Some(start)
}

/// Score and post-process one page.
pub fn scan(engine: &dyn RudarEngine, assets: &Assets, text: &str, page: u32, existing: &[(usize, usize)]) -> Result<RudarReport, Layer3Error> {
    if text.trim().is_empty() {
        return Ok(RudarReport::default());
    }
    let spans = page_spans(engine, assets, text)?;
    Ok(detections(text, page, &spans, existing))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema() -> Schema {
        Schema {
            schema_ids: vec![1, 2],
            schema_index: vec![0, 1, 1],
            tags: vec!["NAME_GIVEN".into(), "NAME_FAMILY".into()],
            threshold: 0.55,
            priority: vec!["NAME_GIVEN".into(), "NAME_FAMILY".into()],
            window_chars: 1800,
            max_width: 2,
        }
    }

    #[test]
    fn words_match_gliner2_splitter() {
        let t = "Pišite na ana.kralj@example.si ali https://x.si/a?b=1, tel. 041-555 019.";
        let w: Vec<&str> = words(t).iter().map(|&(s, e)| &t[s..e]).collect();
        assert_eq!(w, vec!["Pišite", "na", "ana.kralj@example.si", "ali", "https://x.si/a?b=1,", "tel", ".", "041-555", "019", "."]);
    }

    #[test]
    fn decode_thresholds_suppresses_and_trims_titles() {
        let s = schema();
        let text = "dr. Ana Kralj.";
        let ws = words(text); // dr . Ana Kralj .
        assert_eq!(ws.len(), 5);
        let l = ws.len();
        let mut scores = vec![0.0f32; 2 * l * 2];
        let at = |li: usize, st: usize, w: usize| (li * l + st) * 2 + w;
        scores[at(0, 2, 0)] = 0.9; // "Ana" given
        scores[at(0, 2, 1)] = 0.6; // "Ana Kralj" given (overlaps, lower)
        scores[at(1, 3, 0)] = 0.8; // "Kralj" family
        let out = decode(&s, text, &ws, l, &scores, &[0.0, 1.0]);
        let got: Vec<(&str, &str)> = out.iter().map(|x| (&text[x.start..x.end], x.tag.as_str())).collect();
        assert_eq!(got, vec![("Ana", "NAME_GIVEN"), ("Kralj", "NAME_FAMILY")]);
        // count head says "nothing"
        assert!(decode(&s, text, &ws, l, &scores, &[2.0, 1.0]).is_empty());
        let rep = detections(text, 0, &out, &[]);
        assert_eq!(rep.entities.len(), 1);
        assert_eq!(rep.entities[0].text, "Ana Kralj");
        assert_eq!(rep.entities[0].category, PiiCategory::PersonName);
    }

    #[test]
    fn windows_cut_at_sentence_ends() {
        let t = "Prvi stavek je tukaj. Drugi stavek je tudi tukaj. Tretji.";
        let w = windows(t, 30);
        assert!(w.len() >= 2);
        assert_eq!(w.first().unwrap().0, 0);
        assert_eq!(w.last().unwrap().1, t.len());
        for pair in w.windows(2) {
            assert_eq!(pair[0].1, pair[1].0);
        }
        assert_eq!(windows("kratko", 30), vec![(0, 6)]);
    }

    #[test]
    fn postcode_and_town_take_the_street_before_them() {
        let t = "seja družbe Lesnina d.o.o., Vojkova cesta 63, 5000 Nova Gorica, ki je";
        let z = t.find("5000").unwrap();
        assert_eq!(&t[street_before(t, z).unwrap()..z], "Vojkova cesta 63, ");
        let t2 = "naslov: Ulica heroja Šlandra 12, 2000 Maribor";
        let z2 = t2.find("2000").unwrap();
        assert_eq!(&t2[street_before(t2, z2).unwrap()..z2], "Ulica heroja Šlandra 12, ");
        let t3 = "Rožna dolina, Cesta IV 36, 1000 Ljubljana";
        let z3 = t3.find("1000").unwrap();
        assert!(t3[street_before(t3, z3).unwrap()..z3].starts_with("Cesta IV 36") || t3[street_before(t3, z3).unwrap()..z3].starts_with("Rožna"));
        assert_eq!(street_before("v Ljubljani, 1000 Ljubljana", 13), None);
    }

    #[test]
    fn categories_and_public_bodies() {
        assert_eq!(category("SECRET", "44556675"), Some(PiiCategory::TaxId));
        assert_eq!(category("BANK_ACCOUNT", "SI56 0201 0001 2345 641"), Some(PiiCategory::IBAN));
        assert_eq!(category("LOCATION_CITY", "Maribor"), None);
        assert!(public_body("Okrožnem sodišču v Novi Gorici"));
        assert!(public_body("Finančno upravo Republike Slovenije"));
        assert!(public_body("FURS"));
        assert!(!public_body("Gradbeništvo Kos d.o.o."));
    }

    /// Golden ids from the Python model (`tools/rudar/golden.py`), when the
    /// model files are available: QVAULT_RUDAR_DIR=<dir with tokenizer.json,
    /// rudar_schema.json, golden.json>.
    #[test]
    fn tokenizer_matches_python_when_available() {
        let Some(dir) = std::env::var_os("QVAULT_RUDAR_DIR") else { return };
        let dir = std::path::PathBuf::from(dir);
        let assets = Assets::load(&dir.join("tokenizer.json"), &dir.join("rudar_schema.json")).unwrap();
        let golden: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
        for g in golden.as_array().unwrap() {
            let text = g["text"].as_str().unwrap();
            let (ids, widx, _) = tokenize(&assets, text).unwrap();
            let want: Vec<u32> = serde_json::from_value(g["input_ids"].clone()).unwrap();
            let want_w: Vec<u32> = serde_json::from_value(g["word_index"].clone()).unwrap();
            assert_eq!(ids, want, "ids for {:?}", text);
            assert_eq!(widx, want_w, "word index for {:?}", text);
        }
    }
}
