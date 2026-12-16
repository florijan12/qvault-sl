//! Slovenia (SI). Identifiers, phone numbers, dates, addresses and court
//! references as they are written in Slovenian legal documents.
//!
//! Bare numbers are taken only when a checksum backs them (EMŠO); short
//! numbers such as the 8-digit davčna številka need a label, because a bare
//! 8-digit run passes the mod-11 check one time in eleven.

use crate::pipeline::types::PiiCategory;
use super::checks;
use super::global::PatternDef;

/// Slovenian month names in every case used with a day ("15. marca 2024",
/// "v mesecu juniju 2024", "januar 2025").
pub const MONTHS_SL: &str = "januar(?:ja|ju)?|februar(?:ja|ju)?|marec|marca|marcu|april(?:a|u)?|maj(?:a|u)?|junij(?:a|u)?|julij(?:a|u)?|avgust(?:a|u)?|september|septembra|septembru|oktober|oktobra|oktobru|november|novembra|novembru|december|decembra|decembru";

/// Area codes of Slovenian licence plates.
const PLATE_AREAS: &str = "LJ|MB|CE|KR|NM|KP|GO|MS|KK|SG|PO";

/// Court register codes (vpisniki) seen in case numbers: "I P 1234/2021",
/// "II Cp 55/2020", "VIII Pd 12/2019", "Kp 7/2022".
const SI_REGISTERS: &str = "P|Pd|Ps|Pdp|Psp|Pg|Cp|Cpg|Cdn|Kp|K|Kpd|Ks|Ikp|Ips|Up|U|N|Ns|R|Rg|D|In|Ig|I|St|Pr|Prp|Zp|Pl|Pv|Kr|Kz|Sp|Pom|Pz|Zg|VL|VDSS";

pub fn si_patterns() -> Vec<PatternDef> {
    use PiiCategory::*;
    vec![
        // ── Identifiers ────────────────────────────────────────────────
        // EMŠO after a label: kept even with a bad control digit (typos in
        // real documents), at lower confidence.
        PatternDef::new(r"(?i)\bEM[ŠS]O(?:\s+(?:številka|št\.?))?[\s:.,]*(\d{13})\b", NationalId, 11)
            .group(1)
            .check(checks::si_emso_labelled),
        // Bare EMŠO: 13 digits with a valid date and mod-11 control digit.
        PatternDef::new(r"\b\d{13}\b", NationalId, 10).check(checks::si_emso),
        // Davčna številka / ID za DDV (8 digits, optional SI prefix).
        PatternDef::new(
            r"(?i)\b(?:davčn[aeio]\s+(?:številk[aeio]|št\.?)|D[ŠS]|(?:identifikacijsk[aeio]\s+številk[aeio]|ID\s+(?:št\.?\s+)?)za\s+DDV|ID\s+DDV|DDV\s+(?:številka|št\.?))(?:\s*:)?[\s:.,]*((?:SI\s?)?\d{8})\b",
            TaxId,
            12,
        )
        .group(1)
        .check(checks::si_davcna_labelled),
        // Matična številka (company register number: 7 digits, often + "000").
        PatternDef::new(
            r"(?i)\b(?:matičn[aeio]\s+(?:številk[aeio]|št\.?)|M[ŠS])(?:\s*:)?[\s:.,]*(\d{7}(?:\d{3})?)\b",
            TaxId,
            11,
        )
        .group(1),
        // Health insurance card (ZZZS number, 9 digits).
        PatternDef::new(
            r"(?i)\b(?:ZZZS|številk[aeio]\s+zavarovane\s+osebe|kartic[aeio]\s+zdravstvenega\s+zavarovanja)(?:\s+(?:številka|št\.?))?[\s:.,]*(\d{9})\b",
            NationalId,
            10,
        )
        .group(1),
        // Osebna izkaznica.
        PatternDef::new(
            r"(?i)\bosebn[aeoi]+\s+izkaznic[aeoi](?:\s+(?:številka|št\.?))?[\s:.,]*([A-Z]{0,2}\d{6,9})\b",
            NationalId,
            10,
        )
        .group(1),
        // Potni list.
        PatternDef::new(
            r"(?i)\bpotn(?:i|ega|em)\s+list(?:a|u)?(?:\s+(?:številka|št\.?))?[\s:.,]*([A-Z]{1,2}\d{6,8})\b",
            PassportNumber,
            10,
        )
        .group(1),
        // Vozniško dovoljenje.
        PatternDef::new(
            r"(?i)\bvozni[šs]k(?:o|ega|em)\s+dovoljenj(?:e|a|u)(?:\s+(?:številka|št\.?))?[\s:.,]*([A-Z]{0,2}\d{5,10})\b",
            DriversLicense,
            10,
        )
        .group(1),
        // ── Bank accounts ───────────────────────────────────────────────
        // Pre-IBAN transakcijski račun "02010-0012345678" (5-10 digits).
        PatternDef::new(r"\b\d{5}-\d{8,10}\b", BankAccount, 7),
        // ── Court and file references ───────────────────────────────────
        // "opr. št. I P 1234/2021", "opravilna številka: VL 12345/2022"
        PatternDef::new(
            r"(?i)\b(?:opr\.\s*št\.|opravilna\s+številka|št\.\s+zadeve|zadeva\s+št\.)[\s:]*((?:[IVX]{1,4}\s+)?[A-Z][A-Za-z]{0,3}\s+\d{1,6}/\d{2,4}(?:-\d{1,3})?)",
            CaseNumber,
            10,
        )
        .group(1),
        // Bare court numbers with a register code: "II Cp 123/2020".
        PatternDef::new(
            &format!(r"\b(?:[IVX]{{1,4}}\s+)?(?:{})\s+\d{{1,6}}/\d{{4}}\b", SI_REGISTERS),
            CaseNumber,
            8,
        ),
        // Client, policy, claim and file numbers: "po polici št. AO-2023-4418",
        // "številka škodnega primera ŠP 23-118902", "naš znak: MP-2025/0371",
        // "s sklicem SI00 371-2025".
        PatternDef::new(
            r"(?i)\b(?:(?:po\s+)?(?:polic[aeiio]|zavarovaln[aeio]+\s+polic[aeio])\s+(?:št\.|številka)|(?:številk[aeio]|št\.)\s+(?:stranke|police|zavarovalne\s+police|škodnega\s+primera|škode|spisa|dosjeja|pogodbe)|škodn(?:i|ega)\s+primer(?:a)?\s+(?:št\.|številka)|naša\s+št\.|vaša\s+št\.|naš\s+znak|vaš\s+znak|sklic(?:em|a)?)(?:\s*:)?[\s:.,]*((?:SI\d{2}\s)?(?:[\p{Lu}]{1,4}[ -])?[A-Z0-9][A-Z0-9/-]*\d[A-Z0-9/-]*)",
            ClientId,
            9,
        )
        .group(1),
        // ── Licence plates ──────────────────────────────────────────────
        PatternDef::new(
            &format!(
                r"(?i)\b(?:registrsk[aeio]\s+(?:številk[aeio]|oznak[aeio]|tablic[aeio])|reg\.\s*(?:št\.|oznaka|tablica))(?:\s+vozila)?[\s:.,]*((?:{})[ -]?[A-Z0-9]{{1,3}}-?[A-Z0-9]{{1,3}})",
                PLATE_AREAS
            ),
            LicensePlate,
            9,
        )
        .group(1),
        PatternDef::new(&format!(r"\b(?:{})[ -][A-Z0-9]{{2}}-[A-Z0-9]{{2,3}}\b", PLATE_AREAS), LicensePlate, 6),
        // ── Money ───────────────────────────────────────────────────────
        PatternDef::new(r"\b\d[\d.,]*\s?(?:evr(?:ov|a|i|om|u)|EUR)\b", MonetaryAmount, 8),
        // ── Dates ───────────────────────────────────────────────────────
        // "15. marca 2024", "1. januar 2025", "marca 2024"
        PatternDef::new(&format!(r"(?i)\b(?:\d{{1,2}}\.\s*)?(?:{})\s+\d{{4}}\b", MONTHS_SL), Date, 8),
        // "15. 3. 2024", "15.03.2024", "15. 03. 2024"
        PatternDef::new(r"\b\d{1,2}\.\s?\d{1,2}\.\s?\d{4}\b", Date, 7),
        // ── Addresses ───────────────────────────────────────────────────
        // Street with a type word: "Slovenska cesta 15", "Celovška c. 25",
        // "Ulica Pohorskega bataljona 12a", "Trg OF 13", "Pot na Fužine 2",
        // optionally followed by "1000 Ljubljana".
        PatternDef::new(
            r"(?:\b(?:[\p{Lu}][\p{Ll}]+[ ]){1,3}(?:cesta|c\.|ulica|ul\.|trg|nabrežje|pot|steza|drevored|sprehajališče|naselje|vas)|\b(?:Cesta|Ulica|Ul\.|Trg|Pot|Nabrežje|Drevored|Naselje)(?:[ ][\p{L}]+\.?){1,4})[ ]\d{1,4}[a-zA-Z]?(?:,[ \t]*(?:SI-)?[1-9]\d{3}[ \t]+[\p{Lu}][\p{Ll}]+(?:[ ](?:(?:pri|ob|na|v|nad|pod)[ ])?(?:[\p{Lu}][\p{Ll}]+|mesto))?)?",
            Address,
            7,
        ),
        // Any "Name 12, 1000 Town" (village addresses have no street word).
        PatternDef::new(
            r"\b[\p{Lu}][\p{L}.]*(?:[ ][\p{L}.]+){0,3}[ ]\d{1,4}[a-zA-Z]?,[ \t]*(?:SI-)?[1-9]\d{3}[ \t]+[\p{Lu}][\p{Ll}]+(?:[ ](?:(?:pri|ob|na|v|nad|pod)[ ])?(?:[\p{Lu}][\p{Ll}]+|mesto))?",
            Address,
            6,
        ),
        // ── Phones ──────────────────────────────────────────────────────
        // International with 00: "00386 41 123 456"
        PatternDef::new(r"\b00386[\s/-]?\d[\d\s/-]{6,12}\d\b", PhoneNumber, 6),
        // Landline "01 234 56 78", "(01) 234 56 78", "01/234-56-78"
        PatternDef::new(r"(?:\(0[1-7]\)|\b0[1-7])[ /-]?\d{3}[ -]?\d{2}[ -]?\d{2}\b", PhoneNumber, 5),
        // Mobile / non-geographic "041 123 456", "031/234-567", "080 12 34"
        PatternDef::new(r"\b0[3-9]\d[ /-]?\d{3}[ -]?\d{3}\b", PhoneNumber, 5),
    ]
}
