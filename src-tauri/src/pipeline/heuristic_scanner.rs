use regex::Regex;
use uuid::Uuid;
use std::collections::HashSet;
use crate::pipeline::types::{PiiEntity, PiiCategory};

/// Heuristic-based scanner for detecting person names and company names in legal documents.
/// Uses contextual patterns and capitalization analysis rather than ML.
pub struct HeuristicScanner {
    // Patterns that capture "Name, Title" or "Name – percentage"
    name_title_re: Regex,
    name_percentage_re: Regex,
    // Capitalized word sequences on a single line (2+ words)
    cap_sequence_re: Regex,
    // Company patterns: "Foo Bar LLC", "Foo Bar Inc.", "ELEVADORES ZENIT LTDA" etc.
    company_suffix_re: Regex,
    // Company patterns from context: "... of CompanyName, a Delaware ..."
    company_entity_re: Regex,
    // Company name + percentage pattern (like name percentage)
    company_percentage_re: Regex,
    // Brazilian contract patterns: "representada por Name", "sócio Name"
    br_representative_re: Regex,
    // Brazilian address patterns: "Rua ..., 123, Bairro, CEP 00000-000"
    br_address_re: Regex,
    // Slovenian: "Petrol d.d.", "Gradbeništvo Novak d.o.o.", "Janez Novak s.p."
    si_company_re: Regex,
    // Slovenian: "ki ga zastopa direktor Janez Novak", "tožnik Marko Kralj"
    si_representative_re: Regex,
    // Slovenian honorifics: "g. Novak", "ga. Marija Horvat", "gospod Kralj"
    si_honorific_re: Regex,
    // Slovenian role nouns that start a sentence before a name ("Kupec Janez
    // Novak ..."); trimmed off the front of capitalised sequences.
    si_leading_roles: HashSet<&'static str>,
    // Common terms that look like names but aren't
    stop_phrases: HashSet<&'static str>,
    stop_words: HashSet<&'static str>,
    // Formal legal entity suffixes (LLC, Inc, etc.)
    company_suffixes: HashSet<&'static str>,
    // Words that strongly suggest a company name (Industries, Ventures, etc.)
    company_indicators: HashSet<&'static str>,
}

impl HeuristicScanner {
    pub fn new() -> Self {
        // "Firstname Lastname, Title" where Title is a known role (EN + PT-BR)
        // Supports names with multiple connector words: "Gustavo Lima Caldeira de Andrada"
        let name_title_re = Regex::new(
            r"([A-ZÀ-ÚČŠŽĆĐ][a-zà-ÿčšžćđ]+(?:[ ]+(?:de|da|do|dos|das|van|von|del|di|el|la|le))*(?:[ ]+[A-ZÀ-ÚČŠŽĆĐ][a-zà-ÿčšžćđ]+(?:[ ]+(?:de|da|do|dos|das|van|von|del|di|el|la|le))*)+),\s*(?:Manager|Shareholder|Member|Director|Officer|President|Secretary|Treasurer|Partner|Attorney|Counsel|Agent|Trustee|Executor|Administrator|Signatory|Authorized\s+Representative|Diretor|Gerente|Presidente|Sócio|Administrador|Procurador|Representante\s+Legal)"
        ).unwrap();

        // "Firstname Lastname – XX.XXXX%" (distribution tables)
        let name_percentage_re = Regex::new(
            r"([A-ZČŠŽĆĐ][a-zà-ÿčšžćđ]+(?:[ ]+(?:de|da|do|dos|das|van|von|del|di|el|la|le))*(?:[ ]+[A-ZČŠŽĆĐ][a-zà-ÿčšžćđ]+(?:[ ]+(?:de|da|do|dos|das|van|von|del|di|el|la|le))*)+)\s*[–—\-]\s*\d+(?:\.\d+)?%"
        ).unwrap();

        // General: 2+ consecutive capitalized words on the SAME line
        let cap_sequence_re = Regex::new(
            r"(?m)^.*?([A-ZČŠŽĆĐ][a-zà-ÿčšžćđ]+(?:[ ]+(?:de|da|do|dos|das|van|von|del|di|el|la|le))*(?:[ ]+[A-ZČŠŽĆĐ][a-zà-ÿčšžćđ]+(?:[ ]+(?:de|da|do|dos|das|van|von|del|di|el|la|le))*)+)"
        ).unwrap();

        // Company with suffix: "CS Digital Ventures LLC", "Acme Corp.", "ELEVADORES ZENIT LTDA"
        // Matches sequences of words (including uppercase, mixed case, single uppercase letters) followed by a company suffix
        // Requires at least 2 words before the suffix to avoid "Restated Limited" false positives
        let company_suffix_re = Regex::new(
            r"\b((?:[A-ZÀ-ÚČŠŽĆĐ][A-Za-zà-ÿčšžćđ]*(?:[ ]+(?:de|da|do|dos|das|e|y)?[ ]*[A-ZÀ-ÚČŠŽĆĐ][A-Za-zà-ÿčšžćđ]*)*))[ ]+(LLC|Inc\.?|Corp\.?|Corporation|Ltd\.?|Limited|LLP|LP|PLC|GmbH|S\.?A\.?|SARL|AG|BV|NV|Pty|Co\.?|LTDA\.?|Ltda\.?|EIRELI|ME|EPP|S/?S|Cia\.?)\b"
        ).unwrap();

        // "...of CompanyName, a Delaware limited liability company..." or "A CONTRATADA é Bravado ..."
        let company_entity_re = Regex::new(
            r"(?:of|by|to|from|with|and|é)\s+((?:[A-ZÀ-ÚČŠŽĆĐ][A-Za-zà-ÿčšžćđ]*(?:\s+(?:de|da|do|dos|das|e|y)?\s*[A-ZÀ-ÚČŠŽĆĐ][A-Za-zà-ÿčšžćđ]*)*)\s+(?:LLC|Inc\.?|Corp\.?|Corporation|Ltd\.?|Limited|LLP|LP|LTDA\.?|Ltda\.?|EIRELI|ME|EPP))"
        ).unwrap();

        // "CompanyName LLC – XX.XXXX%" in distribution tables
        let company_percentage_re = Regex::new(
            r"((?:[A-Z][A-Za-z]*(?:[ ]+[A-Z][A-Za-z]*)*[ ]+(?:LLC|Inc\.?|Corp\.?|Ltd\.?)?))\s*[–—\-]\s*\d+(?:\.\d+)?%"
        ).unwrap();

        // Brazilian: "representada por Giuliano Ferrari", "seu sócio Guilherme Barile"
        let br_representative_re = Regex::new(
            r"(?:representad[ao]|firmad[ao])(?:\s+(?:por|pelo|pela))(?:\s+(?:seu|sua|seus|suas))?\s+(?:sócio|sócia|diretor|diretora|administrador|administradora|procurador|procuradora|gerente|representante)?\s*([A-ZÀ-ÚČŠŽĆĐ][a-zà-ÿčšžćđ]+(?:[ ]+(?:de|da|do|dos|das))*(?:[ ]+[A-ZÀ-ÚČŠŽĆĐ][a-zà-ÿčšžćđ]+(?:[ ]+(?:de|da|do|dos|das))*)+)"
        ).unwrap();

        // Brazilian address: "Rua/Alameda/Avenida ... , NNN"
        let br_address_re = Regex::new(
            r"(?:na|à|na\s+)?((?:Rua|Alameda|Avenida|Av\.?|Travessa|Praça|Estrada|Rodovia)\s+[A-ZÀ-ÚČŠŽĆĐ][A-Za-zà-ÿčšžćđ]+(?:[\s,]+[A-Za-zà-ÿčšžćđ0-9]+)*,\s*(?:n[°ºo]?\s*)?\d+(?:\s*[,/]\s*[A-Za-zà-ÿčšžćđ0-9\s]+)*)"
        ).unwrap();

        // Slovenian legal-form suffixes. A name is 1-6 words (capitalised or
        // digits, with "in"/"za"/"ter" between) right before the suffix.
        let si_company_re = Regex::new(
            r"\b((?:[\p{Lu}0-9][\p{L}0-9&'-]*)(?:[ ]+(?:[\p{Lu}0-9][\p{L}0-9&'.-]*|in|za|ter|&)){0,5}),?[ ]+(d\.[ ]?o\.[ ]?o\.|d\.[ ]?d\.|k\.[ ]?d\.[ ]?d\.|k\.[ ]?d\.|d\.[ ]?n\.[ ]?o\.|s\.[ ]?p\.|so\.[ ]?p\.|z\.[ ]?o\.[ ]?o\.)"
        ).unwrap();

        // A Slovenian role (in any case form) or a representation phrase,
        // optional titles, then a 2+ word capitalised name.
        let si_representative_re = Regex::new(
            r"\b(?:ki\s+(?:ga|jo|ju|jih)\s+zastopa(?:ta|jo)?|zastopan[aeio]?\s+po|zakonit[aiemu]+\s+zastopni(?:k|ca|ku|ci|kom|co)|pooblaščen(?:ec|ka|cu|ki|cem|ko)|direktor(?:ica|ju|ici|jem|ico)?|prokurist(?:ka|u|ki|om|ko)?|odvetni(?:k|ca|ku|ci|kom|co)|notar(?:ka|ju|ki|jem|ko)?|tožni(?:k|ca|ku|ci|kom|co)|tožen(?:ec|ka|cu|ki|cem|ko)|upni(?:k|ca|ku|ci|kom|co)|dolžni(?:k|ca|ku|ci|kom|co)|kup(?:ec|ka|cu|ki|cem|ko)|prodajal(?:ec|ka|cu|ki|cem|ko)|najemni(?:k|ca|ku|ci|kom|co)|najemodajal(?:ec|ka|cu|ki|cem|ko)|delav(?:ec|ka|cu|ki|cem|ko)|priča|priči|sodni(?:k|ca|ku|ci)|zapustni(?:k|ca|ka|ce)|dedič(?:ka|u|i)?|oškodovan(?:ec|ka|cu|ki)|obdolžen(?:ec|ka|cu|ki)|osumljen(?:ec|ka|cu|ki)|predlagatelj(?:ica|u|ici)?|pritožni(?:k|ca|ku|ci)|zavarovan(?:ec|ka|cu|ki)|podpisan(?:i|a)|imenovan(?:i|a))[\s:,]+(?:(?:g\.|ga\.|gdč\.|dr\.|mag\.|prof\.|izr\.|doc\.|univ\.|dipl\.|inž\.|oec\.|iur\.|med\.)\s*)*([\p{Lu}][\p{Ll}]+(?:-[\p{Lu}][\p{Ll}]+)?(?:[ ]+[\p{Lu}][\p{Ll}]+(?:-[\p{Lu}][\p{Ll}]+)?)+)"
        ).unwrap();

        let si_honorific_re = Regex::new(
            r"\b(?:g\.|ga\.|gdč\.|gospod(?:a|u|om)?|gospa|gospe|gospo|gospej)\s+(?:(?:dr\.|mag\.|prof\.)\s+)*([\p{Lu}][\p{Ll}]+(?:-[\p{Lu}][\p{Ll}]+)?(?:[ ]+[\p{Lu}][\p{Ll}]+(?:-[\p{Lu}][\p{Ll}]+)?)?)"
        ).unwrap();

        let si_leading_roles: HashSet<&'static str> = [
            "Kupec", "Kupka", "Prodajalec", "Prodajalka", "Najemnik", "Najemnica",
            "Najemodajalec", "Najemodajalka", "Tožnik", "Tožnica", "Toženec", "Toženka",
            "Upnik", "Upnica", "Dolžnik", "Dolžnica", "Direktor", "Direktorica",
            "Prokurist", "Prokuristka", "Gospod", "Gospa", "Priča", "Delavec", "Delavka",
            "Delodajalec", "Pooblaščenec", "Pooblaščenka", "Zastopnik", "Zastopnica",
            "Odvetnik", "Odvetnica", "Notar", "Notarka", "Stranka", "Zavarovanec",
            "Zavarovanka", "Oškodovanec", "Oškodovanka", "Obdolženec", "Obdolženka",
            "Osumljenec", "Osumljenka", "Pritožnik", "Pritožnica", "Predlagatelj",
            "Predlagateljica", "Nasprotni", "Dedič", "Dedinja", "Zapustnik", "Zapustnica",
            "Pokojni", "Pokojna", "Sodnik", "Sodnica", "Družba", "Podjetje", "Naročnik",
            "Naročnica", "Izvajalec", "Izvajalka", "Posojilodajalec", "Posojilojemalec",
            "Darovalec", "Darovalka", "Obdarjenec", "Obdarjenka", "Porok", "Zastavitelj",
            "Pogodbenik", "Podpisani", "Podpisana", "Spoštovani", "Spoštovana", "Ime",
            "Priimek", "Naslov", "Prebivališče", "Stalno", "Začasno",
            // Function words that start a sentence before a company or name
            "Med", "Pri", "Od", "Do", "Za", "Na", "In", "Ter", "V", "Z", "S", "K", "O",
        ].iter().copied().collect();

        let stop_phrases: HashSet<&'static str> = [
            // Two-word legal/document terms
            "Amendment No", "Amended And", "Annual Income",
            "Bank Account", "Banker Fee",
            "Capital Contribution", "Case Reference", "Closing Consideration",
            "Company Agreement", "Court File", "Credit Card",
            "Earn Out", "Emergency Contact", "Employment Information",
            "Financial Information", "Full Satisfaction",
            "General Release",
            "Limited Liability",
            "Medical Record", "Miscellaneous Except",
            "Net Proceeds",
            "Oak Street",
            "Restated Limited",
            "Side Agreements", "Social Security",
            "Tax Treatment", "Transaction Costs",
            "Witness Whereof",
            // Three-word
            "Client Intake Form", "Court File Number",
            "Distribution Of Transaction", "Social Security Number",
            "Medical Record Number",
            // Portuguese legal terms
            "Cadastro Nacional", "Pessoas Jurídicas",
            "Objeto Do Contrato", "Prazo Do Contrato",
            "Cidade De", "Estado De", "Vila Santa",
            // Slovenian
            "Republika Slovenija", "Republike Slovenije", "Republiki Sloveniji",
            "Republiko Slovenijo", "Evropska Unija", "Evropske Unije", "Evropski Uniji",
            "Uradni List", "Ustavno Sodišče", "Vrhovno Sodišče", "Višje Sodišče",
            "Okrožno Sodišče", "Okrajno Sodišče", "Delovno Sodišče", "Upravno Sodišče",
        ].iter().copied().collect();

        let stop_words: HashSet<&'static str> = [
            // Common English words that get capitalized at starts
            "The", "This", "That", "These", "Those", "Which", "What",
            "When", "Where", "While", "With", "From", "Into", "Upon",
            "After", "Before", "Between", "Under", "Over", "About",
            "Each", "All", "Any", "Such", "Every", "Both", "Some",
            "Most", "Many", "Other", "Another", "Several", "Few",
            "Following", "Including", "Except", "Without",
            // Legal/document terms
            "Amendment", "Amended", "Restated", "Limited", "Liability",
            "Company", "Agreement", "Recitals", "Whereas", "Transaction",
            "Closing", "Consideration", "Proceeds", "Members",
            "Section", "Article", "Pursuant", "Herein", "Thereof",
            "General", "Release", "Representation", "Satisfaction",
            "Capital", "Contribution", "Tax", "Treatment", "Miscellaneous",
            "Witness", "Whereof", "State", "Federal", "United", "States",
            "Distribution", "Costs", "Investment", "Payment", "Prior",
            "Financial", "Information", "Employment", "Emergency",
            "Contact", "Credit", "Card", "Account", "Bank", "Record",
            "Medical", "Social", "Security", "Number", "Court", "File",
            "Case", "Reference", "Annual", "Income",
            "Street", "Avenue", "Road", "Boulevard", "Drive", "Lane", "Plaza",
            // Portuguese address terms
            "Rua", "Alameda", "Avenida", "Travessa", "Praça", "Estrada", "Rodovia",
            "Vila", "Bairro", "Jardim", "Parque", "Centro",
            "Not", "For", "Avoidance", "Doubt", "Exhibit",
            "Schedule", "Appendix", "Annex", "Name", "Date",
            // Portuguese legal/document terms
            "Contrato", "Contratante", "Contratada", "Contratado",
            "Cláusula", "Objeto", "Prazo", "Presente", "Serviços",
            "Cadastro", "Nacional", "Pessoas", "Jurídicas",
            "Cidade", "Estado", "Sede", "Inscrita", "Inscrito",
            // Slovenian legal/document terms (capitalised at sentence start)
            "Pogodba", "Pogodbe", "Pogodbo", "Pogodbeni", "Pogodbena", "Pogodbeno",
            "Člen", "Členu", "Stranki", "Stranka", "Strank", "Republika", "Republike",
            "Slovenija", "Slovenije", "Sloveniji", "Zakon", "Zakona", "Zakonu",
            "Uradni", "Ljubljana", "Ljubljani", "Maribor", "Mariboru", "Sodišče",
            "Sodišča", "Sklep", "Sodba", "Sodbo", "Priloga", "Aneks", "Datum", "Kraj",
            "Podpis", "Žig", "Predmet", "Opomba", "Zadeva", "Spoštovani", "Spoštovana",
            "Ime", "Priimek", "Naslov", "Telefon", "Mobitel", "Davčna", "Matična",
        ].iter().copied().collect();

        let company_suffixes: HashSet<&'static str> = [
            // Formal legal entity suffixes (US/EU)
            "LLC", "Inc", "Inc.", "Corp", "Corp.", "Corporation",
            "Ltd", "Ltd.", "Limited", "LLP", "LP", "PLC",
            "GmbH", "SA", "S.A.", "SARL", "AG", "BV", "NV", "Pty", "Co", "Co.",
            // Brazilian entity suffixes
            "LTDA", "LTDA.", "Ltda", "Ltda.", "EIRELI", "ME", "EPP", "S/S", "SS", "Cia", "Cia.",
        ].iter().copied().collect();

        let company_indicators: HashSet<&'static str> = [
            "Industries", "Enterprises", "Holdings", "Ventures", "Partners",
            "Associates", "Solutions", "Technologies", "Services",
            "Consulting", "Advisors", "Systems", "Networks",
            "International", "Global",
        ].iter().copied().collect();

        HeuristicScanner {
            name_title_re,
            name_percentage_re,
            cap_sequence_re,
            company_suffix_re,
            company_entity_re,
            company_percentage_re,
            br_representative_re,
            br_address_re,
            si_company_re,
            si_representative_re,
            si_honorific_re,
            si_leading_roles,
            stop_phrases,
            stop_words,
            company_suffixes,
            company_indicators,
        }
    }

    pub fn scan(&self, text: &str, page: u32, existing_ranges: &[(usize, usize)]) -> Vec<PiiEntity> {
        let mut entities: Vec<PiiEntity> = Vec::new();
        let mut matched_ranges: Vec<(usize, usize)> = existing_ranges.to_vec();

        // === Company detection (before person names to avoid overlap) ===

        // Pass 0s: Slovenian companies ("Petrol d.d.", "Novak d.o.o.").
        for cap in self.si_company_re.captures_iter(text) {
            if let (Some(name_part), Some(suffix)) = (cap.get(1), cap.get(2)) {
                let (name, start) = self.trim_si_roles(name_part.as_str(), name_part.start());
                if name.is_empty() {
                    continue;
                }
                let end = suffix.end();
                self.maybe_add_entity(&text[start..end], start, end, page, PiiCategory::CompanyName, 0.9, &mut entities, &mut matched_ranges);
            }
        }

        // Pass 0a: Company names with legal suffixes (LLC, Inc, Corp, etc.)
        for cap in self.company_suffix_re.captures_iter(text) {
            if let (Some(name_part), Some(suffix)) = (cap.get(1), cap.get(2)) {
                let full_start = name_part.start();
                let full_end = suffix.end();
                let full_text = &text[full_start..full_end];

                // Skip ALL-CAPS headings that happen to end with LLC
                // but do allow mixed-case company names
                if full_text.len() < 4 {
                    continue;
                }

                self.maybe_add_entity(
                    full_text,
                    full_start,
                    full_end,
                    page,
                    PiiCategory::CompanyName,
                    0.90,
                    &mut entities,
                    &mut matched_ranges,
                );
            }
        }

        // Pass 0b: Company names from percentage distributions
        for cap in self.company_percentage_re.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                let candidate = m.as_str().trim();
                // Must contain a company suffix
                let has_suffix = candidate.split_whitespace()
                    .any(|w| self.company_suffixes.contains(w));
                if has_suffix {
                    self.maybe_add_entity(
                        candidate,
                        m.start(),
                        m.start() + candidate.len(),
                        page,
                        PiiCategory::CompanyName,
                        0.90,
                        &mut entities,
                        &mut matched_ranges,
                    );
                }
            }
        }

        // Pass 0c: Company names from entity descriptions
        for cap in self.company_entity_re.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                let candidate = m.as_str();
                // Skip legal boilerplate like "Restated Limited Liability"
                let lower = candidate.to_lowercase();
                if lower.contains("restated") || lower.contains("amended")
                    || lower.contains("liability") || lower.contains("agreement") {
                    continue;
                }
                self.maybe_add_entity(
                    candidate,
                    m.start(),
                    m.end(),
                    page,
                    PiiCategory::CompanyName,
                    0.88,
                    &mut entities,
                    &mut matched_ranges,
                );
            }
        }

        // === Person name detection ===

        // Pass 1: High-confidence — "Name, Title" patterns
        for cap in self.name_title_re.captures_iter(text) {
            if let Some(name_match) = cap.get(1) {
                self.maybe_add_name(
                    name_match.as_str(),
                    name_match.start(),
                    name_match.end(),
                    page,
                    0.92,
                    &mut entities,
                    &mut matched_ranges,
                );
            }
        }

        // Pass 2: High-confidence — "Name – XX%" distribution patterns
        for cap in self.name_percentage_re.captures_iter(text) {
            if let Some(name_match) = cap.get(1) {
                self.maybe_add_name(
                    name_match.as_str(),
                    name_match.start(),
                    name_match.end(),
                    page,
                    0.90,
                    &mut entities,
                    &mut matched_ranges,
                );
            }
        }

        // Pass 2b: Brazilian — "representada por [sócio] Firstname Lastname"
        for cap in self.br_representative_re.captures_iter(text) {
            if let Some(name_match) = cap.get(1) {
                self.maybe_add_name(
                    name_match.as_str(),
                    name_match.start(),
                    name_match.end(),
                    page,
                    0.92,
                    &mut entities,
                    &mut matched_ranges,
                );
            }
        }

        // Pass 2c: Brazilian addresses — "Rua Rishin Matsuda, 562, Vila Santa Catarina"
        for cap in self.br_address_re.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                self.maybe_add_entity(
                    m.as_str(),
                    m.start(),
                    m.end(),
                    page,
                    PiiCategory::Address,
                    0.88,
                    &mut entities,
                    &mut matched_ranges,
                );
            }
        }

        // Pass 2d: Slovenian roles and representation ("ki ga zastopa
        // direktor Janez Novak", "tožnica Ana Kralj").
        for cap in self.si_representative_re.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                self.maybe_add_name(m.as_str(), m.start(), m.end(), page, 0.9, &mut entities, &mut matched_ranges);
            }
        }

        // Pass 2e: Slovenian honorifics; a surname on its own is enough.
        for cap in self.si_honorific_re.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                if self.stop_words.contains(m.as_str()) {
                    continue;
                }
                if m.as_str().contains(' ') {
                    self.maybe_add_name(m.as_str(), m.start(), m.end(), page, 0.88, &mut entities, &mut matched_ranges);
                } else {
                    self.maybe_add_entity(m.as_str(), m.start(), m.end(), page, PiiCategory::PersonName, 0.8, &mut entities, &mut matched_ranges);
                }
            }
        }

        // Pass 3: Medium-confidence — general capitalized sequences on same line
        for cap in self.cap_sequence_re.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                // "Kupec Janez Novak" → "Janez Novak"
                let (candidate, cand_start) = self.trim_si_roles(m.as_str().trim(), m.start());

                // Must not span newlines
                if candidate.contains('\n') || candidate.contains('\r') {
                    continue;
                }

                // Skip if already matched
                let cand_end = cand_start + candidate.len();
                let overlaps = matched_ranges.iter().any(|&(rs, re)| {
                    cand_start < re && cand_end > rs
                });
                if overlaps || candidate.is_empty() {
                    continue;
                }

                // Check if this looks like a company name (has indicator words)
                let words: Vec<&str> = candidate.split_whitespace().collect();
                let has_company_indicator = words.iter().any(|w| self.company_indicators.contains(w));
                let has_company_suffix = words.iter().any(|w| self.company_suffixes.contains(w));

                if has_company_indicator || has_company_suffix {
                    // Classify as company name
                    self.maybe_add_entity(
                        candidate,
                        cand_start,
                        cand_end,
                        page,
                        PiiCategory::CompanyName,
                        0.80,
                        &mut entities,
                        &mut matched_ranges,
                    );
                } else if self.looks_like_name(candidate, text, cand_start) {
                    self.maybe_add_name(
                        candidate,
                        cand_start,
                        cand_end,
                        page,
                        0.75,
                        &mut entities,
                        &mut matched_ranges,
                    );
                }
            }
        }

        entities
    }

    /// Drops leading Slovenian role nouns ("Kupec", "Družba", "Tožnica")
    /// from a capitalised sequence; returns the rest and its start offset.
    fn trim_si_roles<'a>(&self, text: &'a str, start: usize) -> (&'a str, usize) {
        let mut rest = text;
        let mut off = start;
        loop {
            let Some(word) = rest.split_whitespace().next() else { break };
            if !self.si_leading_roles.contains(word) {
                break;
            }
            let after = &rest[word.len()..];
            let trimmed = after.trim_start();
            off += rest.len() - trimmed.len();
            rest = trimmed;
        }
        (rest, off)
    }

    fn maybe_add_entity(
        &self,
        text: &str,
        start: usize,
        end: usize,
        page: u32,
        category: PiiCategory,
        confidence: f64,
        entities: &mut Vec<PiiEntity>,
        matched_ranges: &mut Vec<(usize, usize)>,
    ) {
        if text.contains('\n') || text.contains('\r') {
            return;
        }

        // Skip legal boilerplate that looks like company names
        let lower = text.to_lowercase();
        if lower.contains("restated") || lower.contains("amended")
            || lower.contains("agreement") || lower.starts_with("liability") {
            return;
        }

        let overlaps = matched_ranges.iter().any(|&(rs, re)| {
            start < re && end > rs
        });
        if overlaps {
            return;
        }

        matched_ranges.push((start, end));

        entities.push(PiiEntity {
            id: Uuid::new_v4().to_string(),
            text: text.to_string(),
            start,
            end,
            page,
            category: category.clone(),
            layer: "heuristic".to_string(),
            confidence,
            replacement: category.replacement_label().to_string(),
        });
    }

    fn maybe_add_name(
        &self,
        text: &str,
        start: usize,
        end: usize,
        page: u32,
        confidence: f64,
        entities: &mut Vec<PiiEntity>,
        matched_ranges: &mut Vec<(usize, usize)>,
    ) {
        // No newlines in a name
        if text.contains('\n') || text.contains('\r') {
            return;
        }

        // Check overlap with existing
        let overlaps = matched_ranges.iter().any(|&(rs, re)| {
            start < re && end > rs
        });
        if overlaps {
            return;
        }

        // Filter out stop phrases
        if self.is_stop_phrase(text) {
            return;
        }

        // Skip if it looks like a company name (has a company suffix)
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.iter().any(|w| self.company_suffixes.contains(w)) {
            return;
        }

        // Must have at least 2 "real" name parts (ignoring connectors)
        let name_parts: Vec<&str> = text.split_whitespace()
            .filter(|w| {
                let lower = w.to_lowercase();
                !matches!(lower.as_str(), "de" | "da" | "do" | "dos" | "das" | "van" | "von" | "del" | "di" | "el" | "la" | "le")
            })
            .collect();

        if name_parts.len() < 2 {
            return;
        }

        // Each name part must look like a proper name word
        for part in &name_parts {
            if part.len() < 2 {
                return;
            }
            let mut chars = part.chars();
            if let Some(first) = chars.next() {
                if !first.is_uppercase() {
                    return;
                }
            }
        }

        matched_ranges.push((start, end));

        entities.push(PiiEntity {
            id: Uuid::new_v4().to_string(),
            text: text.to_string(),
            start,
            end,
            page,
            category: PiiCategory::PersonName,
            layer: "heuristic".to_string(),
            confidence,
            replacement: PiiCategory::PersonName.replacement_label().to_string(),
        });
    }

    fn is_stop_phrase(&self, text: &str) -> bool {
        // Direct match
        if self.stop_phrases.contains(text) {
            return true;
        }

        // Check if ALL words are stop words
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.iter().all(|w| self.stop_words.contains(w)) {
            return true;
        }

        // Common multi-word legal phrases (case-insensitive)
        let lower = text.to_lowercase();
        let legal_fragments = [
            "limited liability", "company agreement", "amended and",
            "closing consideration", "earn out", "net proceeds",
            "transaction cost", "general release", "tax treatment",
            "capital contribution", "side agreement", "witness whereof",
            "authorized representative",
            "amendment no", "full satisfaction", "file number",
            "record number", "security number", "intake form",
            // Portuguese
            "objeto do contrato", "prazo do contrato", "cadastro nacional",
            "pessoas jurídicas", "prestação de serviços", "contrato de",
            "gestão personalizada", "cidade de são paulo", "estado de são paulo",
        ];
        for phrase in &legal_fragments {
            if lower.contains(phrase) {
                return true;
            }
        }

        false
    }

    fn looks_like_name(&self, candidate: &str, full_text: &str, pos: usize) -> bool {
        let words: Vec<&str> = candidate.split_whitespace().collect();

        // If any word is a company suffix, it's not a person name
        if words.iter().any(|w| self.company_suffixes.contains(w)) {
            return false;
        }

        // Filter to "real" name parts (skip connectors like de/da/von)
        let name_parts: Vec<&str> = words.iter()
            .filter(|w| {
                let lower = w.to_lowercase();
                !matches!(lower.as_str(), "de" | "da" | "do" | "dos" | "das" | "van" | "von" | "del" | "di" | "el" | "la" | "le")
            })
            .copied()
            .collect();

        if name_parts.len() < 2 {
            return false;
        }

        // Each name part must be Title Case and 2+ chars
        for part in &name_parts {
            if part.len() < 2 {
                return false;
            }
            let mut chars = part.chars();
            if let Some(first) = chars.next() {
                if !first.is_uppercase() {
                    return false;
                }
                // Rest should be lowercase (allow accented, hyphens, apostrophes)
                if !chars.all(|c| c.is_lowercase() || c == '-' || c == '\'') {
                    return false;
                }
            }
        }

        // If any word is a stop word, require strong context
        let has_stop_word = name_parts.iter().any(|w| self.stop_words.contains(w));

        if has_stop_word {
            // Require positive context
            return self.has_name_context(full_text, pos, candidate.len());
        }

        // No stop words — likely a real name. Still check it's not a stop phrase.
        !self.is_stop_phrase(candidate)
    }

    fn has_name_context(&self, full_text: &str, pos: usize, len: usize) -> bool {
        let before_start = pos.saturating_sub(80);
        let before = &full_text[before_start..pos];
        let after_end = (pos + len + 80).min(full_text.len());
        let after = &full_text[pos + len..after_end];

        let positive_signals = [
            "Member", "Shareholder", "Manager", "Director", "Officer",
            "by:", "By:", "Signed by", "signed by", "DocuSigned",
            "Name:", "name:", "between", "among", "party", "Party",
            "executed", "Executed", "undersigned", "behalf",
            "Signature", "signature", "witness", "Witness",
            // Portuguese
            "representad", "sócio", "sócia", "diretor", "diretora",
            "administrador", "procurador", "assinatura", "testemunha",
            "entre", "partes", "contratante", "contratad",
            // Slovenian
            "zastop", "direktor", "prokurist", "pooblašč", "podpis", "Podpis",
            "priča", "stranka", "Stranka", "stranki", "tožni", "Tožni", "tožen",
            "Tožen", "upni", "dolžni", "kupec", "Kupec", "prodajal", "Prodajal",
            "najemni", "Najemni", "najemodajal", "delavec", "delodajal", "EMŠO",
            "rojen", "stanujoč", "s stalnim prebivališčem", "Ime in priimek",
            "ime in priimek", "dedič", "zapustni",
        ];

        positive_signals.iter().any(|kw| {
            before.contains(kw) || after.contains(kw)
        })
    }
}
