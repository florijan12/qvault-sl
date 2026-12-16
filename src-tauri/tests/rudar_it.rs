//! Opt-in end-to-end test of the Slovenian Layer 3 detector: the app's own
//! `QvacService` imports the Rudar files, starts the bundled sidecar, loads
//! the ONNX model through `@qvac/onnx` and scans the Slovenian eval fixtures
//! with `app_lib::rudar::scan`.
//!
//!   npm run sidecar:build
//!   QVAC_SIDECAR_IT=1 QVAULT_RUDAR_DIR=/path/with/rudar_sl_pii.onnx,tokenizer.json,rudar_schema.json \
//!     cargo test --test rudar_it -- --nocapture

use std::path::PathBuf;
use std::sync::Arc;

use app_lib::qvac::SidecarPaths;
use app_lib::qvac::QvacService;

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn sidecar() -> SidecarPaths {
    let triple = format!("{}-unknown-linux-gnu", std::env::consts::ARCH);
    let program = std::env::var_os("QVAC_SIDECAR_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest().join("binaries").join(format!("qvac-sidecar-{}", triple)));
    let worker = manifest().join("resources").join("qvac-worker").join("worker.js");
    SidecarPaths::checked(program.clone(), worker.clone())
        .unwrap_or_else(|| panic!("sidecar not built: {:?} / {:?} (run `npm run sidecar:build`)", program, worker))
}

fn b2c(t: &str, b: usize) -> usize {
    t[..b].chars().count()
}

#[test]
fn rudar_end_to_end_on_slovenian_fixtures() {
    if std::env::var("QVAC_SIDECAR_IT").map(|v| v != "1").unwrap_or(true) {
        eprintln!("skipping: set QVAC_SIDECAR_IT=1 and QVAULT_RUDAR_DIR to run");
        return;
    }
    let dir = PathBuf::from(std::env::var("QVAULT_RUDAR_DIR").expect("QVAULT_RUDAR_DIR"));
    let app_data = std::env::temp_dir().join(format!("qvault-rudar-it-{}", std::process::id()));
    std::fs::create_dir_all(&app_data).unwrap();
    let svc = Arc::new(QvacService::new(&app_data, None, Some(sidecar())));
    let files: Vec<PathBuf> = ["rudar_sl_pii.onnx", "tokenizer.json", "rudar_schema.json"].iter().map(|f| dir.join(f)).collect();
    let summary = svc.import_paths(&files).expect("import");
    eprintln!("import: {:?}", summary);
    assert!(svc.rudar_installed(), "Rudar not installed after import");

    let t = std::time::Instant::now();
    let session = svc.prepare_rudar().expect("prepare Rudar");
    eprintln!("prepared (load) in {:?}", t.elapsed());

    let fx_dir = manifest().join("../eval/fixtures");
    let mut labels = 0usize;
    let mut found = 0usize;
    let mut preds = 0usize;
    let mut fps = 0usize;
    let mut secs = 0f64;
    let mut misses = Vec::new();
    let mut extra = Vec::new();
    let mut names: Vec<_> = std::fs::read_dir(&fx_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().unwrap().to_string_lossy().contains("sl_") && p.extension().map(|x| x == "json").unwrap_or(false))
        .collect();
    names.sort();
    assert_eq!(names.len(), 5, "five Slovenian fixtures");
    for p in &names {
        let fx: serde_json::Value = serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap();
        for page in fx["pages"].as_array().unwrap() {
            let text = page["text"].as_str().unwrap();
            let t = std::time::Instant::now();
            let rep = app_lib::rudar::scan(&session, session.assets(), text, 0, &[]).expect("scan");
            if std::env::var("RUDAR_DEBUG").is_ok() {
                for sp in app_lib::rudar::page_spans(&session, session.assets(), text).unwrap() {
                    eprintln!("RAW {} {:?}", sp.tag, &text[sp.start..sp.end]);
                }
            }
            secs += t.elapsed().as_secs_f64();
            let spans: Vec<(usize, usize, bool, String)> = page["spans"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| {
                    (
                        s["start"].as_u64().unwrap() as usize,
                        s["end"].as_u64().unwrap() as usize,
                        s["optional"].as_bool().unwrap_or(false),
                        s["text"].as_str().unwrap().to_string(),
                    )
                })
                .collect();
            for (s, e, opt, txt) in &spans {
                if *opt {
                    continue;
                }
                labels += 1;
                if rep.entities.iter().any(|x| x.start < *e && *s < x.end) {
                    found += 1;
                } else {
                    misses.push(txt.clone());
                }
            }
            for x in &rep.entities {
                preds += 1;
                if !spans.iter().any(|(s, e, _, _)| x.start < *e && *s < x.end) {
                    fps += 1;
                    extra.push(format!("{:?} {:?}", x.category, x.text));
                }
                let _ = b2c(text, x.start);
            }
        }
    }
    let r = found as f64 / labels as f64;
    let pr = 1.0 - fps as f64 / preds.max(1) as f64;
    eprintln!(
        "Rudar end-to-end (Layer 3 alone, after Qvault filters): recall {:.1}% ({}/{}), precision {:.1}% ({} of {} not labelled), {:.1}s",
        r * 100.0,
        found,
        labels,
        pr * 100.0,
        fps,
        preds,
        secs
    );
    eprintln!("missed: {:?}", misses);
    eprintln!("unlabelled: {:?}", extra);
    assert!(r > 0.85, "recall {:.3}", r);
    assert!(pr > 0.85, "precision {:.3}", pr);
    let _ = std::fs::remove_dir_all(&app_data);
}
