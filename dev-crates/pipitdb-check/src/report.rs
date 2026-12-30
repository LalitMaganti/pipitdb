//! Aggregates run results into `scorecard.json`, `report.md`, and deduplicated
//! minimal repros under `findings/`.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use serde::Serialize;

use crate::runner::CaseResult;
use crate::schema::Bucket;

/// Machine-readable summary written to `scorecard.json`.
#[derive(Clone, Debug, Serialize)]
pub struct Scorecard {
    /// Total cases evaluated.
    pub total: usize,
    /// Aggregate counts per bucket.
    pub totals: BTreeMap<String, usize>,
    /// Per-corpus counts per bucket.
    pub corpora: BTreeMap<String, BTreeMap<String, usize>>,
}

#[derive(Serialize)]
struct FindingMeta<'a> {
    id: &'a str,
    corpus: &'a str,
    bucket: &'a str,
    group_key: &'a str,
    tables: &'a BTreeMap<String, String>,
    detail: &'a str,
}

/// Builds a [`Scorecard`] from evaluated case results.
pub fn build_scorecard(results: &[CaseResult]) -> Scorecard {
    let mut totals: BTreeMap<String, usize> = BTreeMap::new();
    let mut corpora: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();

    for res in results {
        let label = res.bucket.label().to_string();
        *totals.entry(label.clone()).or_insert(0) += 1;
        *corpora.entry(res.case.corpus.clone()).or_default().entry(label).or_insert(0) += 1;
    }

    Scorecard { total: results.len(), totals, corpora }
}

/// Writes `scorecard.json`, `report.md`, and deduplicated `findings/` into
/// `out_dir`.
pub fn write_outputs(out_dir: &Path, results: &[CaseResult]) -> io::Result<Scorecard> {
    fs::create_dir_all(out_dir)?;
    let scorecard = build_scorecard(results);

    let scorecard_json = serde_json::to_string_pretty(&scorecard)
        .map_err(|err| io::Error::other(format!("serialize scorecard: {err}")))?;
    fs::write(out_dir.join("scorecard.json"), scorecard_json + "\n")?;

    let findings_dir = out_dir.join("findings");
    let mut written_findings = Vec::new();
    let mut seen_groups = HashSet::new();

    for res in results {
        if !matches!(
            res.bucket,
            Bucket::Panic | Bucket::WrongResult | Bucket::ParquetMismatch | Bucket::Timeout
        ) {
            continue;
        }
        let dedup_key = (res.bucket, res.group_key.clone());
        if !seen_groups.insert(dedup_key) {
            continue;
        }
        let dir_name = format!(
            "{}-{:016x}",
            res.bucket.label(),
            fnv1a_str(&format!("{}:{}", res.bucket.label(), res.group_key))
        );
        let dir = findings_dir.join(&dir_name);
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("repro.sql"), format!("{}\n", res.case.query))?;
        let meta = FindingMeta {
            id: &res.case.id,
            corpus: &res.case.corpus,
            bucket: res.bucket.label(),
            group_key: &res.group_key,
            tables: &res.case.tables,
            detail: &res.detail,
        };
        let meta_json = serde_json::to_string_pretty(&meta)
            .map_err(|err| io::Error::other(format!("serialize finding meta: {err}")))?;
        fs::write(dir.join("meta.json"), meta_json + "\n")?;
        written_findings.push((dir_name, res));
    }

    let report = render_markdown(&scorecard, results, &written_findings);
    fs::write(out_dir.join("report.md"), report)?;
    Ok(scorecard)
}

fn render_markdown(
    scorecard: &Scorecard,
    results: &[CaseResult],
    findings: &[(String, &CaseResult)],
) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# pipitdb-check Report\n");
    let _ = writeln!(md, "Total cases: **{}**\n", scorecard.total);

    let _ = writeln!(md, "## Scorecard\n");
    let _ = writeln!(
        md,
        "| Corpus | Total | Pass | Panic | Wrong | Parquet | Syntax/Lex | Bind/Type | Unsupported | Other |"
    );
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    for (corpus, counts) in &scorecard.corpora {
        let total: usize = counts.values().sum();
        let get = |b: Bucket| counts.get(b.label()).copied().unwrap_or(0);
        let pass = get(Bucket::Pass);
        let panic = get(Bucket::Panic);
        let wrong = get(Bucket::WrongResult);
        let parquet = get(Bucket::ParquetErr) + get(Bucket::ParquetMismatch);
        let syntax = get(Bucket::LexErr) + get(Bucket::SyntaxErr);
        let bind = get(Bucket::BindErr) + get(Bucket::TypeErr);
        let unsupported = get(Bucket::UnsupportedErr);
        let other =
            total.saturating_sub(pass + panic + wrong + parquet + syntax + bind + unsupported);
        let _ = writeln!(
            md,
            "| {corpus} | {total} | {pass} | {panic} | {wrong} | {parquet} | {syntax} | {bind} | {unsupported} | {other} |"
        );
    }

    if !findings.is_empty() {
        let _ = writeln!(md, "\n## Unique Findings ({})\n", findings.len());
        for (dir_name, res) in findings.iter().take(50) {
            let _ = writeln!(
                md,
                "- **{}** `{}` (`findings/{dir_name}/repro.sql`): {}",
                res.bucket.label(),
                res.case.id,
                first_line(&res.detail)
            );
        }
    }

    write_top_gaps(&mut md, "Top Syntax / Lex Gaps", results, &[Bucket::SyntaxErr, Bucket::LexErr]);
    write_top_gaps(&mut md, "Top Bind / Type Gaps", results, &[Bucket::BindErr, Bucket::TypeErr]);
    write_top_gaps(&mut md, "Top Unsupported Gaps", results, &[Bucket::UnsupportedErr]);
    write_top_gaps(
        &mut md,
        "Top Parquet Gaps",
        results,
        &[Bucket::ParquetErr, Bucket::ParquetMismatch],
    );

    md
}

fn write_top_gaps(md: &mut String, title: &str, results: &[CaseResult], buckets: &[Bucket]) {
    let mut counts: BTreeMap<&str, (usize, &str)> = BTreeMap::new();
    for res in results {
        if buckets.contains(&res.bucket) {
            counts
                .entry(res.group_key.as_str())
                .and_modify(|(n, _)| *n += 1)
                .or_insert((1, res.case.id.as_str()));
        }
    }
    if counts.is_empty() {
        return;
    }
    let mut ranked: Vec<(&str, usize, &str)> =
        counts.into_iter().map(|(k, (n, sample))| (k, n, sample)).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    let _ = writeln!(md, "\n## {title}\n");
    let _ = writeln!(md, "| Count | Key | Example |");
    let _ = writeln!(md, "|---:|---|---|");
    for (key, count, sample) in ranked.into_iter().take(15) {
        let _ = writeln!(md, "| {count} | `{key}` | `{sample}` |");
    }
}

fn first_line(text: &str) -> &str {
    text.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim()
}

fn fnv1a_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}
