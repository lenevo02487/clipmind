//! clipmind-core: ClipMind's hot paths in Rust.
//!
//! JSON in (stdin, or a file path argument) -> JSON out (stdout).
//! Ops: "score" | "pipeline" | "captions" | "energy" | "sanitize_hook".
//! The Python CLI calls this binary when present and falls back to the
//! identical Python implementation when it is absent (parity-tested).

mod tables;

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::Read;
use tables::*;

// ------------------------------------------------------------------ types
#[derive(Deserialize, Clone, Debug)]
struct Segment {
    start: f64,
    end: f64,
    text: String,
}

#[derive(Deserialize, Clone, Debug)]
struct Word {
    text: String,
    start: f64,
    end: f64,
}

#[derive(Deserialize, Default)]
struct Input {
    #[serde(default = "default_op")]
    op: String,
    #[serde(default)]
    segments: Vec<Segment>,
    #[serde(default)]
    energy: Option<Vec<f64>>,
    #[serde(default)]
    wav_path: Option<String>,
    #[serde(default)]
    hop: Option<f64>,
    #[serde(default)]
    top_n: Option<usize>,
    #[serde(default)]
    min_dur: Option<f64>,
    #[serde(default)]
    max_dur: Option<f64>,
    #[serde(default)]
    words: Vec<Word>,
    #[serde(default)]
    caption_style: Option<String>,
    #[serde(default)]
    caption_dir: Option<String>,
    #[serde(default)]
    width: Option<i64>,
    #[serde(default)]
    height: Option<i64>,
    #[serde(default)]
    clip_start: Option<f64>,
    #[serde(default)]
    hook: Option<String>,
    #[serde(default)]
    font: Option<String>,
    #[serde(default)]
    per_line: Option<usize>,
    #[serde(default)]
    jobs: Vec<CaptionJob>,
}

#[derive(Deserialize, Default)]
struct CaptionJob {
    #[serde(default)]
    words: Vec<Word>,
    #[serde(default)]
    clip_start: Option<f64>,
    #[serde(default)]
    width: Option<i64>,
    #[serde(default)]
    height: Option<i64>,
    #[serde(default)]
    font: Option<String>,
    #[serde(default)]
    per_line: Option<usize>,
    #[serde(default)]
    caption_style: Option<String>,
}

fn default_op() -> String {
    "pipeline".to_string()
}

#[derive(Serialize, Clone, Debug)]
struct ClipOut {
    start: f64,
    end: f64,
    score: f64,
    headline: String,
    reasons: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    caption_path: Option<String>,
}

#[derive(Serialize, Default)]
struct Output {
    ok: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    clips: Vec<ClipOut>,
    #[serde(skip_serializing_if = "Option::is_none")]
    energy: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ass: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    ass_list: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hook: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

// ------------------------------------------------------------- text utils
/// Python brain._clean: strip [^\wऀ-ॿ]+ then lower-case.
fn clean(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric() || *c == '_' || ('\u{900}'..='\u{97f}').contains(c))
        .collect::<String>()
        .to_lowercase()
}

fn tokens(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(clean)
        .filter(|t| !t.is_empty())
        .collect()
}

fn in_set(set: &[&str], tok: &str) -> bool {
    // Sets are sorted (generated); binary search.
    set.binary_search(&tok).is_ok()
}

/// Python _NUMBER_RE: \d+(?:[.,]\d+)?\s*(?:%|percent|crore|lakh|million|
/// billion|hazaar|hazar)?  (case-insensitive). Returns match count.
fn count_numbers(text: &str) -> usize {
    let chars: Vec<char> = text.chars().collect();
    let suffixes = [
        "%", "percent", "crore", "lakh", "million", "billion", "hazaar", "hazar",
    ];
    let mut count = 0;
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        count += 1;
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
        if i + 1 < chars.len()
            && (chars[i] == '.' || chars[i] == ',')
            && chars[i + 1].is_ascii_digit()
        {
            i += 1;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
        }
        // Optional \s* + suffix; only consumed when a suffix matches.
        let mut j = i;
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
        let rest: String = chars[j..].iter().collect::<String>().to_lowercase();
        for suf in suffixes {
            if rest.starts_with(suf) {
                j += suf.chars().count();
                i = j;
                break;
            }
        }
    }
    count
}

/// Python _SENT_END: [.!?…।]\s*$
fn sent_end(text: &str) -> bool {
    let t = text.trim_end();
    matches!(t.chars().last(), Some('.' | '!' | '?' | '…' | '।'))
}

// ------------------------------------------------------------------ brain
fn energy_stats(energy: &[f64], start: f64, end: f64) -> (f64, f64, f64) {
    if energy.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let i0 = (start as i64).max(0) as usize;
    let i1 = energy
        .len()
        .min((i0 + 1).max(end.ceil() as i64 as usize));
    let seg = if i0 < i1 { &energy[i0..i1] } else { &[0.0] };
    let mean = seg.iter().sum::<f64>() / seg.len() as f64;
    let var = seg.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / seg.len() as f64;
    let peak = seg.iter().cloned().fold(f64::MIN, f64::max);
    (mean, peak, var.sqrt())
}

/// Per-segment signal counts, computed once. Window scoring then uses
/// prefix sums instead of re-joining/re-tokenizing text per window —
/// same integer counts, same float formula, identical scores.
struct SegInfo {
    tok_count: usize,
    charged: usize,
    hook_hits: usize,
    questions: usize,
    exclaims: usize,
    numbers: usize,
    headline_rank: f64,
}

fn seg_info(seg: &Segment) -> SegInfo {
    let toks = tokens(&seg.text);
    let hook_hits = toks.iter().filter(|t| in_set(BRAIN_HOOK_WORDS, t)).count();
    let emotion = toks
        .iter()
        .filter(|t| in_set(BRAIN_EMOTION_WORDS, t))
        .count();
    let charged = toks
        .iter()
        .filter(|t| in_set(BRAIN_HOOK_WORDS, t) || in_set(BRAIN_EMOTION_WORDS, t))
        .count();
    let numbers = count_numbers(&seg.text);
    SegInfo {
        tok_count: toks.len(),
        charged,
        hook_hits,
        questions: seg.text.matches('?').count(),
        exclaims: seg.text.matches('!').count(),
        numbers,
        headline_rank: hook_hits as f64 * 2.0
            + if seg.text.contains('?') { 1.5 } else { 0.0 }
            + if numbers > 0 { 1.0 } else { 0.0 }
            + emotion as f64,
    }
}

/// Raw reason signals; formatted only for picked clips.
#[derive(Clone, Copy, Default)]
struct ReasonData {
    hook_hits: usize,
    opening_question: bool,
    charged: usize,
    questions: usize,
    numbers: usize,
    energy_peak: bool,
    complete: bool,
}

fn format_reasons(r: &ReasonData) -> Vec<String> {
    let mut reasons = Vec::new();
    if r.hook_hits > 0 {
        reasons.push(format!(
            "{} hook word{} in opening",
            r.hook_hits,
            if r.hook_hits > 1 { "s" } else { "" }
        ));
    }
    if r.opening_question {
        reasons.push("opens with a question".to_string());
    }
    if r.charged >= 3 {
        reasons.push(format!("{} charged words", r.charged));
    }
    if r.questions >= 2 {
        reasons.push(format!("{} questions", r.questions));
    }
    if r.numbers > 0 {
        reasons.push(format!(
            "{} number/stat mention{}",
            r.numbers,
            if r.numbers > 1 { "s" } else { "" }
        ));
    }
    if r.energy_peak {
        reasons.push("audio energy peak".to_string());
    }
    if r.complete {
        reasons.push("complete thought".to_string());
    }
    reasons
}

/// Prefix sums over SegInfo counts for O(1) window aggregates.
struct Brain {
    infos: Vec<SegInfo>,
    // prefix[k] = sum of infos[..k] for each count field
    p_tok: Vec<usize>,
    p_charged: Vec<usize>,
    p_q: Vec<usize>,
    p_bang: Vec<usize>,
    p_num: Vec<usize>,
}

impl Brain {
    fn new(segs: &[Segment]) -> Brain {
        let infos: Vec<SegInfo> = segs.iter().map(seg_info).collect();
        let prefix = |f: fn(&SegInfo) -> usize| {
            let mut p = vec![0usize; infos.len() + 1];
            for (i, info) in infos.iter().enumerate() {
                p[i + 1] = p[i] + f(info);
            }
            p
        };
        Brain {
            p_tok: prefix(|i| i.tok_count),
            p_charged: prefix(|i| i.charged),
            p_q: prefix(|i| i.questions),
            p_bang: prefix(|i| i.exclaims),
            p_num: prefix(|i| i.numbers),
            infos,
        }
    }

    /// Score window segs[lo..=hi] — mirrors brain.py _score_window.
    fn score(&self, segs: &[Segment], lo: usize, hi: usize, energy: &[f64]) -> (f64, ReasonData) {
        let start = segs[lo].start;
        let end = segs[hi].end;
        let dur = (end - start).max(1.0);
        let mut r = ReasonData::default();

        // 1. Hook: opening ~3 seconds (segments starting before start+3).
        let mut open_hi = lo;
        while open_hi <= hi && segs[open_hi].start < start + 3.0 {
            open_hi += 1;
        }
        let open_end = if open_hi == lo { lo + 1 } else { open_hi };
        r.hook_hits = self.infos[lo..open_end].iter().map(|i| i.hook_hits).sum();
        r.opening_question = self.p_q[open_end] > self.p_q[lo];
        let opening_bang = self.p_bang[open_end] > self.p_bang[lo];
        let opening_number = self.p_num[open_end] > self.p_num[lo];
        let hook = (r.hook_hits as f64 * 0.40
            + if r.opening_question { 0.35 } else { 0.0 }
            + if opening_bang { 0.25 } else { 0.0 }
            + if opening_number { 0.20 } else { 0.0 })
        .min(1.0);

        // 2. Charged-word density.
        r.charged = self.p_charged[hi + 1] - self.p_charged[lo];
        let density = (r.charged as f64 / dur * 2.2).min(1.0);

        // 3. Questions / exclamations / numbers.
        r.questions = self.p_q[hi + 1] - self.p_q[lo];
        r.numbers = self.p_num[hi + 1] - self.p_num[lo];
        let exclaims = self.p_bang[hi + 1] - self.p_bang[lo];
        let punct = (r.questions as f64 * 0.30
            + exclaims as f64 * 0.20
            + r.numbers as f64 * 0.15)
            .min(1.0);

        // 4. Audio energy.
        let (mean_e, peak_e, sd_e) = energy_stats(energy, start, end);
        let energy_score = if !energy.is_empty() {
            (mean_e * 0.45 + peak_e * 0.35 + sd_e * 1.2).min(1.0)
        } else {
            0.45
        };
        r.energy_peak = !energy.is_empty() && peak_e > 0.85;

        // 5. Pacing.
        let tok_count = self.p_tok[hi + 1] - self.p_tok[lo];
        let wps = tok_count as f64 / dur;
        let pacing = (1.0 - (wps - 2.7).abs() / 2.0).max(0.0);

        // 6. Completeness.
        r.complete = sent_end(segs[hi].text.trim());
        let complete = if r.complete { 1.0 } else { 0.45 };

        // 7. Duration fit.
        let dur_fit = if (20.0..=45.0).contains(&dur) {
            1.0
        } else if dur < 20.0 {
            0.6 + 0.4 * (dur / 20.0)
        } else {
            (1.0 - (dur - 45.0) / 60.0).max(0.4)
        };

        let total = hook * 0.28
            + density * 0.14
            + punct * 0.10
            + energy_score * 0.20
            + pacing * 0.10
            + complete * 0.10
            + dur_fit * 0.08;
        ((total * 1000.0).round() / 10.0, r)
    }

    fn headline(&self, segs: &[Segment], lo: usize, hi: usize, max_words: usize) -> String {
        let mut best_i = lo;
        let mut best_rank = -1.0f64;
        for i in lo..=(hi.min(lo + 3)) {
            if self.infos[i].headline_rank > best_rank {
                best_i = i;
                best_rank = self.infos[i].headline_rank;
            }
        }
        let mut words: Vec<&str> = segs[best_i]
            .text
            .trim()
            .split_whitespace()
            .take(max_words)
            .collect();
        if words.len() < 3 {
            let rest: Vec<&str> = segs[best_i..=hi]
                .iter()
                .flat_map(|s| s.text.split_whitespace())
                .collect();
            if rest.len() > words.len() {
                words = rest.into_iter().take(max_words).collect();
            }
        }
        let joined = words.join(" ");
        let trimmed = joined.trim_matches(|c| " .!?।".contains(c));
        trimmed.chars().take(60).collect::<String>().to_uppercase()
    }
}

#[derive(Clone)]
struct Candidate {
    start: f64,
    end: f64,
    score: f64,
    lo: usize,
    hi: usize,
    reasons: ReasonData,
}

fn candidates(
    brain: &Brain,
    segments: &[Segment],
    energy: &[f64],
    min_dur: f64,
    max_dur: f64,
) -> Vec<Candidate> {
    let mut cands = Vec::new();
    for i in 0..segments.len() {
        for j in i..segments.len() {
            let dur = segments[j].end - segments[i].start;
            if dur > max_dur {
                break;
            }
            if dur >= min_dur {
                let (score, reasons) = brain.score(segments, i, j, energy);
                cands.push(Candidate {
                    start: segments[i].start,
                    end: segments[j].end,
                    score,
                    lo: i,
                    hi: j,
                    reasons,
                });
            }
        }
    }
    if cands.is_empty() && !segments.is_empty() {
        let total_end = segments[segments.len() - 1].end;
        let mut t = segments[0].start;
        while t + min_dur <= total_end + 1.0 {
            let lo = segments.iter().position(|s| s.start >= t);
            let hi = segments
                .iter()
                .rposition(|s| s.start < t + max_dur);
            if let (Some(lo), Some(hi)) = (lo, hi) {
                if lo <= hi {
                    let (score, reasons) = brain.score(segments, lo, hi, energy);
                    cands.push(Candidate {
                        start: t,
                        end: (t + max_dur).min(total_end),
                        score,
                        lo,
                        hi,
                        reasons,
                    });
                }
            }
            t += min_dur;
        }
    }
    cands
}

fn weighted_interval_scheduling(cands: Vec<Candidate>, top_n: usize) -> Vec<Candidate> {
    if cands.is_empty() || top_n == 0 {
        return Vec::new();
    }
    let mut items = cands;
    items.sort_by(|a, b| {
        a.end
            .partial_cmp(&b.end)
            .unwrap()
            .then(a.start.partial_cmp(&b.start).unwrap())
    });
    let ends: Vec<f64> = items.iter().map(|c| c.end).collect();
    let p: Vec<i64> = items
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut lo = 0usize;
            let mut hi = i;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if ends[mid] <= c.start {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo as i64 - 1
        })
        .collect();
    let n = items.len();
    let mut dp = vec![vec![0.0f64; top_n + 1]; n];
    let mut take = vec![vec![false; top_n + 1]; n];
    for i in 0..n {
        for k in 1..=top_n {
            let skip = if i > 0 { dp[i - 1][k] } else { 0.0 };
            let prev = if p[i] >= 0 {
                dp[p[i] as usize][k - 1]
            } else {
                0.0
            };
            let gain = items[i].score + prev;
            if gain > skip {
                dp[i][k] = gain;
                take[i][k] = true;
            } else {
                dp[i][k] = skip;
            }
        }
    }
    let mut picked = Vec::new();
    let mut i = n as i64 - 1;
    let mut k = top_n;
    while i >= 0 && k > 0 {
        if take[i as usize][k] {
            picked.push(items[i as usize].clone());
            i = p[i as usize];
            k -= 1;
        } else {
            i -= 1;
        }
    }
    picked.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    picked
}

fn extract_viral_clips(
    segments: &[Segment],
    audio_energy: Option<&[f64]>,
    top_n: usize,
    min_dur: f64,
    max_dur: f64,
) -> Vec<ClipOut> {
    let segs: Vec<Segment> = segments
        .iter()
        .filter(|s| !s.text.trim().is_empty() && s.end > s.start)
        .cloned()
        .collect();
    if segs.is_empty() {
        return Vec::new();
    }
    let energy: Vec<f64> = audio_energy
        .unwrap_or(&[])
        .iter()
        .map(|x| x.clamp(0.0, 1.0))
        .collect();
    let brain = Brain::new(&segs);
    let cands = candidates(&brain, &segs, &energy, min_dur, max_dur);
    weighted_interval_scheduling(cands, top_n)
        .into_iter()
        .map(|c| ClipOut {
            start: c.start,
            end: c.end,
            score: c.score,
            headline: brain.headline(&segs, c.lo, c.hi, 7),
            reasons: format_reasons(&c.reasons),
            caption_path: None,
        })
        .collect()
}

// ----------------------------------------------------------------- energy
/// RMS energy per `hop` seconds from a WAV file, normalised 0-1.
/// Mirrors transcribe.audio_energy (ffmpeg extracts mono 16k WAV first).
fn wav_energy(path: &str, hop: f64) -> Result<Vec<f64>, String> {
    let data = std::fs::read(path).map_err(|e| format!("read wav: {e}"))?;
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("not a WAV file".to_string());
    }
    let mut pos = 12usize;
    let (mut format, mut channels, mut rate, mut bits) = (1u16, 1u16, 16000u32, 16u16);
    let mut pcm: &[u8] = &[];
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &data[pos + 8..(pos + 8 + size).min(data.len())];
        match id {
            b"fmt " if body.len() >= 16 => {
                format = u16::from_le_bytes(body[0..2].try_into().unwrap());
                channels = u16::from_le_bytes(body[2..4].try_into().unwrap()).max(1);
                rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                bits = u16::from_le_bytes(body[14..16].try_into().unwrap());
            }
            b"data" => pcm = body,
            _ => {}
        }
        pos += 8 + size + (size % 2);
    }
    if pcm.is_empty() || rate == 0 {
        return Err("WAV has no audio data".to_string());
    }
    let bytes_per_sample = (bits / 8).max(1) as usize;
    let frame = bytes_per_sample * channels as usize;
    let n_frames = pcm.len() / frame;
    let mut samples: Vec<f64> = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let mut sum = 0.0;
        for ch in 0..channels as usize {
            let off = f * frame + ch * bytes_per_sample;
            let v = match (format, bits) {
                (3, 32) => f32::from_le_bytes(pcm[off..off + 4].try_into().unwrap()) as f64,
                (_, 8) => (pcm[off] as f64 - 128.0) / 128.0,
                (_, 16) => {
                    i16::from_le_bytes(pcm[off..off + 2].try_into().unwrap()) as f64 / 32768.0
                }
                (_, 24) => {
                    let v = (pcm[off] as i32)
                        | ((pcm[off + 1] as i32) << 8)
                        | ((pcm[off + 2] as i32) << 16);
                    let v = if v & 0x800000 != 0 { v - 0x1000000 } else { v };
                    v as f64 / 8388608.0
                }
                (_, 32) => {
                    i32::from_le_bytes(pcm[off..off + 4].try_into().unwrap()) as f64
                        / 2147483648.0
                }
                _ => return Err(format!("unsupported WAV format {format}/{bits}bit")),
            };
            sum += v;
        }
        samples.push(sum / channels as f64);
    }
    let per = (rate as f64 * hop) as usize;
    if per == 0 {
        return Err("hop too small".to_string());
    }
    if samples.len() < per {
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        let rms = (samples.iter().map(|x| x * x).sum::<f64>() / samples.len() as f64).sqrt();
        return Ok(vec![rms]);
    }
    let n = samples.len() / per;
    let mut rms: Vec<f64> = (0..n)
        .map(|i| {
            let seg = &samples[i * per..(i + 1) * per];
            (seg.iter().map(|x| x * x).sum::<f64>() / per as f64).sqrt()
        })
        .collect();
    let peak = rms.iter().cloned().fold(0.0f64, f64::max);
    let peak = if peak == 0.0 { 1.0 } else { peak };
    for x in rms.iter_mut() {
        *x /= peak;
    }
    Ok(rms)
}

// --------------------------------------------------------------- captions
fn ts(seconds: f64) -> String {
    let seconds = seconds.max(0.0);
    let h = (seconds / 3600.0) as i64;
    let m = ((seconds % 3600.0) / 60.0) as i64;
    let s = seconds % 60.0;
    format!("{}:{:02}:{:05.2}", h, m, s)
}

fn escape(text: &str) -> String {
    text.replace('\\', "")
        .replace('{', "(")
        .replace('}', ")")
        .trim()
        .to_string()
}

fn group_lines<'a>(words: &'a [Word], per_line: usize, max_gap: f64) -> Vec<Vec<&'a Word>> {
    let mut lines: Vec<Vec<&Word>> = Vec::new();
    let mut cur: Vec<&Word> = Vec::new();
    for w in words {
        if !cur.is_empty()
            && (cur.len() >= per_line || w.start - cur[cur.len() - 1].end > max_gap)
        {
            lines.push(std::mem::take(&mut cur));
        }
        cur.push(w);
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

fn build_ass(
    words: &[Word],
    clip_start: f64,
    width: i64,
    height: i64,
    font: Option<&str>,
    per_line: Option<usize>,
    style: &str,
) -> Result<String, String> {
    let st = STYLES
        .iter()
        .find(|s| s.name == style)
        .ok_or_else(|| {
            let mut names: Vec<&str> = STYLES.iter().map(|s| s.name).collect();
            names.sort();
            format!(
                "unknown caption style '{}'; choose from: {}",
                style,
                names.join(", ")
            )
        })?;
    let size = ((height as f64 * st.size_frac) as i64).max(30);
    let margin_v = (height as f64 * st.margin_v_frac) as i64;
    let mut out: Vec<String> = vec![format!(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: {}\nPlayResY: {}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Clip,{},{},{},{},{},{},{},{},0,0,100,100,0,0,{},{},{},{},60,60,{},1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        width,
        height,
        font.unwrap_or(st.font),
        size,
        st.primary,
        st.highlight,
        st.outline_colour,
        st.back_colour,
        st.bold,
        st.italic,
        st.border_style,
        st.outline,
        st.shadow,
        st.alignment,
        margin_v
    )];
    let hl = format!(
        "{{\\c&H{}&\\fscx{}\\fscy{}}}",
        &st.highlight[st.highlight.len() - 6..],
        st.highlight_scale,
        st.highlight_scale
    );
    let reset = format!(
        "{{\\c&H{}&\\fscx100\\fscy100}}",
        &st.primary[st.primary.len() - 6..]
    );
    for line in group_lines(words, per_line.unwrap_or(st.per_line), 0.8) {
        let mut texts: Vec<String> = line.iter().map(|w| escape(&w.text)).collect();
        if st.uppercase {
            texts = texts.iter().map(|t| t.to_uppercase()).collect();
        }
        for (idx, w) in line.iter().enumerate() {
            let start = w.start - clip_start;
            let nxt = if idx + 1 < line.len() {
                line[idx + 1].start
            } else {
                w.end + 0.15
            };
            let mut end = w.end.max(nxt.min(w.end + 0.6)) - clip_start;
            if end <= start {
                end = start + 0.1;
            }
            let parts: Vec<String> = texts
                .iter()
                .enumerate()
                .map(|(j, t)| {
                    if j == idx {
                        format!("{}{}{}", hl, t, reset)
                    } else {
                        t.clone()
                    }
                })
                .collect();
            out.push(format!(
                "Dialogue: 0,{},{},Clip,,0,0,0,,{}",
                ts(start),
                ts(end),
                parts.join(" ")
            ));
        }
    }
    Ok(out.join("\n") + "\n")
}

// ------------------------------------------------------------ hook sanity
fn split_sentences(words: &[Word]) -> Vec<Vec<Word>> {
    let mut sentences: Vec<Vec<Word>> = Vec::new();
    let mut cur: Vec<Word> = Vec::new();
    for (i, w) in words.iter().enumerate() {
        cur.push(w.clone());
        let gap = if i + 1 < words.len() {
            words[i + 1].start - w.end
        } else {
            0.0
        };
        if sent_end(&w.text) || gap > 1.2 {
            sentences.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        sentences.push(cur);
    }
    sentences.into_iter().filter(|s| !s.is_empty()).collect()
}

fn rebuild_hook(words: &[Word], min_words: usize, max_words: usize) -> String {
    if words.is_empty() {
        return "WATCH THIS".to_string();
    }
    let sentences = split_sentences(words);
    let sentences = if sentences.is_empty() {
        vec![words.to_vec()]
    } else {
        sentences
    };
    let mut best = &sentences[0];
    let mut best_rank = -1.0f64;
    for sent in &sentences {
        let toks: Vec<String> = sent.iter().map(|w| clean(&w.text)).collect();
        let raw = sent
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let rank = toks.iter().filter(|t| in_set(HL_HOOK_WORDS, t)).count() as f64 * 2.0
            + toks
                .iter()
                .filter(|t| in_set(HL_EMOTION_WORDS, t))
                .count() as f64
            + if raw.contains('?') { 1.5 } else { 0.0 }
            + if raw.contains('!') { 1.0 } else { 0.0 }
            + if raw.chars().any(|c| c.is_ascii_digit()) {
                1.0
            } else {
                0.0
            };
        if rank > best_rank {
            best = sent;
            best_rank = rank;
        }
    }
    let mut picked: Vec<String> = best.iter().map(|w| w.text.trim().to_string()).collect();
    if picked.len() < min_words {
        // Index of best's last word inside `words` (match by start time).
        let last_start = best[best.len() - 1].start;
        let mut idx = words
            .iter()
            .position(|w| w.start == last_start)
            .map(|p| p + 1)
            .unwrap_or(words.len());
        while picked.len() < min_words && idx < words.len() {
            picked.push(words[idx].text.trim().to_string());
            idx += 1;
        }
    }
    while picked.len() > min_words && in_set(FILLER_WORDS, &clean(&picked[0])) {
        picked.remove(0);
    }
    let hook = picked
        .into_iter()
        .take(max_words)
        .collect::<Vec<_>>()
        .join(" ");
    let hook = hook.trim_matches(|c| " .!?।,;:".contains(c));
    let hook: String = hook.chars().take(60).collect::<String>().to_uppercase();
    if hook.is_empty() {
        "WATCH THIS".to_string()
    } else {
        hook
    }
}

fn sanitize_hook(hook: &str, words: &[Word]) -> String {
    let hook = hook.trim().to_uppercase();
    let toks: Vec<String> = hook
        .split_whitespace()
        .map(clean)
        .filter(|t| !t.is_empty())
        .collect();
    if toks.is_empty() || words.is_empty() {
        return if !words.is_empty() {
            rebuild_hook(words, 3, 7)
        } else if hook.is_empty() {
            "WATCH THIS".to_string()
        } else {
            hook
        };
    }
    let vocab: HashSet<String> = words.iter().map(|w| clean(&w.text)).collect();
    let good: Vec<&String> = toks
        .iter()
        .filter(|t| {
            vocab.contains(*t)
                || in_set(HOOK_ALLOWED, t)
                || t.chars().all(|c| c.is_ascii_digit())
        })
        .collect();
    if good.len() == toks.len() && (2..=7).contains(&toks.len()) {
        return hook.chars().take(60).collect();
    }
    if good.len() >= 3 && toks.len() - good.len() <= 1 && good.len() <= 7 {
        return good
            .iter()
            .map(|s| s.to_uppercase())
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(60)
            .collect();
    }
    rebuild_hook(words, 3, 7)
}

// -------------------------------------------------------------------- main
fn run(input: Input) -> Result<Output, String> {
    let mut out = Output {
        ok: true,
        ..Default::default()
    };
    match input.op.as_str() {
        "energy" => {
            let path = input.wav_path.ok_or("energy op needs wav_path")?;
            out.energy = Some(wav_energy(&path, input.hop.unwrap_or(0.5))?);
        }
        "captions" => {
            out.ass = Some(build_ass(
                &input.words,
                input.clip_start.unwrap_or(0.0),
                input.width.unwrap_or(1080),
                input.height.unwrap_or(1920),
                input.font.as_deref(),
                input.per_line,
                input.caption_style.as_deref().unwrap_or("default"),
            )?);
        }
        "captions_batch" => {
            for job in &input.jobs {
                out.ass_list.push(build_ass(
                    &job.words,
                    job.clip_start.unwrap_or(0.0),
                    job.width.unwrap_or(1080),
                    job.height.unwrap_or(1920),
                    job.font.as_deref(),
                    job.per_line,
                    job.caption_style.as_deref().unwrap_or("default"),
                )?);
            }
        }
        "sanitize_hook" => {
            out.hook = Some(sanitize_hook(
                input.hook.as_deref().unwrap_or(""),
                &input.words,
            ));
        }
        "score" | "pipeline" => {
            let energy = match (&input.energy, &input.wav_path) {
                (Some(e), _) => Some(e.clone()),
                (None, Some(p)) => Some(wav_energy(p, input.hop.unwrap_or(0.5))?),
                (None, None) => None,
            };
            // Brain energy is per-second; resample hop curve by max.
            let per_second: Option<Vec<f64>> = energy.map(|e| {
                let hop = input.hop.unwrap_or(0.5);
                if (hop - 1.0).abs() < f64::EPSILON {
                    return e;
                }
                let total = input
                    .segments
                    .last()
                    .map(|s| s.end as usize + 1)
                    .unwrap_or(0);
                (0..total)
                    .map(|sec| {
                        let i0 = (sec as f64 / hop) as usize;
                        let i1 = (i0 + 1).max(((sec + 1) as f64 / hop) as usize);
                        e[i0.min(e.len())..i1.min(e.len())]
                            .iter()
                            .cloned()
                            .fold(0.0f64, f64::max)
                    })
                    .collect()
            });
            let mut clips = extract_viral_clips(
                &input.segments,
                per_second.as_deref(),
                input.top_n.unwrap_or(5),
                input.min_dur.unwrap_or(15.0),
                input.max_dur.unwrap_or(60.0),
            );
            if let Some(dir) = &input.caption_dir {
                std::fs::create_dir_all(dir).map_err(|e| format!("caption_dir: {e}"))?;
                for (i, clip) in clips.iter_mut().enumerate() {
                    let win: Vec<Word> = input
                        .words
                        .iter()
                        .filter(|w| clip.start <= w.start && w.start < clip.end)
                        .cloned()
                        .collect();
                    let ass = build_ass(
                        &win,
                        clip.start,
                        input.width.unwrap_or(1080),
                        input.height.unwrap_or(1920),
                        input.font.as_deref(),
                        input.per_line,
                        input.caption_style.as_deref().unwrap_or("default"),
                    )?;
                    let path = format!("{}/clip{:02}.ass", dir.trim_end_matches('/'), i + 1);
                    std::fs::write(&path, ass).map_err(|e| format!("write ass: {e}"))?;
                    clip.caption_path = Some(path);
                }
            }
            out.clips = clips;
        }
        other => return Err(format!("unknown op '{other}'")),
    }
    Ok(out)
}

fn main() {
    let arg = std::env::args().nth(1);
    let raw = match arg.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if std::io::stdin().read_to_string(&mut buf).is_err() {
                eprintln!("clipmind-core: cannot read stdin");
                std::process::exit(2);
            }
            buf
        }
        Some("--version") => {
            println!("clipmind-core {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("clipmind-core: cannot read {path}: {e}");
                std::process::exit(2);
            }
        },
    };
    let result = serde_json::from_str::<Input>(&raw)
        .map_err(|e| format!("bad JSON input: {e}"))
        .and_then(run);
    match result {
        Ok(out) => println!("{}", serde_json::to_string(&out).unwrap()),
        Err(e) => {
            println!(
                "{}",
                serde_json::to_string(&Output {
                    ok: false,
                    error: Some(e),
                    ..Default::default()
                })
                .unwrap()
            );
            std::process::exit(1);
        }
    }
}
