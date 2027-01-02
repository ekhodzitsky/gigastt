//! Prometheus 0.0.4 text exposition for the in-process HTTP, WS and pool registry.
//! Request counters and histograms are updated per request, pool gauges on scrape.

use arc_swap::ArcSwap;
use gigastt_core::inference::Engine;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// Default histogram bucket bounds (seconds-scaled). Upper bound `f64::INFINITY`
/// is appended implicitly when rendering — consumers do not need to supply it.
pub const DEFAULT_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];

/// Sorted label set keyed by ASCII name. Sorting keeps the serialised
/// label string stable regardless of the insertion order so the same
/// counter + label combination always maps to the same storage slot.
pub type Labels = Vec<(String, String)>;

fn sort_labels(labels: &[(&str, &str)]) -> Labels {
    let mut labels: Labels = labels
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    labels.sort_by(|a, b| a.0.cmp(&b.0));
    labels
}

fn format_labels(labels: &Labels) -> String {
    if labels.is_empty() {
        return String::new();
    }
    let mut out = String::from("{");
    for (i, (k, v)) in labels.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(k);
        out.push_str("=\"");
        // Escape the label value — per the Prometheus text format, the
        // characters `\`, `"`, and `\n` must be escaped. Rare in practice
        // but cheap to do and prevents crafted label values from breaking
        // the exposition output.
        for ch in v.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                c => out.push(c),
            }
        }
        out.push('"');
    }
    out.push('}');
    out
}

#[derive(Debug, Default)]
struct ScalarFamily<T> {
    help: String,
    values: HashMap<Labels, T>,
}

#[derive(Debug, Default)]
struct HistogramFamily {
    help: String,
    buckets: Vec<f64>,
    series: HashMap<Labels, HistogramSeries>,
}

#[derive(Debug, Default, Clone)]
struct HistogramSeries {
    /// Cumulative bucket counts; index `i` is observations ≤ `buckets[i]`.
    /// Trailing `+Inf` bucket is the grand total (`count`), not stored here.
    counts: Vec<u64>,
    sum: f64,
    count: u64,
}

/// Prometheus-compatible registry used by the server. Typically wrapped in
/// an `Arc` and stashed on `AppState` so every handler can record into it.
#[derive(Debug, Default)]
pub struct MetricsRegistry {
    counters: RwLock<HashMap<Arc<str>, ScalarFamily<u64>>>,
    gauges: RwLock<HashMap<Arc<str>, ScalarFamily<i64>>>,
    histograms: RwLock<HashMap<Arc<str>, HistogramFamily>>,
}

impl MetricsRegistry {
    /// Create a registry with lazy families and optional up-front help text.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the `# HELP` text for a gauge family.
    pub fn register_gauge(&self, name: &str, help: &str) {
        let mut map = self.gauges.write();
        map.entry(Arc::from(name)).or_default().help = help.to_string();
    }

    /// Serialize scrapes across reloads so readers see one engine's complete set.
    pub(super) fn sample_pools(&self, engines: &ArcSwap<Engine>) {
        use super::checkout::waiters;
        let mut gauges = self.gauges.write();
        let engine = engines.load();
        let batch = engine.batch_pool.as_ref();
        let mut sample = |name: &str, value: Option<usize>| {
            let family = gauges.entry(Arc::from(name)).or_default();
            if let Some(value) = value {
                family.values.insert(Vec::new(), value as i64);
            } else {
                family.values.remove(&Vec::new());
            }
        };
        sample("gigastt_pool_available", Some(engine.pool.available()));
        sample("gigastt_pool_waiters", Some(waiters(&engine.pool)));
        sample("gigastt_batch_pool_available", batch.map(|p| p.available()));
        sample("gigastt_batch_pool_waiters", batch.map(waiters));
    }

    /// Set a gauge to an absolute value.
    pub fn gauge_set(&self, name: &str, labels: &[(&str, &str)], value: i64) {
        let labels = sort_labels(labels);
        let mut map = self.gauges.write();
        let family = map.entry(Arc::from(name)).or_default();
        *family.values.entry(labels).or_insert(0) = value;
    }

    /// Increment a gauge by `delta` (may be negative).
    pub fn gauge_inc(&self, name: &str, labels: &[(&str, &str)], delta: i64) {
        let labels = sort_labels(labels);
        let mut map = self.gauges.write();
        let family = map.entry(Arc::from(name)).or_default();
        *family.values.entry(labels).or_insert(0) += delta;
    }

    /// Set the `# HELP` text for a counter family. Called during startup;
    /// overwrites any previously registered help text for the same name.
    pub fn register_counter(&self, name: &str, help: &str) {
        let mut map = self.counters.write();
        map.entry(Arc::from(name)).or_default().help = help.to_string();
    }

    /// Set the `# HELP` text and bucket bounds for a histogram family.
    /// Buckets are sorted and deduplicated; callers may pass
    /// [`DEFAULT_BUCKETS`] for the Prometheus client default.
    pub fn register_histogram(&self, name: &str, help: &str, buckets: &[f64]) {
        let mut normalised: Vec<f64> = buckets.to_vec();
        normalised.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        normalised.dedup();
        let mut map = self.histograms.write();
        let family = map.entry(Arc::from(name)).or_default();
        family.help = help.to_string();
        family.buckets = normalised;
    }

    /// Increment a counter. Lazily creates the family if it didn't exist.
    pub fn counter_inc(&self, name: &str, labels: &[(&str, &str)], delta: u64) {
        let labels = sort_labels(labels);
        let mut map = self.counters.write();
        let family = map.entry(Arc::from(name)).or_default();
        *family.values.entry(labels).or_insert(0) += delta;
    }

    /// Record one observation into a histogram. Lazily creates the family
    /// with [`DEFAULT_BUCKETS`] if it didn't exist.
    pub fn histogram_record(&self, name: &str, labels: &[(&str, &str)], value: f64) {
        let labels = sort_labels(labels);
        let mut map = self.histograms.write();
        let family = map.entry(Arc::from(name)).or_default();
        if family.buckets.is_empty() {
            family.buckets = DEFAULT_BUCKETS.to_vec();
        }
        let series = family
            .series
            .entry(labels)
            .or_insert_with(|| HistogramSeries {
                counts: vec![0; family.buckets.len()],
                sum: 0.0,
                count: 0,
            });
        // Keep the cumulative-counts vector in sync with the (possibly
        // re-registered) bucket list. Extending with zeros is correct
        // because extra buckets haven't seen observations yet.
        if series.counts.len() < family.buckets.len() {
            series.counts.resize(family.buckets.len(), 0);
        }
        for (i, &upper) in family.buckets.iter().enumerate() {
            if value <= upper {
                series.counts[i] += 1;
            }
        }
        series.sum += value;
        series.count += 1;
    }

    /// Render the current snapshot as Prometheus text. Formatting follows
    /// the `0.0.4; charset=utf-8` content type: `# HELP` and `# TYPE`
    /// comments per family, then one sample per (name, labels) pair.
    pub fn render_prometheus(&self) -> String {
        fmt::from_fn(|out| {
            render_scalars(out, "counter", &self.counters.read())?;
            render_scalars(out, "gauge", &self.gauges.read())?;
            for (name, family) in sorted(&self.histograms.read()) {
                family.render(out, name)?;
            }
            Ok(())
        })
        .to_string()
    }
}

// Stable ordering across scrapes for both families and label sets.
fn sorted<K: Ord, V>(entries: &HashMap<K, V>) -> Vec<(&K, &V)> {
    let mut rows: Vec<_> = entries.iter().collect();
    rows.sort_unstable_by_key(|(key, _)| *key);
    rows
}

fn render_header(out: &mut fmt::Formatter<'_>, name: &str, kind: &str, help: &str) -> fmt::Result {
    if !help.is_empty() {
        writeln!(out, "# HELP {name} {help}")?;
    }
    writeln!(out, "# TYPE {name} {kind}")
}

impl HistogramFamily {
    fn render(&self, out: &mut fmt::Formatter<'_>, name: &str) -> fmt::Result {
        render_header(out, name, "histogram", &self.help)?;
        for (labels, series) in sorted(&self.series) {
            let base = format_labels(labels);
            let inner = trim_outer_braces(&base);
            let comma = if inner.is_empty() { "" } else { "," };
            for (i, &upper) in self.buckets.iter().enumerate() {
                writeln!(
                    out,
                    "{name}_bucket{{{inner}{comma}le=\"{}\"}} {}",
                    fmt_f64_prom(upper),
                    series.counts[i]
                )?;
            }
            writeln!(
                out,
                "{name}_bucket{{{inner}{comma}le=\"+Inf\"}} {}",
                series.count
            )?;
            writeln!(out, "{name}_sum{base} {}", fmt_f64_prom(series.sum))?;
            writeln!(out, "{name}_count{base} {}", series.count)?;
        }
        writeln!(out)
    }
}

fn render_scalars<T: fmt::Display>(
    out: &mut fmt::Formatter<'_>,
    kind: &str,
    families: &HashMap<Arc<str>, ScalarFamily<T>>,
) -> fmt::Result {
    for (name, family) in sorted(families) {
        render_header(out, name, kind, &family.help)?;
        for (labels, value) in sorted(&family.values) {
            writeln!(out, "{name}{} {value}", format_labels(labels))?;
        }
        writeln!(out)?;
    }
    Ok(())
}

fn trim_outer_braces(formatted: &str) -> &str {
    formatted
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .unwrap_or(formatted)
}

/// Format a float the way the Prometheus go client does: `+Inf` for
/// infinity, `NaN` for NaN, default `{}` otherwise.
fn fmt_f64_prom(v: f64) -> String {
    match v {
        f64::INFINITY => "+Inf".into(),
        f64::NEG_INFINITY => "-Inf".into(),
        _ => v.to_string(),
    }
}

/// Register the request-level families shared by legacy and versioned servers.
pub(crate) fn register_http_metrics() -> MetricsRegistry {
    let reg = MetricsRegistry::new();
    reg.register_counter(
        "gigastt_http_requests_total",
        "Total HTTP requests processed",
    );
    reg.register_histogram(
        "gigastt_http_request_duration_seconds",
        "HTTP request duration in seconds",
        DEFAULT_BUCKETS,
    );
    reg.register_counter(
        "gigastt_rate_limit_rejections_total",
        "Total requests rejected by rate limiter",
    );
    reg
}

pub(crate) const WS_ACTIVE_CONNECTIONS: &str = "gigastt_ws_active_connections";

pub(crate) fn register_ws_metrics(registry: &MetricsRegistry) {
    registry.register_gauge(
        WS_ACTIVE_CONNECTIONS,
        "Number of active WebSocket connections",
    );
}

/// Own one upgraded connection count, including any checkout wait. Dropping
/// the handler future on cancellation or error decrements the same registry.
pub(crate) struct WsMetricsGuard(Option<Arc<MetricsRegistry>>);

impl WsMetricsGuard {
    pub(crate) fn new(registry: Option<Arc<MetricsRegistry>>) -> Self {
        if let Some(registry) = &registry {
            registry.gauge_inc(WS_ACTIVE_CONNECTIONS, &[], 1);
        }
        Self(registry)
    }
}

impl Drop for WsMetricsGuard {
    fn drop(&mut self) {
        if let Some(registry) = &self.0 {
            registry.gauge_inc(WS_ACTIVE_CONNECTIONS, &[], -1);
        }
    }
}

/// Register HTTP, WebSocket, pool and inference metrics.
pub(crate) fn register_server_metrics() -> MetricsRegistry {
    let reg = register_http_metrics();
    reg.register_gauge("gigastt_pool_available", "Available interactive sessions");
    reg.register_gauge("gigastt_pool_waiters", "Tasks waiting for a pool checkout");
    reg.register_gauge("gigastt_batch_pool_available", "Free batch sessions");
    reg.register_gauge("gigastt_batch_pool_waiters", "Batch session waiters");
    reg.register_histogram(
        "gigastt_pool_checkout_duration_seconds",
        "Time spent waiting for a pool checkout",
        DEFAULT_BUCKETS,
    );
    reg.register_counter(
        "gigastt_pool_timeouts_total",
        "Total pool checkout timeouts",
    );
    register_ws_metrics(&reg);
    reg.register_histogram(
        "gigastt_inference_duration_seconds",
        "Inference duration in seconds",
        DEFAULT_BUCKETS,
    );
    reg.register_counter(
        "gigastt_inference_timeouts_total",
        "Total inference runs aborted by the per-request inference timeout",
    );
    reg
}

pub(crate) fn prometheus_response(registry: &MetricsRegistry) -> axum::response::Response {
    use axum::{http::header, response::IntoResponse};

    let content_type = "text/plain; version=0.0.4; charset=utf-8";
    let body = registry.render_prometheus();
    ([(header::CONTENT_TYPE, content_type)], body).into_response()
}

#[cfg(test)]
mod tests;
