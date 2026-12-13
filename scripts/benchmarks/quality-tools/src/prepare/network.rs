//! HTTP download retries retain the original server Retry-After contract.
use anyhow::{Context, Result, ensure};
use std::{
    io::Read,
    thread,
    time::{Duration, SystemTime},
};

pub trait Fetch {
    fn get(&mut self, url: &str) -> Result<Box<dyn Read>>;
}

pub struct Attempt {
    pub status: u16,
    pub retry_after: Option<String>,
    pub body: Box<dyn Read>,
}

pub struct Network {
    agent: ureq::Agent,
}

impl Default for Network {
    fn default() -> Self {
        let config = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(60)))
            .build();
        Self {
            agent: config.into(),
        }
    }
}

impl Fetch for Network {
    fn get(&mut self, url: &str) -> Result<Box<dyn Read>> {
        open_with_retry(|| self.request(url), thread::sleep)
    }
}

impl Network {
    fn request(&self, url: &str) -> Result<Attempt> {
        let response = self.agent.get(url).call()?;
        let status = response.status().as_u16();
        let retry_after = response
            .headers()
            .get("Retry-After")
            .map(|value| value.to_str().map(str::to_owned))
            .transpose()?;
        Ok(Attempt {
            status,
            retry_after,
            body: Box::new(response.into_parts().1.into_reader()),
        })
    }
}

pub fn open_with_retry(
    mut request: impl FnMut() -> Result<Attempt>,
    mut sleep: impl FnMut(Duration),
) -> Result<Box<dyn Read>> {
    for attempt in 0..4 {
        let response = request()?;
        if (200..300).contains(&response.status) {
            return Ok(response.body);
        }
        ensure!(
            matches!(response.status, 429 | 500 | 502 | 503 | 504) && attempt < 3,
            "HTTP {}",
            response.status
        );
        let delay = retry_delay(response.retry_after.as_deref(), attempt)?;
        ensure!(
            delay <= Duration::from_secs(300),
            "HTTP {}; Retry-After exceeds 300s",
            response.status
        );
        eprintln!(
            "HTTP {}; retrying in {:.0}s",
            response.status,
            delay.as_secs_f64()
        );
        drop(response.body);
        sleep(delay);
    }
    anyhow::bail!("retry count exhausted")
}

fn retry_delay(header: Option<&str>, attempt: u32) -> Result<Duration> {
    let Some(header) = header.filter(|text| !text.is_empty()) else {
        return Ok(Duration::from_secs(10 * 2u64.pow(attempt)));
    };
    if let Ok(seconds) = header.trim().parse::<i64>() {
        return Ok(Duration::from_secs(seconds.max(1) as u64));
    }
    let date = httpdate::parse_http_date(header).context("invalid Retry-After")?;
    let delay = date.duration_since(SystemTime::now()).unwrap_or_default();
    Ok(delay.max(Duration::from_secs(1)))
}
