//! Organize advanced server settings without changing argument parsing.

pub(crate) fn group(arg: clap::Arg) -> clap::Arg {
    let prefix = arg.get_long().and_then(|name| name.split('-').next());
    let heading = match prefix {
        Some("jobs" | "enable") => "Background jobs",
        Some("vad") => "Voice activity detection",
        Some("stream" | "endpoint") => "Streaming",
        Some("metrics") => "Metrics",
        Some("hotwords") => "Vocabulary",
        Some("pool" | "batch" | "file" | "encoder") => "Concurrency",
        Some("idle" | "ws" | "body" | "rate" | "max" | "inference" | "shutdown") => {
            "Request limits"
        }
        Some("bind" | "allow" | "cors" | "trust") => "Network access",
        _ => return arg,
    };
    arg.help_heading(heading)
}
