//! Parse and validate the command once before starting any engine.
use crate::{Cli, Commands, model, packaging, serve, transcribe_cmd, v4_cli, v4_pack};
use clap::{CommandFactory, FromArgMatches};
use gigastt_core::model::ProgressMode;
use tracing_subscriber::EnvFilter;

/// Keep advanced tuning available through long help and the same parser.
pub(super) fn command() -> clap::Command {
    fn common(arg: clap::Arg) -> clap::Arg {
        match arg.get_long() {
            None
            | Some(
                "offline" | "model-dir" | "host" | "port" | "config" | "format" | "output"
                | "diarization" | "stereo-speakers" | "skip-diarization",
            ) => arg,
            _ => arg.hide_short_help(true),
        }
    }

    Cli::command()
        .mut_args(common)
        .mut_subcommands(|sub| match sub.get_name() {
            "serve" => sub.mut_args(common).mut_args(serve::help::group),
            "transcribe" => sub
                .mut_args(common)
                .after_help("Example\n  gigastt transcribe recording.wav -f srt -o recording.srt"),
            "transcribe-batch" => sub
                .mut_args(common)
                .after_help("Example\n  gigastt transcribe-batch recordings/ transcripts/"),
            "watch" => sub
                .mut_args(common)
                .after_help("Example\n  gigastt watch incoming/ transcripts/"),
            "download" => sub.mut_args(common),
            _ => sub,
        })
}

pub(super) async fn run() -> anyhow::Result<()> {
    let matches = command().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());

    if v4_pack::install_if_requested(&cli, &matches).await? {
        return Ok(());
    }

    let v4_selection = cli.family.resolve()?;
    transcribe_cmd::validate_diarization_options(&matches, v4_selection.is_some())?;
    v4_cli::validate_requested_profile(&matches, v4_selection.as_ref())?;

    if cli.offline {
        model::enable_offline_mode();
    }
    init_logging(&cli)?;
    match cli.command {
        Commands::Serve(args) => serve::run_serve(&matches, args, v4_selection).await,
        Commands::Download(args) => packaging::run_download(args, &matches).await,
        #[cfg(feature = "quantize")]
        Commands::Quantize {
            model_variant,
            model_dir,
            force,
            quantize_conv,
            ..
        } => packaging::run_quantize(model_dir, force, quantize_conv, model_variant),
        Commands::CacheGc {
            model_dir,
            dry_run,
            dedupe,
            optimized_cache_dir,
        } => packaging::run_cache_gc(model_dir, dry_run, dedupe, optimized_cache_dir),
        Commands::Transcribe(args) => transcribe_cmd::run_transcribe(args, v4_selection).await,
        Commands::TranscribeBatch(args) => {
            transcribe_cmd::run_transcribe_batch(args, v4_selection).await
        }
        Commands::Watch(args) => transcribe_cmd::run_watch(args, v4_selection).await,
    }
}

fn init_logging(cli: &Cli) -> anyhow::Result<()> {
    // NDJSON download progress owns stdout: in `--progress=json` mode the
    // tracing writer moves to stderr so stdout carries nothing but event
    // lines (the default writer is stdout).
    let json_progress = matches!(
        &cli.command,
        Commands::Download(args) if args.progress == ProgressMode::Json
    );

    let directive = format!("gigastt={}", cli.log_level);
    let filter = EnvFilter::from_default_env().add_directive(directive.parse()?);
    if json_progress {
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .init();
    } else {
        tracing_subscriber::fmt().with_env_filter(filter).init();
    }
    Ok(())
}
