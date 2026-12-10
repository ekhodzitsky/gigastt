//! Compare independently built Criterion revisions.
use clap::Parser;
use gigastt_revision_tools::{
    benchmark::{self, BenchmarkArgs},
    finish, repository_root,
};

fn main() {
    finish(
        gigastt_revision_tools::install_cancellation()
            .and_then(|()| repository_root())
            .and_then(|root| benchmark::run(&root, BenchmarkArgs::parse())),
    );
}
