//! Compare independently built speaker revision probes.
use clap::Parser;
use gigastt_revision_tools::{
    finish, repository_root,
    speaker::{self, SpeakerArgs},
};

fn main() {
    finish(
        gigastt_revision_tools::install_cancellation()
            .and_then(|()| repository_root())
            .and_then(|root| speaker::run(&root, SpeakerArgs::parse())),
    );
}
