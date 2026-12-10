//! Opt-in Core ML load-only measurement; never replaces the gate.
use clap::Parser;
use gigastt_objc_tools::{
    cached_driver::{self, PilotArgs},
    finish, repository_root,
};

fn main() {
    finish(repository_root().and_then(|root| cached_driver::run(&root, PilotArgs::parse())));
}
