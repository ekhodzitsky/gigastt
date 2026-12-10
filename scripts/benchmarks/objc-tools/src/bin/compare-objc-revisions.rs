//! Compare the actual Core ML bridge for affected immutable revisions.
use clap::Parser;
use gigastt_objc_tools::{
    finish,
    gate::{self, GateArgs},
    repository_root,
};

fn main() {
    finish(repository_root().and_then(|root| gate::run(&root, GateArgs::parse())));
}
