//! Match source/artifact receipts to both independent role paths and exact bytes.
use crate::{
    EXPECTED_STATUS, MANIFEST, OVERLAY, ROLES, WRAPPER_SHA, absolute, digest,
    identity::{
        Repository, build_command, cargo_artifact, copy_directory, file_record, native_dependencies,
    },
    json_file, sha, string,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

struct Role<'a> {
    name: &'a str,
    revision: &'a str,
    record: &'a Value,
}

struct Locations {
    source: PathBuf,
    target: PathBuf,
    built: PathBuf,
    library: PathBuf,
}

fn locations(repository: &Repository<'_>, role: &Role<'_>, runner: &Value) -> Result<Locations> {
    let source = PathBuf::from(string(&role.record["source_dir"], "source path")?);
    ensure!(
        source.is_absolute()
            && absolute(&source)? == source
            && !source.starts_with(repository.root),
        "wrong tokenizer role source provenance"
    );
    let target = repository.expected_target(role.name, role.revision)?;
    ensure!(
        role.record["target_dir"] == json!(&target),
        "tokenizer target or overlay provenance mismatch"
    );
    let built = target.join("release/examples/libtokenizer_crossover.so");
    ensure!(
        absolute(&built)? == built,
        "tokenizer Cargo artifact path escaped role target"
    );
    let library = copy_directory(&target, runner)?.join(format!("{}.so", role.name));
    Ok(Locations {
        source,
        target,
        built,
        library,
    })
}

fn check_pins(repository: &Repository<'_>, role: &Role<'_>) -> Result<()> {
    let pins = repository.source_identity(role.revision)?;
    for (key, value) in pins.as_object().context("invalid source pins")? {
        ensure!(
            role.record[key] == *value,
            "tokenizer source/build provenance mismatch"
        );
    }
    let mut manifest = repository.from_revision(role.revision, MANIFEST)?;
    manifest.extend(OVERLAY);
    ensure!(
        role.record["wrapper_sha256"] == WRAPPER_SHA
            && role.record["overlay_manifest_sha256"] == digest(&manifest),
        "tokenizer target or overlay provenance mismatch"
    );
    Ok(())
}

fn check_artifacts(
    output: &Path,
    role: &Role<'_>,
    paths: &Locations,
    native: &impl Fn(&Path) -> Result<(String, Value)>,
) -> Result<()> {
    let name = role.name;
    let record = role.record;
    ensure!(
        record["command"] == json!(build_command(&paths.source, &paths.target)?),
        "wrong tokenizer build command provenance"
    );
    ensure!(
        output.join(format!("{name}-build.log")).is_file()
            && output.join(format!("{name}-elf.txt")).is_file(),
        "missing tokenizer build/ELF receipt"
    );
    let log = output.join(format!("{name}-build.jsonl"));
    ensure!(
        record["cargo_artifact"] == cargo_artifact(&log, &paths.source, &paths.built)?,
        "tokenizer current Cargo artifact receipt mismatch"
    );
    check_status_receipts(output, name)?;
    ensure!(
        record["built"] == file_record(&paths.built)?
            && record["library"] == file_record(&paths.library)?,
        "tokenizer library identity differs from build receipt"
    );
    ensure!(
        sha(&paths.built)? == sha(&paths.library)?,
        "tokenizer library no longer matches actual built artifact"
    );
    let (_, closure) = native(&paths.library)?;
    ensure!(
        closure == record["dynamic_sha256"],
        "tokenizer native dependency identity mismatch"
    );
    Ok(())
}

fn check_status_receipts(output: &Path, name: &str) -> Result<()> {
    for phase in ["before", "after"] {
        ensure!(
            fs::read(output.join(format!("{name}-status-{phase}.nul")))? == EXPECTED_STATUS,
            "wrong tokenizer source overlay receipt"
        );
    }
    ensure!(
        fs::read(output.join(format!("{name}-status-restored.nul")))?.is_empty(),
        "tokenizer source restoration receipt not clean"
    );
    Ok(())
}

fn mapped(base: PathBuf, candidate: PathBuf, output: &Path) -> Result<[PathBuf; 3]> {
    let duplicate = base.with_file_name("duplicate.so");
    ensure!(
        json_file(&output.join("duplicate.json"))? == file_record(&duplicate)?,
        "tokenizer library identity differs from build receipt"
    );
    ensure!(
        sha(&duplicate)? == sha(&base)?,
        "wrong byte-identical tokenizer duplicate"
    );
    let paths = [base, duplicate, candidate];
    let mut identities = BTreeSet::new();
    for path in &paths {
        let record = file_record(path)?;
        let device = record["device"].as_u64().context("invalid file device")?;
        let inode = record["inode"].as_u64().context("invalid file inode")?;
        ensure!(
            identities.insert((device, inode)),
            "tokenizer module files are not distinct"
        );
    }
    Ok(paths)
}

pub fn validate_provenance(
    repository: &Repository<'_>,
    output: &Path,
    revisions: [&str; 2],
    runner: &Value,
) -> Result<[PathBuf; 3]> {
    Validation {
        repository,
        output,
        revisions,
        runner,
    }
    .run(&native_dependencies)
}

pub(crate) struct Validation<'a> {
    pub repository: &'a Repository<'a>,
    pub output: &'a Path,
    pub revisions: [&'a str; 2],
    pub runner: &'a Value,
}

impl Validation<'_> {
    pub(crate) fn run(
        &self,
        native: &impl Fn(&Path) -> Result<(String, Value)>,
    ) -> Result<[PathBuf; 3]> {
        let Self {
            output, revisions, ..
        } = self;
        let provenance = json_file(&output.join("build-provenance.json"))?;
        ensure!(
            crate::exact_object(&provenance, &ROLES),
            "missing tokenizer build roles"
        );
        let roles = ROLES
            .into_iter()
            .zip(*revisions)
            .map(|(name, revision)| Role {
                name,
                revision,
                record: &provenance[name],
            })
            .collect::<Vec<_>>();
        let base = self.check_role(&roles[0], native)?;
        let candidate = self.check_role(&roles[1], native)?;
        ensure!(
            base.source != candidate.source
                && provenance["base"]["dynamic_sha256"]
                    == provenance["candidate"]["dynamic_sha256"],
            "non-distinct tokenizer sources or divergent native closures"
        );
        mapped(base.library, candidate.library, output)
    }
    fn check_role(
        &self,
        role: &Role<'_>,
        native: &impl Fn(&Path) -> Result<(String, Value)>,
    ) -> Result<Locations> {
        check_pins(self.repository, role)?;
        let paths = locations(self.repository, role, self.runner)?;
        check_artifacts(self.output, role, &paths, native)?;
        Ok(paths)
    }
}
