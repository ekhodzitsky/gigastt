//! Word edit alignment with stable substitution/deletion/insertion tie breaking.
use crate::normalize;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Eq,
    Sub,
    Del,
    Ins,
}

#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub op: Op,
    pub reference: Option<usize>,
    pub hypothesis: Option<usize>,
}

pub fn align(reference: &[String], hypothesis: &[String]) -> Vec<Step> {
    let trace = trace(reference, hypothesis);
    backtrack(&trace, reference, hypothesis)
}

fn trace(reference: &[String], hypothesis: &[String]) -> Vec<Vec<Op>> {
    let mut previous: Vec<_> = (0..=hypothesis.len()).collect();
    let mut result = vec![vec![Op::Ins; hypothesis.len() + 1]];
    for (i, word) in reference.iter().enumerate() {
        let mut current = vec![i + 1];
        let mut steps = vec![Op::Del];
        for (j, other) in hypothesis.iter().enumerate() {
            let same = word == other;
            let choices = [
                (
                    previous[j] + usize::from(!same),
                    if same { Op::Eq } else { Op::Sub },
                ),
                (previous[j + 1] + 1, Op::Del),
                (current[j] + 1, Op::Ins),
            ];
            let (cost, op) = choices
                .into_iter()
                .min_by_key(|(cost, _)| *cost)
                .expect("three choices");
            current.push(cost);
            steps.push(op);
        }
        previous = current;
        result.push(steps);
    }
    result
}

fn backtrack(trace: &[Vec<Op>], reference: &[String], hypothesis: &[String]) -> Vec<Step> {
    let (mut i, mut j) = (reference.len(), hypothesis.len());
    let mut steps = Vec::new();
    while i > 0 || j > 0 {
        let op = if i == 0 {
            Op::Ins
        } else if j == 0 {
            Op::Del
        } else {
            trace[i][j]
        };
        let has_ref = op != Op::Ins;
        let has_hyp = op != Op::Del;
        if has_ref {
            i -= 1;
        }
        if has_hyp {
            j -= 1;
        }
        steps.push(Step {
            op,
            reference: has_ref.then_some(i),
            hypothesis: has_hyp.then_some(j),
        });
    }
    steps.reverse();
    steps
}

pub fn edits(reference: &[String], hypothesis: &[String]) -> [u64; 3] {
    let mut result = [0, 0, 0];
    for step in align(reference, hypothesis) {
        let index = match step.op {
            Op::Sub => Some(0),
            Op::Del => Some(1),
            Op::Ins => Some(2),
            Op::Eq => None,
        };
        if let Some(index) = index {
            result[index] += 1;
        }
    }
    result
}

pub fn distance(reference: &[String], hypothesis: &[String]) -> u64 {
    let mut previous: Vec<_> = (0..=hypothesis.len() as u64).collect();
    let mut current = vec![0; hypothesis.len() + 1];
    for (i, word) in reference.iter().enumerate() {
        current[0] = i as u64 + 1;
        for (j, other) in hypothesis.iter().enumerate() {
            current[j + 1] = if word == other {
                previous[j]
            } else {
                1 + previous[j].min(previous[j + 1]).min(current[j])
            };
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[hypothesis.len()]
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Score {
    pub reference_words: u64,
    pub edits: u64,
    pub deletion_runs: u64,
    pub words_in_deletion_runs: u64,
}

pub fn score(reference: &str, hypothesis: &str) -> Result<Score> {
    let reference = normalize::longform(reference);
    let hypothesis = normalize::longform(hypothesis);
    ensure!(!reference.is_empty(), "empty reference");
    let steps = align(&reference, &hypothesis);
    let mut runs = Vec::new();
    let mut deleted = 0;
    for step in &steps {
        if step.op == Op::Del {
            deleted += 1;
        } else {
            if deleted >= 3 {
                runs.push(deleted);
            }
            deleted = 0;
        }
    }
    if deleted >= 3 {
        runs.push(deleted);
    }
    Ok(Score {
        reference_words: reference.len() as u64,
        edits: steps.iter().filter(|step| step.op != Op::Eq).count() as u64,
        deletion_runs: runs.len() as u64,
        words_in_deletion_runs: runs.iter().sum(),
    })
}
