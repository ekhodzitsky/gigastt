//! Match the original Python character predicates exactly using frozen Unicode ranges.
use std::sync::LazyLock;

type Ranges = Vec<(u32, u32)>;
static DIGIT: LazyLock<Ranges> = LazyLock::new(|| ranges(include_str!("digit.tsv")));
static DECIMAL: LazyLock<Ranges> = LazyLock::new(|| ranges(include_str!("decimal.tsv")));
static SPACE: LazyLock<Ranges> = LazyLock::new(|| ranges(include_str!("space.tsv")));
static ALNUM: LazyLock<Ranges> = LazyLock::new(|| ranges(include_str!("alnum.tsv")));

fn ranges(text: &str) -> Ranges {
    text.lines()
        .map(|line| {
            let (start, end) = line.split_once('\t').expect("static range");
            (
                u32::from_str_radix(start, 16).expect("static range start"),
                u32::from_str_radix(end, 16).expect("static range end"),
            )
        })
        .collect()
}

fn contains(ranges: &Ranges, ch: char) -> bool {
    let value = ch as u32;
    let index = ranges.partition_point(|(_, end)| *end < value);
    ranges.get(index).is_some_and(|(start, _)| *start <= value)
}

pub fn digit(ch: char) -> bool {
    contains(&DIGIT, ch)
}
pub fn decimal(ch: char) -> bool {
    contains(&DECIMAL, ch)
}
pub fn space(ch: char) -> bool {
    contains(&SPACE, ch)
}
pub fn alnum(ch: char) -> bool {
    contains(&ALNUM, ch)
}
