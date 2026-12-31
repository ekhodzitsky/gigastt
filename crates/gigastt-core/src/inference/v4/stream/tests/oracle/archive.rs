//! Store native f32 arrays and compare them to both frozen reference lanes.
use super::*;

#[derive(Clone, Copy, PartialEq)]
enum Rule {
    Exact,
    Mel,
    Numeric,
    ZeroSeed,
    CacheSuffix,
}

fn metric(a: &[f32], b: &[f32], kind: Rule) -> Value {
    if a.len() != b.len() {
        return json!({"pass":false,"actual":a.len(),"reference":b.len()});
    }
    let mut max = 0.0_f64;
    let mut sum = 0.0;
    let mut n = 0usize;
    let mut active_max = 0.0_f64;
    let mut active_sum = 0.0;
    let mut violations = 0;
    for (&a, &b) in a.iter().zip(b) {
        let diff = (f64::from(a) - f64::from(b)).abs();
        max = max.max(diff);
        sum += diff;
        if diff > 0.002 + 0.002 * f64::from(b).abs() {
            violations += 1;
        }
        if (f64::from(b) - f64::from(1.0e-9_f32.ln())).abs() > 0.05 {
            n += 1;
            active_sum += diff;
            active_max = active_max.max(diff);
        }
    }
    let mean = if a.is_empty() {
        0.0
    } else {
        sum / a.len() as f64
    };
    let active_mean = if n == 0 { 0.0 } else { active_sum / n as f64 };
    let exact = a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let pass = match kind {
        Rule::Exact => exact,
        Rule::Mel => max < 0.001 && active_max < 0.001 && active_mean < 0.00001,
        _ => violations == 0 && mean <= 0.001,
    };
    json!({"pass":pass,"count":a.len(),"max_abs":max,"mean_abs":mean,"bit_exact":exact,"active_count":n,"active_max":active_max,"active_mean":active_mean,"element_violations":violations})
}

struct Array<'a> {
    shape: &'a [usize],
    values: &'a [f32],
    rule: Rule,
}

impl<'a> Array<'a> {
    fn new(shape: &'a [usize], values: &'a [f32], rule: Rule) -> Self {
        Self {
            shape,
            values,
            rule,
        }
    }

    fn compare(&self, source: &mut File, reference: &Value, lane: &str) -> AnyResult<Value> {
        if reference.is_null() {
            let zero_seed = matches!(self.rule, Rule::ZeroSeed | Rule::CacheSuffix);
            return Ok(
                json!({"pass":zero_seed&&self.values.iter().all(|v| v.to_bits()==0),"reference_zero_seed":zero_seed,"reference_missing":true}),
            );
        }
        ensure!(reference["dtype"] == "float32", "wrong ref dtype");
        let mut raw = vec![0; num(&reference["bytes"])?];
        source.seek(SeekFrom::Start(
            reference["offset"].as_u64().context("offset")?,
        ))?;
        source.read_exact(&mut raw)?;
        ensure!(
            digest(&raw) == string(&reference["sha256"])?,
            "raw range SHA mismatch"
        );
        let expected = float_values(&raw)?;
        let shape = dims(&reference["shape"])?;
        Ok(match self.view(&shape, lane) {
            Some(values) => metric(values, &expected, self.rule),
            None => json!({"pass":false,"actual_shape":self.shape,"reference_shape":shape}),
        })
    }
    fn view(&self, shape: &[usize], lane: &str) -> Option<&[f32]> {
        if self.shape == shape {
            return Some(self.values);
        }
        if lane != "pt" || self.rule != Rule::CacheSuffix {
            return None;
        }
        match (self.shape, shape) {
            ([1, total, width], [1, valid, other]) if width == other && valid <= total => {
                Some(&self.values[(total - valid) * width..])
            }
            _ => None,
        }
    }
}

pub(super) struct Archive {
    pub(super) raw: File,
    pub(super) offset: u64,
    source: File,
    pub(super) index: Value,
    pub(super) arrays: BTreeMap<String, Value>,
    pub(super) checks: BTreeMap<String, Value>,
    pub(super) pass: bool,
    conditioned: bool,
}
impl Archive {
    pub(super) fn new(path: &Path, index: Value, conditioned: bool) -> AnyResult<Self> {
        Ok(Self {
            raw: File::create_new(path)?,
            offset: 0,
            source: File::open(string(&index["npz_path"])?)?,
            index,
            arrays: BTreeMap::new(),
            checks: BTreeMap::new(),
            pass: true,
            conditioned,
        })
    }
    pub(super) fn check(&mut self, key: &str, pass: bool) {
        self.pass &= pass;
        self.checks.insert(key.into(), json!({"pass":pass}));
    }

    fn record(&mut self, key: &str, array: Array<'_>) -> AnyResult<()> {
        let shape = array.shape;
        ensure!(
            shape.iter().product::<usize>() == array.values.len(),
            "native archive shape mismatch: {key}"
        );
        let data = bytes(array.values);
        self.raw.write_all(&data)?;
        self.arrays.insert(
            key.into(),
            json!({"offset":self.offset,"bytes":data.len(),"shape":shape,"sha256":digest(&data)}),
        );
        self.offset += data.len() as u64;
        for lane in ["pt", "ort"] {
            if self.conditioned && lane == "pt" && key == "actual_graph_language_vector" {
                continue;
            }
            let ref_key = format!("{lane}__{key}");
            let reference = &self.index["arrays"][&ref_key];
            let mut check = array.compare(&mut self.source, reference, lane)?;
            // The padded encoder tail never reaches the decoder.
            if key == "encoded_physical" && (!self.conditioned || lane == "pt") {
                check["descriptive_only"] = json!(true);
            } else {
                self.pass &= check["pass"] == true;
            }
            self.checks.insert(ref_key, check);
        }
        Ok(())
    }
    pub(super) fn compare(&mut self, key: &str, shape: &[usize], values: &[f32]) -> AnyResult<()> {
        self.record(key, Array::new(shape, values, Rule::Numeric))
    }
    pub(super) fn mel(&mut self, key: &str, shape: &[usize], values: &[f32]) -> AnyResult<()> {
        self.record(key, Array::new(shape, values, Rule::Mel))
    }
    pub(super) fn exact(&mut self, key: &str, shape: &[usize], values: &[f32]) -> AnyResult<()> {
        self.record(key, Array::new(shape, values, Rule::Exact))
    }
    pub(super) fn seed(&mut self, key: &str, shape: &[usize], values: &[f32]) -> AnyResult<()> {
        self.record(key, Array::new(shape, values, Rule::ZeroSeed))
    }
    pub(super) fn tensor(&mut self, key: &str, tensor: &Tensor, suffix: bool) -> AnyResult<()> {
        let values = tensor.view().data().as_f32().context("native cache type")?;
        let rule = if suffix {
            Rule::CacheSuffix
        } else {
            Rule::ZeroSeed
        };
        self.record(key, Array::new(tensor.shape().dims(), values, rule))
    }
}
