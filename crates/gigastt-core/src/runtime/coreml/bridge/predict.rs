//! Float16 ANE prediction over a compiled `MLModel`.

use half::f16;
use objc2::AnyThread;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_core_ml::{
    MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel, MLMultiArray,
    MLMultiArrayDataType,
};
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString};

use super::{SharedModel, ns_error_message};
use crate::runtime::error::RuntimeError;

type Prediction = (Vec<f32>, Vec<usize>);

/// Feed the encoder's Float16 mel array and return row-major f32 samples and shape.
/// Honor the element strides on both sides, including non-contiguous outputs.
pub fn predict_f32(
    model: &SharedModel,
    mel: &[f32],
    shape: &[usize],
) -> Result<Prediction, RuntimeError> {
    let expected_len: usize = shape.iter().product();
    if mel.len() != expected_len {
        return Err(RuntimeError::DataLengthMismatch {
            expected: expected_len,
            got: mel.len(),
        });
    }

    // Build the NSArray<NSNumber> shape for the MLMultiArray.
    let dims: Vec<Retained<NSNumber>> = shape.iter().map(|&d| NSNumber::new_usize(d)).collect();
    let ns_shape: Retained<NSArray<NSNumber>> = NSArray::from_retained_slice(&dims);

    // SAFETY: `initWithShape_dataType_error` consumes a freshly allocated
    // MLMultiArray (via `MLMultiArray::alloc()`), takes the shape by reference,
    // and returns an owned, zero-initialized Float16 array or an NSError.
    let input = unsafe {
        MLMultiArray::initWithShape_dataType_error(
            MLMultiArray::alloc(),
            &ns_shape,
            MLMultiArrayDataType::Float16,
        )
    }
    .map_err(|err| {
        RuntimeError::InferenceFailed(format!(
            "MLMultiArray init failed: {}",
            ns_error_message(&err)
        ))
    })?;
    fill_input(&input, mel, shape);
    predict_input(model, input)
}

#[allow(
    deprecated,
    reason = "the local fixed-shape array stays exclusively owned during this write"
)]
fn fill_input(input: &MLMultiArray, mel: &[f32], shape: &[usize]) {
    let in_strides = strides_of(input);
    // SAFETY: `dataPointer` returns the backing store of the array we just
    // created and exclusively own; no other reference reads/writes it while
    // this slice is live. We write exactly `mel.len()` f16 values, each at an
    // in-bounds element offset computed from the array's own strides.
    let base = unsafe { input.dataPointer() }.as_ptr() as *mut f16;
    write_strided(base, mel, shape, &in_strides);
}

fn predict_input(
    model: &SharedModel,
    input: Retained<MLMultiArray>,
) -> Result<Prediction, RuntimeError> {
    // SAFETY: `featureValueWithMultiArray` borrows the array and returns an owned
    // MLFeatureValue retaining it.
    let feat: Retained<MLFeatureValue> =
        unsafe { MLFeatureValue::featureValueWithMultiArray(&input) };
    let key = NSString::from_str("mel");
    // The dictionary is typed NSDictionary<NSString, AnyObject>; an MLFeatureValue
    // *is* an AnyObject, so re-borrow it as such for the value slice.
    let value: &AnyObject = &feat;
    let dict: Retained<NSDictionary<NSString, AnyObject>> =
        NSDictionary::from_slices(&[&*key], &[value]);

    // SAFETY: `initWithDictionary_error` consumes a freshly allocated provider,
    // borrows the dictionary, and returns an owned provider or an NSError.
    let provider: Retained<MLDictionaryFeatureProvider> = unsafe {
        MLDictionaryFeatureProvider::initWithDictionary_error(
            MLDictionaryFeatureProvider::alloc(),
            &dict,
        )
    }
    .map_err(|err| {
        RuntimeError::InferenceFailed(format!(
            "feature provider init failed: {}",
            ns_error_message(&err)
        ))
    })?;

    // Erase the concrete provider to the MLFeatureProvider protocol object that
    // `predictionFromFeatures_error` expects (safe reference cast).
    let provider_obj: &ProtocolObject<dyn MLFeatureProvider> = ProtocolObject::from_ref(&*provider);
    // Keep the guard until the model-owned output has been copied into Rust.
    let guard = model.0.lock();
    predict_output(&guard.0, provider_obj)
}

fn predict_output(
    model: &MLModel,
    provider_obj: &ProtocolObject<dyn MLFeatureProvider>,
) -> Result<Prediction, RuntimeError> {
    // SAFETY: runs synchronous inference; borrows the provider and returns an
    // owned result provider (also an MLFeatureProvider protocol object) or NSError.
    let result: Retained<ProtocolObject<dyn MLFeatureProvider>> =
        unsafe { model.predictionFromFeatures_error(provider_obj) }.map_err(|err| {
            RuntimeError::InferenceFailed(format!("prediction failed: {}", ns_error_message(&err)))
        })?;

    let output_name = "encoded";
    let out_key = NSString::from_str(output_name);
    // SAFETY: `featureValueForName` borrows the name and returns an optional
    // owned MLFeatureValue from the result provider.
    let out_feat: Retained<MLFeatureValue> = unsafe { result.featureValueForName(&out_key) }
        .ok_or_else(|| {
            RuntimeError::InferenceFailed(format!("output '{output_name}' missing from result"))
        })?;
    // SAFETY: reads the multi-array payload of the output feature value.
    let out_arr: Retained<MLMultiArray> =
        unsafe { out_feat.multiArrayValue() }.ok_or_else(|| {
            RuntimeError::InferenceFailed(format!("output '{output_name}' is not a multi-array"))
        })?;
    read_output(&out_arr)
}

#[allow(
    deprecated,
    reason = "the model-owned output array is retained throughout the read"
)]
fn read_output(out_arr: &MLMultiArray) -> Result<Prediction, RuntimeError> {
    let out_shape = shape_of(out_arr);
    let out_strides = strides_of(out_arr);
    let out_len: usize = out_shape.iter().product();

    // The output element type is whatever the converted model declares (this
    // package declares `encoded` as Float32, even though the input is Float16).
    // Read it from the array rather than assuming, and convert to f32.
    // SAFETY: `dataType` is a plain getter on the model-owned output array.
    let out_dtype = unsafe { out_arr.dataType() };
    // SAFETY: `dataPointer` returns the backing store of the model-owned output
    // array; we read exactly `out_len` elements, each at an in-bounds offset
    // computed from the array's own shape+strides, and the array outlives the read.
    let raw = unsafe { out_arr.dataPointer() }.as_ptr();
    let data = match out_dtype {
        MLMultiArrayDataType::Float16 => {
            read_strided_f16(raw as *const f16, &out_shape, &out_strides)
        }
        MLMultiArrayDataType::Float32 => {
            read_strided_f32(raw as *const f32, &out_shape, &out_strides)
        }
        other => {
            return Err(RuntimeError::InferenceFailed(format!(
                "unsupported output dataType {other:?}"
            )));
        }
    };

    debug_assert_eq!(data.len(), out_len);
    Ok((data, out_shape))
}

/// Read the `shape()` NSArray<NSNumber> of an MLMultiArray as `Vec<usize>`.
fn shape_of(arr: &MLMultiArray) -> Vec<usize> {
    // SAFETY: `shape` returns an owned NSArray<NSNumber>; element access is via
    // safe NSArray/NSNumber getters.
    let ns: Retained<NSArray<NSNumber>> = unsafe { arr.shape() };
    nsarray_usize(&ns)
}

/// Read the `strides()` NSArray<NSNumber> of an MLMultiArray as element strides.
fn strides_of(arr: &MLMultiArray) -> Vec<usize> {
    // SAFETY: `strides` returns an owned NSArray<NSNumber> (element strides, not
    // byte strides); element access is via safe getters.
    let ns: Retained<NSArray<NSNumber>> = unsafe { arr.strides() };
    nsarray_usize(&ns)
}

fn nsarray_usize(ns: &NSArray<NSNumber>) -> Vec<usize> {
    (0..ns.count())
        .map(|i| ns.objectAtIndex(i).as_usize())
        .collect()
}

/// Write `data` (logical row-major over `shape`) into a strided f16 buffer.
///
/// SAFETY contract: `base` points at a writable f16 buffer large enough that
/// every `sum(idx[d] * strides[d])` offset is in bounds (true for an
/// MLMultiArray of `shape` with `strides`). Caller holds exclusive access.
fn write_strided(base: *mut f16, data: &[f32], shape: &[usize], strides: &[usize]) {
    for (&v, off) in data.iter().zip(strided_offsets(shape, strides)) {
        // SAFETY: `off` is in bounds per the contract above; exclusive access.
        unsafe { *base.add(off) = f16::from_f32(v) };
    }
}

/// Read strided f16 elements in logical row-major order.
fn read_strided_f16(base: *const f16, shape: &[usize], strides: &[usize]) -> Vec<f32> {
    // SAFETY: the output array owns all offsets given by its shape and strides.
    strided_offsets(shape, strides)
        .map(|off| unsafe { (*base.add(off)).to_f32() })
        .collect()
}

/// Read strided f32 elements in logical row-major order.
fn read_strided_f32(base: *const f32, shape: &[usize], strides: &[usize]) -> Vec<f32> {
    // SAFETY: the output array owns all offsets given by its shape and strides.
    strided_offsets(shape, strides)
        .map(|off| unsafe { *base.add(off) })
        .collect()
}

/// Core ML strides count elements, not bytes. Walk the same logical order
/// for writes and reads even when their physical storage has padding.
fn strided_offsets<'a>(
    shape: &'a [usize],
    strides: &'a [usize],
) -> impl Iterator<Item = usize> + 'a {
    // The encoder normally supplies contiguous [1, channels, time] arrays.
    // The batch stride is immaterial because the only batch index is zero.
    let dense = matches!((shape, strides), ([1, _, width], [_, row, 1]) if width == row);
    let mut index = (!dense).then(|| vec![0usize; shape.len()]);
    (0..shape.iter().product::<usize>()).map(move |linear| {
        let Some(idx) = &mut index else {
            return linear;
        };
        let mut off = 0usize;
        for d in 0..shape.len() {
            off += idx[d] * strides[d];
        }
        for d in (0..shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
        off
    })
}

#[cfg(test)]
mod tests;
