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
    predict_input(model, input_array(mel, shape)?)
}

#[allow(
    deprecated,
    reason = "The newly allocated array is exclusively owned until initialized"
)]
fn input_array(mel: &[f32], shape: &[usize]) -> Result<Retained<MLMultiArray>, RuntimeError> {
    let expected_len = shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .ok_or_else(|| RuntimeError::InferenceFailed("input shape overflow".into()))?;
    if mel.len() != expected_len {
        return Err(RuntimeError::DataLengthMismatch {
            expected: expected_len,
            got: mel.len(),
        });
    }
    // Build the NSArray<NSNumber> shape for the MLMultiArray.
    let dims: Vec<Retained<NSNumber>> = shape.iter().map(|&d| NSNumber::new_usize(d)).collect();
    let ns_shape: Retained<NSArray<NSNumber>> = NSArray::from_retained_slice(&dims);
    // SAFETY: the initializer consumes a fresh allocation and borrows ns_shape.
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
    let strides = strides_of(&input);
    // SAFETY: Core ML returns uninitialized Float16 storage. The newly allocated
    // array stays exclusively owned here until every logical element is written.
    let base = unsafe { input.dataPointer() }.as_ptr().cast::<f16>();
    write_strided(mel, shape, &strides, |off, value| {
        // SAFETY: offsets use this array's shape and strides. Never read old contents.
        unsafe { base.add(off).write(value) };
    });
    Ok(input)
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
    // Serialize only this instance, through the copy out of model-owned storage.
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
        // SAFETY: read only initialized elements of the reported scalar type.
        // No slice covers the potentially uninitialized padding between rows.
        MLMultiArrayDataType::Float16 => read_strided(&out_shape, &out_strides, |off| unsafe {
            *raw.cast::<f16>().add(off)
        }),
        // SAFETY: Float32 offsets refer to initialized elements of this retained array.
        MLMultiArrayDataType::Float32 => read_strided(&out_shape, &out_strides, |off| unsafe {
            *raw.cast::<f32>().add(off)
        }),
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

// Array owners supply the element access. Layout helpers never accept raw pointers.
fn write_strided(
    data: &[f32],
    shape: &[usize],
    strides: &[usize],
    mut write: impl FnMut(usize, f16),
) {
    for (&v, off) in data.iter().zip(strided_offsets(shape, strides)) {
        write(off, f16::from_f32(v));
    }
}

fn read_strided<T: Into<f32>>(
    shape: &[usize],
    strides: &[usize],
    read: impl Fn(usize) -> T,
) -> Vec<f32> {
    strided_offsets(shape, strides)
        .map(|off| read(off).into())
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
