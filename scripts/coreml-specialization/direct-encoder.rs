use ort_sys::*;
use std::{
    ffi::{CStr, CString, c_char, c_int},
    fs,
    path::Path,
    ptr::{null, null_mut},
    slice,
};

type ProbeResult<T> = Result<T, String>;

fn bail<T>(stage: &str) -> ProbeResult<T> {
    Err(stage.to_owned())
}

fn label(text: &str) -> ProbeResult<String> {
    if text.len() > 512 || text.chars().any(char::is_control) {
        return bail("assignment_label_limit");
    }
    Ok(format!(
        "\"{}\"",
        text.replace('\\', "\\\\").replace('"', "\\\"")
    ))
}

// SAFETY: The runtime APIs below own status objects and return NUL-terminated
// messages for those objects. Copy before release; a null status denotes success.
unsafe fn check(api: &OrtApi, status: OrtStatusPtr, stage: &str) -> ProbeResult<()> {
    if status.0.is_null() {
        return Ok(());
    }
    unsafe {
        let message = (api.GetErrorMessage)(status.0);
        if !message.is_null() {
            eprintln!("probe:ort {}", CStr::from_ptr(message).to_string_lossy());
        }
        (api.ReleaseStatus)(status.0);
    }
    bail(stage)
}

// SAFETY: All getter outputs remain owned by the borrowed live session. API v24
// pairs each returned array with its valid element count. Nothing is retained
// after the JSON copies, and status objects are released by check().
unsafe fn assignment(api: &OrtApi, session: *const OrtSession, path: &Path) -> ProbeResult<()> {
    unsafe {
        let mut groups = null();
        let mut count = 0;
        check(
            api,
            (api.Session_GetEpGraphAssignmentInfo)(session, &mut groups, &mut count),
            "assignment_query",
        )?;
        if groups.is_null() || !(1..=32_768).contains(&count) {
            return bail("assignment_groups");
        }
        let mut json = Vec::with_capacity(count);
        let mut total = 0;
        for &group in slice::from_raw_parts(groups, count) {
            if group.is_null() {
                return bail("null_assignment_group");
            }
            let mut provider = null();
            check(
                api,
                (api.EpAssignedSubgraph_GetEpName)(group, &mut provider),
                "group_provider",
            )?;
            if provider.is_null() {
                return bail("null_group_provider");
            }
            let provider = label(
                CStr::from_ptr(provider)
                    .to_str()
                    .map_err(|_| "group_provider_utf8")?,
            )?;
            let mut nodes = null();
            let mut size = 0;
            check(
                api,
                (api.EpAssignedSubgraph_GetNodes)(group, &mut nodes, &mut size),
                "group_nodes",
            )?;
            if nodes.is_null() || !(1..=32_768).contains(&size) || total + size > 32_768 {
                return bail("assignment_nodes");
            }
            total += size;
            let mut rows = Vec::with_capacity(size);
            for &node in slice::from_raw_parts(nodes, size) {
                if node.is_null() {
                    return bail("null_assignment_node");
                }
                let mut fields = Vec::with_capacity(3);
                for get in [
                    api.EpAssignedNode_GetName,
                    api.EpAssignedNode_GetDomain,
                    api.EpAssignedNode_GetOperatorType,
                ] {
                    let mut item = null();
                    check(api, get(node, &mut item), "assignment_label")?;
                    if item.is_null() {
                        return bail("null_assignment_label");
                    }
                    fields.push(label(
                        CStr::from_ptr(item)
                            .to_str()
                            .map_err(|_| "assignment_label_utf8")?,
                    )?);
                }
                rows.push(format!("[{}]", fields.join(",")));
            }
            json.push(format!("[{provider},[{}]]", rows.join(",")));
        }
        fs::write(path, format!("[{}]", json.join(","))).map_err(|_| "write_assignment".to_owned())
    }
}

struct Handles<'a> {
    api: &'a OrtApi,
    env: *mut OrtEnv,
    options: *mut OrtSessionOptions,
    session: *mut OrtSession,
    memory: *mut OrtMemoryInfo,
    inputs: [*mut OrtValue; 2],
    outputs: Vec<*mut OrtValue>,
}

impl Drop for Handles<'_> {
    fn drop(&mut self) {
        // SAFETY: These are single-owner initialized ORT handles or null. Inference
        // and profiling have completed before their lifetime ends.
        unsafe {
            for value in self.inputs.into_iter().chain(self.outputs.iter().copied()) {
                if !value.is_null() {
                    (self.api.ReleaseValue)(value);
                }
            }
            if !self.memory.is_null() {
                (self.api.ReleaseMemoryInfo)(self.memory);
            }
            if !self.session.is_null() {
                (self.api.ReleaseSession)(self.session);
            }
            if !self.options.is_null() {
                (self.api.ReleaseSessionOptions)(self.options);
            }
            if !self.env.is_null() {
                (self.api.ReleaseEnv)(self.env);
            }
        }
    }
}

fn c_string(text: &str) -> ProbeResult<CString> {
    CString::new(text).map_err(|_| "unexpected_nul".to_owned())
}

// SAFETY: Calls obtain all handles from the exact API-v24 table. Tensor values
// from the caller's aligned Rust buffers stay borrowed through the successful or
// failed ORT run. Allocator-owned names/profiling path are copied then freed.
unsafe fn run(
    api: &OrtApi,
    model: &str,
    output: &str,
    signal: &str,
    length: &str,
) -> ProbeResult<()> {
    let raw = fs::read(signal).map_err(|_| "signal_read")?;
    let len_bytes: [u8; 8] = fs::read(length)
        .map_err(|_| "length_read")?
        .try_into()
        .map_err(|_| "length_size")?;
    let mut frames = i64::from_le_bytes(len_bytes);
    if frames != 99 || raw.len() != usize::try_from(frames).map_err(|_| "frames_cast")? * 64 * 4 {
        return bail("feature_size");
    }
    let mut mel = Vec::with_capacity(raw.len() / 4);
    for bytes in raw.chunks_exact(4) {
        let data: [u8; 4] = bytes.try_into().map_err(|_| "signal_alignment")?;
        let value = f32::from_le_bytes(data);
        if !value.is_finite() {
            return bail("nonfinite_input");
        }
        mel.push(value);
    }
    let shape = [1_i64, 64, frames];
    let scalar_shape = [1_i64];
    let root = Path::new(output);
    let profile = c_string(root.join("encoder").to_str().ok_or("profile_path_utf8")?)?;
    let cache_path = Path::new(model)
        .parent()
        .ok_or("model_parent")?
        .join("coreml_cache/ort-31");
    fs::create_dir_all(&cache_path).map_err(|_| "create_model_cache")?;
    let cache = c_string(cache_path.to_str().ok_or("cache_path_utf8")?)?;
    let model = c_string(model)?;
    let mut h = Handles {
        api,
        env: null_mut(),
        options: null_mut(),
        session: null_mut(),
        memory: null_mut(),
        inputs: [null_mut(); 2],
        outputs: Vec::new(),
    };
    unsafe {
        check(
            api,
            (api.CreateEnv)(
                OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING,
                c"coreml-encoder".as_ptr(),
                &mut h.env,
            ),
            "environment",
        )?;
        check(
            api,
            (api.CreateSessionOptions)(&mut h.options),
            "session_options",
        )?;
        check(
            api,
            (api.SessionOptionsSetEpSelectionPolicy)(
                h.options,
                OrtExecutionProviderDevicePolicy::OrtExecutionProviderDevicePolicy_PREFER_CPU,
            ),
            "ep_selection",
        )?;
        check(
            api,
            (api.SetSessionGraphOptimizationLevel)(
                h.options,
                GraphOptimizationLevel::ORT_ENABLE_LAYOUT,
            ),
            "layout_optimization",
        )?;
        check(
            api,
            (api.AddSessionConfigEntry)(
                h.options,
                c"session.record_ep_graph_assignment_info".as_ptr(),
                c"1".as_ptr(),
            ),
            "record_assignment",
        )?;
        check(
            api,
            (api.EnableProfiling)(h.options, profile.as_ptr()),
            "enable_profile",
        )?;
        let keys = [
            c"ModelFormat".as_ptr(),
            c"RequireStaticInputShapes".as_ptr(),
            c"MLComputeUnits".as_ptr(),
            c"SpecializationStrategy".as_ptr(),
            c"ModelCacheDirectory".as_ptr(),
        ];
        let values = [
            c"MLProgram".as_ptr(),
            c"1".as_ptr(),
            c"CPUAndNeuralEngine".as_ptr(),
            c"FastPrediction".as_ptr(),
            cache.as_ptr(),
        ];
        check(
            api,
            (api.SessionOptionsAppendExecutionProvider)(
                h.options,
                c"CoreML".as_ptr(),
                keys.as_ptr(),
                values.as_ptr(),
                keys.len(),
            ),
            "coreml_register",
        )?;
        check(
            api,
            (api.DisableCpuMemArena)(h.options),
            "cpu_memory_policy",
        )?;
        check(
            api,
            (api.CreateSession)(h.env, model.as_ptr(), h.options, &mut h.session),
            "encoder_session",
        )?;
        assignment(api, h.session, &root.join("assignments.json"))?;
        let mut input_count = 0;
        let mut output_count = 0;
        check(
            api,
            (api.SessionGetInputCount)(h.session, &mut input_count),
            "input_count",
        )?;
        check(
            api,
            (api.SessionGetOutputCount)(h.session, &mut output_count),
            "output_count",
        )?;
        if input_count != 2 || output_count != 2 {
            return bail("encoder_io_count");
        }
        let mut alloc = null_mut();
        check(
            api,
            (api.GetAllocatorWithDefaultOptions)(&mut alloc),
            "default_allocator",
        )?;
        check(
            api,
            (api.CreateCpuMemoryInfo)(
                OrtAllocatorType::OrtDeviceAllocator,
                OrtMemType::OrtMemTypeDefault,
                &mut h.memory,
            ),
            "memory_info",
        )?;
        use ONNXTensorElementDataType::{
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT as Float,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 as Int32,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 as Int64,
        };
        check(
            api,
            (api.CreateTensorWithDataAsOrtValue)(
                h.memory,
                mel.as_mut_ptr().cast(),
                mel.len() * 4,
                shape.as_ptr(),
                shape.len(),
                Float,
                &mut h.inputs[0],
            ),
            "mel_tensor",
        )?;
        check(
            api,
            (api.CreateTensorWithDataAsOrtValue)(
                h.memory,
                (&mut frames as *mut i64).cast(),
                8,
                scalar_shape.as_ptr(),
                1,
                Int64,
                &mut h.inputs[1],
            ),
            "length_tensor",
        )?;
        let mut in_names = Vec::with_capacity(input_count);
        let mut in_values = Vec::with_capacity(input_count);
        for number in 0..input_count {
            let mut type_info = null_mut();
            check(
                api,
                (api.SessionGetInputTypeInfo)(h.session, number, &mut type_info),
                "model_input_type",
            )?;
            let mut tensor_info = null();
            let result = check(
                api,
                (api.CastTypeInfoToTensorInfo)(type_info, &mut tensor_info),
                "input_tensor_info",
            );
            let mut kind = ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
            let result = result.and_then(|()| {
                if tensor_info.is_null() {
                    return bail("model_input_not_tensor");
                }
                check(
                    api,
                    (api.GetTensorElementType)(tensor_info, &mut kind),
                    "input_element_type",
                )
            });
            (api.ReleaseTypeInfo)(type_info);
            result?;
            let selected = match kind {
                Float => h.inputs[0],
                Int64 => h.inputs[1],
                _ => return bail("unexpected_input_kind"),
            };
            if in_values.contains(&selected) {
                return bail("duplicate_input_kind");
            }
            in_values.push(selected);
            let mut name = null_mut();
            check(
                api,
                (api.SessionGetInputName)(h.session, number, alloc, &mut name),
                "input_name",
            )?;
            if name.is_null() {
                return bail("null_input_name");
            }
            in_names.push(CStr::from_ptr(name).to_owned());
            check(
                api,
                (api.AllocatorFree)(alloc, name.cast()),
                "free_input_name",
            )?;
        }
        let mut out_names = Vec::with_capacity(output_count);
        for number in 0..output_count {
            let mut name = null_mut();
            check(
                api,
                (api.SessionGetOutputName)(h.session, number, alloc, &mut name),
                "output_name",
            )?;
            if name.is_null() {
                return bail("null_output_name");
            }
            out_names.push(CStr::from_ptr(name).to_owned());
            check(
                api,
                (api.AllocatorFree)(alloc, name.cast()),
                "free_output_name",
            )?;
        }
        let in_names: Vec<_> = in_names.iter().map(|name| name.as_ptr()).collect();
        let in_values: Vec<_> = in_values
            .into_iter()
            .map(|value| value.cast_const())
            .collect();
        let out_names: Vec<_> = out_names.iter().map(|name| name.as_ptr()).collect();
        h.outputs.resize(output_count, null_mut());
        eprintln!("probe:stage run");
        let executed = check(
            api,
            (api.Run)(
                h.session,
                null(),
                in_names.as_ptr(),
                in_values.as_ptr(),
                input_count,
                out_names.as_ptr(),
                output_count,
                h.outputs.as_mut_ptr(),
            ),
            "encoder_run",
        );
        let mut profile_name = null_mut();
        check(
            api,
            (api.SessionEndProfiling)(h.session, alloc, &mut profile_name),
            "end_profile",
        )?;
        if profile_name.is_null() {
            return bail("profile_missing");
        }
        check(
            api,
            (api.AllocatorFree)(alloc, profile_name.cast()),
            "free_profile_name",
        )?;
        eprintln!("probe:profile-complete");
        executed?;
        let mut float_outputs = 0;
        for &value in &h.outputs {
            if value.is_null() {
                return bail("null_encoder_output");
            }
            let mut info = null_mut();
            check(
                api,
                (api.GetTensorTypeAndShape)(value, &mut info),
                "encoder_output_shape",
            )?;
            let mut kind = ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
            let mut count = 0;
            let meta = check(
                api,
                (api.GetTensorElementType)(info, &mut kind),
                "encoder_output_type",
            )
            .and_then(|()| {
                check(
                    api,
                    (api.GetTensorShapeElementCount)(info, &mut count),
                    "encoder_output_size",
                )
            });
            (api.ReleaseTensorTypeAndShapeInfo)(info);
            meta?;
            if !(1..=4_194_304).contains(&count) {
                return bail("encoder_output_budget");
            }
            let mut memory = null();
            check(
                api,
                (api.GetTensorMemoryInfo)(value, &mut memory),
                "output_memory_info",
            )?;
            if memory.is_null() {
                return bail("null_output_memory_info");
            }
            let mut device = OrtMemoryInfoDeviceType::OrtMemoryInfoDeviceType_GPU;
            (api.MemoryInfoGetDeviceType)(memory, &mut device);
            if device != OrtMemoryInfoDeviceType::OrtMemoryInfoDeviceType_CPU {
                return bail("non_host_encoder_output");
            }
            let mut data = null_mut();
            check(
                api,
                (api.GetTensorMutableData)(value, &mut data),
                "encoder_output_data",
            )?;
            if data.is_null() {
                return bail("null_encoder_output_data");
            }
            match kind {
                Float if data.cast::<f32>().is_aligned() => {
                    if !slice::from_raw_parts(data.cast::<f32>(), count)
                        .iter()
                        .all(|x| x.is_finite())
                    {
                        return bail("nonfinite_encoder_output");
                    }
                    float_outputs += 1;
                }
                Int64 if data.cast::<i64>().is_aligned() => {
                    if !slice::from_raw_parts(data.cast::<i64>(), count)
                        .iter()
                        .all(|x| *x >= 0)
                    {
                        return bail("invalid_encoder_output_length");
                    }
                }
                Int32 if data.cast::<i32>().is_aligned() => {
                    if !slice::from_raw_parts(data.cast::<i32>(), count)
                        .iter()
                        .all(|x| *x >= 0)
                    {
                        return bail("invalid_encoder_output_length");
                    }
                }
                _ => return bail("unexpected_encoder_output"),
            }
        }
        if float_outputs != 1 {
            return bail("no_float_encoder_output");
        }
        println!("probe:finite-outputs {output_count} {float_outputs}");
        Ok(())
    }
}

/// Run the isolated native probe through the C launcher.
///
/// # Safety
/// The launcher must supply `argc` live, NUL-terminated argument pointers in
/// `argv`. The ORT entrypoint must link to the verified runtime for this arm.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn probe_main(argc: c_int, argv: *const *const c_char) -> c_int {
    if !(argc == 2 || argc == 5) || argv.is_null() {
        return 64;
    }
    unsafe {
        let arg = |n| {
            let value = *argv.add(n);
            if value.is_null() {
                return bail("argv_null");
            }
            CStr::from_ptr(value)
                .to_str()
                .map_err(|_| "argv_utf8".to_owned())
        };
        let result = (|| {
            let base = OrtGetApiBase().as_ref().ok_or("api_base")?;
            let api = (base.GetApi)(24).as_ref().ok_or("api24")?;
            let info = (api.GetBuildInfoString)();
            if info.is_null() {
                return bail("build_info");
            }
            let version = (base.GetVersionString)();
            if version.is_null() {
                return bail("runtime_version");
            }
            eprintln!(
                "probe:version {}",
                CStr::from_ptr(version).to_string_lossy()
            );
            eprintln!("probe:native {}", CStr::from_ptr(info).to_string_lossy());
            if argc == 2 {
                if arg(1)? != "--abi-only" {
                    return bail("mode");
                }
                let mut options = null_mut();
                check(
                    api,
                    (api.CreateSessionOptions)(&mut options),
                    "options_probe",
                )?;
                (api.ReleaseSessionOptions)(options);
                return Ok(());
            }
            run(api, arg(1)?, arg(2)?, arg(3)?, arg(4)?)
        })();
        if let Err(stage) = result {
            eprintln!("probe:failed {stage}");
            return 1;
        }
    }
    0
}
