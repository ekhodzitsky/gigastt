use super::*;

#[test]
fn test_parse_execution_provider_names() {
    use ExecutionProviderChoice::*;
    for (input, expected) in [
        ("auto", Auto),
        ("CPU", Cpu),
        ("coreml", Coreml),
        ("cuda", Cuda),
    ] {
        assert_eq!(ExecutionProviderChoice::parse(input).unwrap(), expected);
        assert_eq!(expected.as_str(), input.to_ascii_lowercase());
    }
    assert!(ExecutionProviderChoice::parse("vulkan").is_err());
}

#[test]
fn test_auto_may_fall_back_and_exact_may_not() {
    assert_eq!(
        bind_after_primary_failure(ExecutionProviderChoice::Auto),
        Ok("cpu")
    );
    assert!(bind_after_primary_failure(ExecutionProviderChoice::Coreml).is_err());
    assert!(bind_after_primary_failure(ExecutionProviderChoice::Cuda).is_err());
    assert!(bind_after_primary_failure(ExecutionProviderChoice::Cpu).is_err());
}

#[test]
fn test_exact_cpu_binds_cpu() {
    assert_eq!(
        resolve_ort_provider(ExecutionProviderChoice::Cpu).unwrap(),
        BoundProvider::Cpu
    );
    assert_eq!(BoundProvider::Cpu.as_str(), "cpu");
}

#[test]
fn test_exact_unavailable_provider_fails() {
    for (choice, compiled) in [
        (ExecutionProviderChoice::Coreml, cfg!(feature = "coreml")),
        (ExecutionProviderChoice::Cuda, cfg!(feature = "cuda")),
    ] {
        let result = resolve_ort_provider(choice);
        if compiled {
            assert_eq!(result.map(|p| p.as_str()), Ok(choice.as_str()));
        } else {
            let name = choice.as_str();
            let message = format!(
                "execution provider '{name}' was requested but this build does not include it (rebuild with --features {name}, or use auto/cpu)"
            );
            assert_eq!(result, Err(message));
        }
    }
}
