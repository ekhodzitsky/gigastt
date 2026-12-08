use std::ffi::OsStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AudioGroup {
    Decode,
    Resample,
}

impl AudioGroup {
    pub(super) fn parse(selection: Option<&OsStr>) -> Result<Self, &'static str> {
        match selection {
            None => Ok(Self::Decode),
            Some(value) if value == "decode" => Ok(Self::Decode),
            Some(value) if value == "resample" => Ok(Self::Resample),
            Some(_) => Err("invalid GIGASTT_BENCH_GROUP: expected decode or resample"),
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn test_manual_invocation_defaults_to_decode() {
        assert_eq!(
            super::AudioGroup::parse(None),
            Ok(super::AudioGroup::Decode)
        );
    }

    #[test]
    fn test_explicit_decode_selects_only_decode() {
        assert_eq!(
            super::AudioGroup::parse(Some(std::ffi::OsStr::new("decode"))),
            Ok(super::AudioGroup::Decode)
        );
    }

    #[test]
    fn test_explicit_resample_selects_only_resample() {
        assert_eq!(
            super::AudioGroup::parse(Some(std::ffi::OsStr::new("resample"))),
            Ok(super::AudioGroup::Resample)
        );
    }

    #[test]
    fn test_invalid_or_combined_group_fails_closed() {
        for input in [
            "",
            "Decode",
            "all",
            "decode,resample",
            "decode decode",
            "resample,resample",
        ] {
            assert!(
                super::AudioGroup::parse(Some(std::ffi::OsStr::new(input))).is_err(),
                "{input:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_non_unicode_group_is_rejected() {
        use std::os::unix::ffi::OsStrExt;
        assert!(super::AudioGroup::parse(Some(std::ffi::OsStr::from_bytes(b"\xff"))).is_err());
    }
}
