//! Verified decoder package and distribution notice identities.

pub(crate) struct Package {
    pub name: &'static str,
    pub title: &'static str,
    pub version: &'static str,
    pub checksum: &'static str,
    pub notices: &'static [(&'static str, &'static str)],
    pub required: bool,
}

pub(crate) const PACKAGES: [Package; 3] = [
    Package {
        name: "opura",
        title: "Opura",
        version: "0.2.14",
        checksum: "06d03801685d383d92351626f5fa7349547776be1c6ac29a63741a9e60a4fe4c",
        notices: &[
            (
                "LICENSE",
                "36a17a657e71cac2a86e46bea3957b3a3fac4ada2e3c918de4d2253b2b52db12",
            ),
            (
                "THIRD_PARTY_NOTICES.md",
                "7e382e1c7dcc128a693f4b5fb9d82b93828864f05d29fb5db548b5edb2457e57",
            ),
        ],
        required: true,
    },
    Package {
        name: "syom",
        title: "Syom",
        version: "0.10.3",
        checksum: "38d60edf8102a376deb2c2d673dafdb5ca0d40a7ffe7ae38958da9ffba3e6d40",
        notices: &[
            (
                "LICENSE",
                "a708941648b86e87f6952dd0c3c95d68cfdb3eded139b6e7ac2a3fc822a815c4",
            ),
            (
                "NOTICE",
                "805cbd0fec63300eae0ae840b9b2d901b864582d78365b69579a469c406982aa",
            ),
        ],
        required: false,
    },
    Package {
        name: "unlace",
        title: "Unlace",
        version: "0.2.5",
        checksum: "95fc2300ef6cc68a2353b4d34ad1965c5445360e4eac5c9c6db34bca9eaf226b",
        notices: &[(
            "LICENSE",
            "6fe69a291ac51ce0bd3e3db5bdac713a2546071508a7ee6eb012397c83587f3a",
        )],
        required: false,
    },
];
