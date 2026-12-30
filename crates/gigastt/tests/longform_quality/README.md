# Required RuLS stitch evaluation

Install the model and [RuLS corpus](../../../../docs/testing.md#load-soak-and-long-form-quality).
Run the entire Bash block from the
repository root. The final check catches even a filter that runs zero tests.
Unset `GIGASTT_LONGFORM_MAX_ITEMS` and `GIGASTT_LONGFORM_MIN_ITEM_SECS` first.

```bash
(
  set -o pipefail
  GIGASTT_LONGFORM_REQUIRED=1 cargo test --locked --release -p gigastt --test longform_quality -- \
    --ignored --exact test_longform_stitch_cost --nocapture --test-threads=1 2>&1 |
  awk '{print}
    /^RuLS scored / {n++}
    /^test result: ok\. 1 passed;/ {passed++}
    END {
      failed = (passed != 1 || n != 14)
      printf "expected=14 executed=%d skipped=%d failed=%d\n", n, 14-n, failed
      exit failed
    }'
)
```

The test pins the 1,000-entry manifest with references, checks WAV headers,
and requires the [14 scored runs](ruls-cases.txt)
in order. Nine other runs lack a word-safe baseline tiling and are excluded
from both paths. Totals count completed and unexecuted scored runs. The failure
count applies to the single aggregate gate.
