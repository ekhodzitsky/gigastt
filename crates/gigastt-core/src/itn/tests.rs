use super::apply_itn;

#[test]
fn test_apply_itn_tens_plus_unit() {
    assert_eq!(apply_itn("двадцать один"), "21");
}

#[test]
fn test_apply_itn_compound_thousand() {
    assert_eq!(apply_itn("две тысячи двадцать"), "2020");
}

#[test]
fn test_apply_itn_sixty_thousand() {
    assert_eq!(apply_itn("шестьдесят тысяч"), "60000");
}

#[test]
fn test_apply_itn_hundred() {
    assert_eq!(apply_itn("сто"), "100");
}

#[test]
fn test_apply_itn_plain_words_unchanged() {
    assert_eq!(apply_itn("привет как дела"), "привет как дела");
}

#[test]
fn test_apply_itn_mixed_words_and_number() {
    assert_eq!(apply_itn("позвони на шестьдесят"), "позвони на 60");
}

#[test]
fn test_apply_itn_case_insensitive() {
    // Capitalized number-words still convert (lowercased for lookup).
    assert_eq!(apply_itn("Двадцать один"), "21");
}

#[test]
fn test_apply_itn_digit_group_merge() {
    // Adjacent short (<=3 char) digit groups merge: "сто двадцать три" is a
    // single compound (123), but two independent ≤3-digit runs join too.
    // "восемь девять пять" → 8 9 5 → all length 1 → merged "895".
    assert_eq!(apply_itn("восемь девять пять"), "895");
}

#[test]
fn test_apply_itn_trailing_unit_folds_into_running_total() {
    // The state machine folds a trailing unit into the running total, so
    // "шестьдесят тысяч пять" → 60000 + 5 = "60005" as ONE token (verified
    // against the Python reference _words_to_numbers).
    assert_eq!(apply_itn("шестьдесят тысяч пять"), "60005");
}

#[test]
fn test_apply_itn_long_digit_run_not_merged() {
    // A scale jump flushes into two digit tokens; the 4-char "1100" blocks
    // the run from merging, so they stay space-separated (verified against
    // the Python reference: ["1100", "200"]).
    assert_eq!(apply_itn("тысяча сто двести"), "1100 200");
}

#[test]
fn test_apply_itn_phrase_with_trailing_words() {
    // The end-to-end pipeline example: number run digitizes, words pass through.
    assert_eq!(
        apply_itn("шестьдесят тысяч тенге сколько будет стоить"),
        "60000 тенге сколько будет стоить"
    );
}

#[test]
fn test_apply_itn_empty_string() {
    assert_eq!(apply_itn(""), "");
}

#[test]
fn test_apply_itn_punctuation_passes_through() {
    // Non-number token with attached punctuation is unchanged.
    assert_eq!(apply_itn("привет, мир"), "привет, мир");
}

#[test]
fn test_apply_itn_keeps_zero_at_word_and_input_boundaries() {
    assert_eq!(
        apply_itn("Ноль\tрублей  нолём\nкопеек ноль"),
        "0 рублей 0 копеек 0"
    );
}

#[test]
fn test_apply_itn_resets_scales_between_compound_numbers() {
    assert_eq!(
        apply_itn("два миллиона три тысячи четыре и тысяча пять"),
        "2003004 и 1005"
    );
}

#[test]
fn test_apply_itn_long_token_blocks_merging_on_both_sides() {
    assert_eq!(
        apply_itn("11 два 3456 семь 089 и 12 003"),
        "11 2 3456 7 089 и 12003"
    );
}
