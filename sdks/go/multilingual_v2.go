package gigastt

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
)

// MultilingualV2ProtocolVersion is the separately negotiated conditioned
// native streaming dialect. NativeV4ProtocolVersion remains 1.4.
const MultilingualV2ProtocolVersion = "1.5"

// LanguageHint is a Multilingual-v2 conditioning expression, not a detected
// language. It accepts supported tags separated by hyphens; Dial validates
// explicit values even if constructed by conversion from a string.
type LanguageHint string

const (
	// LanguageHintServerDefault omits the selector and keeps the server's hint.
	LanguageHintServerDefault LanguageHint = ""
	// LanguageHintAuto explicitly requests the auto conditioning slot.
	LanguageHintAuto LanguageHint = "auto"
)

// ParseLanguageHint validates an explicit expression without changing its
// spelling. Use LanguageHintServerDefault instead to omit the hint.
func ParseLanguageHint(expression string) (LanguageHint, error) {
	if _, err := languageHintVector(expression); err != nil {
		return "", err
	}
	return LanguageHint(expression), nil
}

// Slot order from GigaAM Multilingual-v2 LanguageHint::TAGS. The remaining
// ten slots in the conditioning vector are reserved.
var multilingualV2Tags = [...]string{
	"auto", "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka", "hy", "ro", "tk", "az",
	"tg", "de", "it", "nl", "pl", "pt", "tt",
}

func languageHintVector(expression string) ([32]float32, error) {
	var vector [32]float32
	invalid := fmt.Errorf("gigastt: invalid Multilingual-v2 language hint")
	value := strings.TrimSpace(expression)
	if len(value) == 0 || len(value) > 128 {
		return vector, invalid
	}
	for i := range value {
		if value[i] >= 128 {
			return vector, invalid
		}
	}
	// Match the server's BTreeSet of lowercased raw spellings BEFORE
	// per-code trimming and alias expansion. The order does not affect counts.
	seen := make(map[string]bool)
	var counts [32]int
	total := 0
	for _, raw := range strings.Split(strings.ToLower(value), "-") {
		if seen[raw] {
			continue
		}
		seen[raw] = true
		code := strings.TrimSpace(raw)
		if code == "kz" {
			code = "kk"
		}
		slot := -1
		for i, tag := range multilingualV2Tags {
			if code == tag {
				slot = i
				break
			}
		}
		if slot < 0 {
			return vector, invalid
		}
		counts[slot]++
		total++
	}
	for i, count := range counts {
		vector[i] = float32(count) / float32(total)
	}
	return vector, nil
}

// LanguageConditioning describes the selected Multilingual-v2 hint. Vector
// contains the model's 32 float32 weights; it is not language detection.
type LanguageConditioning struct {
	Vector           []float32 `json:"vector"`
	SupportedTags    []string  `json:"supported_tags"`
	AliasKZ          string    `json:"alias_kz"`
	DetectedLanguage bool      `json:"detected_language"`
}

// UnmarshalJSON requires an actual numeric value in every vector slot and
// explicit detection metadata. encoding/json otherwise decodes null numeric
// elements and missing bools as zero values, hiding a malformed Ready.
func (c *LanguageConditioning) UnmarshalJSON(data []byte) error {
	var wire struct {
		Vector           []*float64 `json:"vector"`
		SupportedTags    []string   `json:"supported_tags"`
		AliasKZ          string     `json:"alias_kz"`
		DetectedLanguage *bool      `json:"detected_language"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	if len(wire.Vector) != 32 || wire.DetectedLanguage == nil {
		return fmt.Errorf("gigastt: malformed Multilingual-v2 language conditioning")
	}
	vector := make([]float32, 32)
	for i, value := range wire.Vector {
		if value == nil {
			return fmt.Errorf("gigastt: null Multilingual-v2 conditioning weight")
		}
		raw := *value
		rounded := float32(raw)
		// Validate the decoded wire number before rounding: a value just
		// above one can round to one, and a nonzero can round to zero.
		if math.IsNaN(raw) || math.IsInf(raw, 0) || math.Signbit(raw) || raw > 1 || (raw != 0 && rounded == 0) {
			return fmt.Errorf("gigastt: invalid Multilingual-v2 conditioning weight")
		}
		vector[i] = rounded
	}
	*c = LanguageConditioning{Vector: vector, SupportedTags: wire.SupportedTags, AliasKZ: wire.AliasKZ, DetectedLanguage: *wire.DetectedLanguage}
	return nil
}

// The released 1.5 Ready omits diarization, or can explicitly report false.
// The public Ready bool also decodes null as false, so check presence and
// type in the raw native envelope without changing older dialects.
func validMultilingualReadyWire(data []byte) bool {
	var wire struct {
		Diarization json.RawMessage `json:"diarization"`
	}
	return json.Unmarshal(data, &wire) == nil &&
		(wire.Diarization == nil || string(wire.Diarization) == "false")
}

// A malformed pre-Ready Error must not become a retry hint in the explicitly
// selected 1.5 dialect. Preserve the older dialects' decoding policy.
func decodeMultilingualHandshakeError(data []byte) (*ServerError, bool) {
	var wire struct {
		Code         *string         `json:"code"`
		Message      *string         `json:"message"`
		RetryAfterMS json.RawMessage `json:"retry_after_ms"`
	}
	if json.Unmarshal(data, &wire) != nil || wire.Code == nil || wire.Message == nil {
		return nil, false
	}
	var retryAfterMs *uint32
	if wire.RetryAfterMS != nil &&
		(json.Unmarshal(wire.RetryAfterMS, &retryAfterMs) != nil || retryAfterMs == nil) {
		return nil, false
	}
	return &ServerError{Code: *wire.Code, Message: *wire.Message, RetryAfterMs: retryAfterMs}, true
}

func matchesLanguageConditioning(got *LanguageConditioning, hint LanguageHint) bool {
	if got == nil || got.DetectedLanguage || got.AliasKZ != "kk" || len(got.Vector) != 32 || len(got.SupportedTags) != len(multilingualV2Tags) {
		return false
	}
	for i, tag := range multilingualV2Tags {
		if got.SupportedTags[i] != tag {
			return false
		}
	}
	var sum float64
	for i, weight := range got.Vector {
		if math.IsNaN(float64(weight)) || math.Signbit(float64(weight)) || weight > 1 || (i >= len(multilingualV2Tags) && math.Float32bits(weight) != 0) {
			return false
		}
		sum += float64(weight)
	}
	// The server divides integer slot counts by one positive total in
	// float32. For an omitted hint, allow the rounding of that normalized
	// vector instead of assuming its default is auto.
	if hint == LanguageHintServerDefault {
		return math.Abs(sum-1) <= math.Ldexp(1, -24)
	}
	want, err := languageHintVector(string(hint))
	if err != nil {
		return false
	}
	for i, weight := range want {
		if math.Float32bits(got.Vector[i]) != math.Float32bits(weight) {
			return false
		}
	}
	return true
}
