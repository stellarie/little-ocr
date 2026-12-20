/// UAX #50 vertical punctuation substitution table matching `little_ocr/v2/render.py`.
pub const VERTICAL_PUNCT_MAP: &[(char, char)] = &[
    ('ー', '丨'),
    ('（', '︵'),
    ('）', '︶'),
    ('「', '﹁'),
    ('」', '﹂'),
    ('『', '﹃'),
    ('』', '﹄'),
    ('【', '︻'),
    ('】', '︼'),
    ('〈', '︿'),
    ('〉', '﹀'),
    ('《', '︽'),
    ('》', '︾'),
    ('…', '⋮'),
    ('—', '︱'),
    ('〜', '︴'),
];

/// Substitute UAX #50 vertical punctuation variants when rendering vertical text.
#[inline]
pub fn map_vertical_punct(ch: char) -> char {
    for &(src, dst) in VERTICAL_PUNCT_MAP {
        if ch == src {
            return dst;
        }
    }
    ch
}
