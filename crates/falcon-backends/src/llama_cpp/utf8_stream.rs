//! Incremental UTF-8 decoding for token pieces.
//!
//! A token piece is raw bytes, and a multi-byte character can be
//! split across two tokens: byte-level vocabularies do this all
//! the time with Arabic, accented Latin, and emoji. Decoding each
//! piece on its own with `String::from_utf8_lossy` turns every
//! half of such a character into a replacement character, so the
//! streamed text comes out corrupted even though the model
//! produced the right bytes.
//!
//! This decoder keeps the bytes of an unfinished character until
//! the next piece completes it. Only complete text is emitted.
//! Bytes that can never be part of a valid character are replaced
//! at once, and a character still unfinished at `flush` becomes
//! one replacement character. Together that matches decoding the
//! whole byte stream with `from_utf8_lossy` in one go, which the
//! tests below check case by case.

/// Holds the tail of a character that is not complete yet.
/// At most three bytes are ever held: a valid prefix of a
/// four-byte character.
#[derive(Debug, Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one token piece and return the text it completes.
    /// The result is empty when the piece only carries the first
    /// bytes of a character; those bytes wait for the next piece.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        // Bytes before `start` are decoded and dropped at the end.
        // Walking a cursor instead of draining per character keeps
        // a piece full of invalid bytes linear, not quadratic.
        let mut start = 0;
        loop {
            match std::str::from_utf8(&self.pending[start..]) {
                Ok(text) => {
                    out.push_str(text);
                    start = self.pending.len();
                    break;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    let head = &self.pending[start..start + valid];
                    // `valid_up_to` is a character boundary by
                    // definition, so this cannot fail.
                    out.push_str(std::str::from_utf8(head).unwrap());
                    match error.error_len() {
                        // Truly invalid bytes: one replacement
                        // character for the invalid run, exactly
                        // as `from_utf8_lossy` would emit, then
                        // keep decoding what follows.
                        Some(len) => {
                            out.push('\u{fffd}');
                            start += valid + len;
                        }
                        // The tail could still become a valid
                        // character once more bytes arrive. Hold
                        // it instead of guessing.
                        None => {
                            start += valid;
                            break;
                        }
                    }
                }
            }
        }
        self.pending.drain(..start);
        out
    }

    /// End of stream: whatever is still held can never complete,
    /// so it becomes one replacement character, matching
    /// `from_utf8_lossy` on the whole stream. Flushing an empty
    /// decoder, or flushing twice, returns an empty string.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        // `pending` only ever holds an unfinished character (see
        // `push`), so the lossy decode is a single replacement
        // character, not one per held byte.
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::Utf8StreamDecoder;

    /// Feed pieces one by one and collect everything emitted,
    /// including the final flush.
    fn decode(pieces: &[&[u8]]) -> String {
        let mut decoder = Utf8StreamDecoder::new();
        let mut out = String::new();
        for piece in pieces {
            out.push_str(&decoder.push(piece));
        }
        out.push_str(&decoder.flush());
        out
    }

    #[test]
    fn ascii_passes_through_unchanged() {
        let mut decoder = Utf8StreamDecoder::new();
        assert_eq!(decoder.push(b"Hel"), "Hel");
        assert_eq!(decoder.push(b"lo, "), "lo, ");
        assert_eq!(decoder.push(b"world"), "world");
        assert_eq!(decoder.flush(), "");
    }

    #[test]
    fn arabic_word_split_at_every_byte_boundary() {
        // Four letters, two bytes each: every split point cuts a
        // letter in half somewhere except the ends.
        let word = "سلام";
        let bytes = word.as_bytes();
        for split in 0..=bytes.len() {
            assert_eq!(
                decode(&[&bytes[..split], &bytes[split..]]),
                word,
                "split at byte {split}"
            );
        }
        // One byte per token, the worst case.
        let pieces: Vec<&[u8]> = bytes.chunks(1).collect();
        assert_eq!(decode(&pieces), word);
    }

    #[test]
    fn emoji_and_accents_split_across_pieces() {
        let text = "café 🦊";
        let bytes = text.as_bytes();
        for split in 0..=bytes.len() {
            assert_eq!(
                decode(&[&bytes[..split], &bytes[split..]]),
                text,
                "split at byte {split}"
            );
        }
        // The first half of the fox emits nothing on its own; the
        // character appears whole once the rest arrives.
        let fox = "🦊".as_bytes();
        let mut decoder = Utf8StreamDecoder::new();
        assert_eq!(decoder.push(&fox[..2]), "");
        assert_eq!(decoder.push(&fox[2..]), "🦊");
        assert_eq!(decoder.flush(), "");
    }

    #[test]
    fn invalid_bytes_become_one_replacement_each() {
        // Emitted at once, not held: 0xFF can never start a
        // character, so waiting would only delay the text.
        let mut decoder = Utf8StreamDecoder::new();
        assert_eq!(decoder.push(&[b'a', 0xFF, b'b']), "a\u{fffd}b");
        assert_eq!(decoder.flush(), "");
        // A lead byte followed by something that is not a
        // continuation byte is invalid as a pair.
        assert_eq!(decode(&[&[0xC3], b"("]), "\u{fffd}(");
    }

    #[test]
    fn incomplete_character_flushes_as_one_replacement() {
        let mut decoder = Utf8StreamDecoder::new();
        // First two bytes of a three-byte character.
        assert_eq!(decoder.push(&[0xE2, 0x82]), "");
        assert_eq!(decoder.flush(), "\u{fffd}");
        // A second flush has nothing left to say.
        assert_eq!(decoder.flush(), "");
    }

    #[test]
    fn empty_pieces_do_not_disturb_a_split_character() {
        let bytes = "سلام".as_bytes();
        assert_eq!(decode(&[&bytes[..1], b"", &bytes[1..]]), "سلام");
    }

    #[test]
    fn byte_by_byte_matches_lossy_decode_of_the_whole_stream() {
        // The contract: however the bytes are chopped into token
        // pieces, the emitted text equals `from_utf8_lossy` over
        // all of them at once. The invalid cases cover an
        // overlong encoding, a surrogate, a value past U+10FFFF,
        // and tails that never complete.
        let cases: Vec<&[u8]> = vec![
            b"plain ascii",
            "سلام 🦊 café".as_bytes(),
            &[0xFF, 0xFE],
            &[0xC3, 0x28],
            &[0xC0, 0xAF],
            &[0xED, 0xA0, 0x80],
            &[0xF4, 0x90, 0x80, 0x80],
            &[0xE2, 0x82],
            &[0x61, 0xC2],
            &[0xE2, 0x82, 0x28],
            &[0xF0, 0x9F, 0xA6],
        ];
        for case in cases {
            let pieces: Vec<&[u8]> = case.chunks(1).collect();
            assert_eq!(
                decode(&pieces),
                String::from_utf8_lossy(case),
                "case {case:02X?}"
            );
            // And as a single piece.
            assert_eq!(decode(&[case]), String::from_utf8_lossy(case));
        }
    }
}
