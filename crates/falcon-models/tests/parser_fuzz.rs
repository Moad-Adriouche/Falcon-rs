use std::io::Write;

use falcon_models::gguf::read_gguf_header;

fn next(state: &mut u64) -> u64 {
    // Deterministic xorshift: the same corpus runs everywhere.
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn write_case(bytes: &[u8]) -> tempfile::NamedTempFile {
    let mut file = tempfile::NamedTempFile::new().expect("temp file");
    file.write_all(bytes).expect("write fuzz case");
    file
}

#[test]
fn gguf_header_parser_never_panics_on_mutated_corpus() {
    let mut seed = 0x4641_4c43_4f4e_5638_u64;
    let mut valid = Vec::new();
    valid.extend_from_slice(b"GGUF");
    valid.extend_from_slice(&3_u32.to_le_bytes());
    valid.extend_from_slice(&0_u64.to_le_bytes());
    valid.extend_from_slice(&0_u64.to_le_bytes());
    valid.resize(64, 0);

    for case in 0..512 {
        let mut bytes = valid.clone();
        match case % 4 {
            0 => bytes.truncate((next(&mut seed) as usize) % (bytes.len() + 1)),
            1 => {
                for _ in 0..8 {
                    let at = (next(&mut seed) as usize) % bytes.len();
                    bytes[at] = next(&mut seed) as u8;
                }
            }
            2 => {
                let extra = (next(&mut seed) as usize) % 256;
                bytes.extend((0..extra).map(|_| next(&mut seed) as u8));
            }
            _ => {
                bytes = (0..((next(&mut seed) as usize) % 256))
                    .map(|_| next(&mut seed) as u8)
                    .collect();
            }
        }
        let file = write_case(&bytes);
        let result = std::panic::catch_unwind(|| read_gguf_header(file.path()));
        assert!(result.is_ok(), "GGUF parser panicked on case {case}");
    }
}
