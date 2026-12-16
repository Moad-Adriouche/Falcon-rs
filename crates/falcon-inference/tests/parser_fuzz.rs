use falcon_inference::tool_calls::{parse_tool_calls, parse_tool_calls_offered};

fn next(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn tool_call_parser_never_panics_or_loops_on_mutated_corpus() {
    let seeds = [
        "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Guelmim\"}}</tool_call> done",
        "before {\"name\":\"get_time\",\"arguments\":\"{\\\"zone\\\":\\\"UTC\\\"}\"} after",
        "<tool_call>{\"name\":\"unknown\",\"arguments\":{}}</tool_call>",
        "{\"name\":\"get_weather\",\"arguments\":{\"nested\":{\"brace\":\"}\"}}}}",
    ];
    let alphabet: Vec<char> = "{}[]\"\\<>/tool_callnamearguments:,0123456789 \n\té🙂"
        .chars()
        .collect();
    let mut state = 0x544f_4f4c_5638_u64;

    for case in 0..1024 {
        let mut text: Vec<char> = seeds[case % seeds.len()].chars().collect();
        for _ in 0..12 {
            if text.is_empty() {
                break;
            }
            let at = (next(&mut state) as usize) % text.len();
            match next(&mut state) % 3 {
                0 => text[at] = alphabet[(next(&mut state) as usize) % alphabet.len()],
                1 => text.insert(at, alphabet[(next(&mut state) as usize) % alphabet.len()]),
                _ => {
                    text.remove(at);
                }
            }
        }
        let text: String = text.into_iter().collect();
        let result = std::panic::catch_unwind(|| {
            let _ = parse_tool_calls(&text);
            parse_tool_calls_offered(&text, &["get_weather", "get_time"])
        });
        assert!(result.is_ok(), "tool-call parser panicked on case {case}");
    }
}
