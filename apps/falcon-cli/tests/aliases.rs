//! Alias commands parse (D-15). Runs the built `falcon` binary
//! with `--help` so nothing loads a model or touches the API.

use std::process::Command;

fn falcon() -> Command {
    Command::new(env!("CARGO_BIN_EXE_falcon"))
}

fn help_output(args: &[&str]) -> String {
    let out = falcon()
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"));
    assert!(
        out.status.success(),
        "falcon {args:?} exited {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("falcon help is UTF-8")
}

#[test]
fn top_level_help_lists_aliases() {
    let help = help_output(&["--help"]);
    for alias in [
        "load", "unload", "list", "inspect", "estimate", "mem", "sched",
    ] {
        assert!(help.contains(alias), "--help does not list '{alias}'");
    }
    // The extra spellings show up too.
    assert!(help.contains("ls"));
    assert!(help.contains("info"));
}

#[test]
fn alias_help_pages_parse() {
    for args in [
        ["load", "--help"],
        ["unload", "--help"],
        ["list", "--help"],
        ["ls", "--help"],
        ["inspect", "--help"],
        ["info", "--help"],
        ["estimate", "--help"],
        ["mem", "--help"],
        ["sched", "--help"],
    ] {
        help_output(&args);
    }
}

#[test]
fn long_forms_still_parse() {
    for args in [
        ["models", "load", "--help"],
        ["models", "unload", "--help"],
        ["models", "list", "--help"],
        ["models", "inspect", "--help"],
        ["memory", "estimate", "--help"],
        ["memory", "status", "--help"],
        ["scheduler", "status", "--help"],
    ] {
        help_output(&args);
    }
}
