use std::env;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use icarus_core::{parse_decision, CharacterBundle, ParseDecisionOptions};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    run_cli(&args)
}

fn run_cli(args: &[String]) -> ExitCode {
    match args.first().map(String::as_str) {
        Some("bundle-info") => cmd_bundle_info(&args[1..]),
        Some("bundle-check") => cmd_bundle_check(&args[1..]),
        Some("parse-decision") => cmd_parse_decision(&args[1..]),
        _ => {
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    eprintln!("Icarus native runtime CLI");
    eprintln!("Usage:");
    eprintln!(
        "  icarus-cli bundle-info <characters_dir> <character_id> [--model <gguf>] [--lora <gguf>] [--json]"
    );
    eprintln!(
        "  icarus-cli bundle-check <characters_dir> <character_id> [--model <gguf>] [--lora <gguf>] [--json]"
    );
    eprintln!(
        "  icarus-cli parse-decision --event-id <id> [--character-id <cid>] [--request-file <path>] [--require-reply] [--no-jargon-check] [--raw <text> | --file <path>]"
    );
}

fn parse_bundle_args(args: &[String]) -> Result<(CharacterBundle, bool), String> {
    if args.len() < 2 {
        return Err("Expected <characters_dir> <character_id>".to_string());
    }
    let mut bundle = CharacterBundle::from_profile_dir(&args[0], &args[1]).discover_local_gguf();
    let mut as_json = false;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                bundle = bundle.with_model_gguf(&args[i + 1]);
                i += 2;
            }
            "--lora" if i + 1 < args.len() => {
                bundle = bundle.with_lora_gguf(&args[i + 1]);
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            flag => return Err(format!("Unknown or incomplete option: {flag}")),
        }
    }
    Ok((bundle, as_json))
}

fn cmd_bundle_info(args: &[String]) -> ExitCode {
    let (bundle, as_json) = match parse_bundle_args(args) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Error: {msg}");
            print_usage();
            return ExitCode::from(2);
        }
    };

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&bundle).expect("serialize bundle")
        );
        return ExitCode::SUCCESS;
    }

    println!("character_id: {}", bundle.character_id);
    println!("card:         {}", bundle.card_path.display());
    println!("log:          {}", bundle.log_path.display());
    println!("runtime_db:   {}", bundle.runtime_db_path.display());
    if let Some(model) = &bundle.model_gguf_path {
        println!("model_gguf:   {}", model.display());
    }
    if let Some(lora) = &bundle.lora_gguf_path {
        println!("lora_gguf:    {}", lora.display());
    }
    ExitCode::SUCCESS
}

fn cmd_bundle_check(args: &[String]) -> ExitCode {
    let (bundle, as_json) = match parse_bundle_args(args) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Error: {msg}");
            print_usage();
            return ExitCode::from(2);
        }
    };

    let report = bundle.validate();
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("serialize report")
        );
    } else {
        println!(
            "bundle {}: {}",
            report.character_id,
            if report.valid { "VALID" } else { "INVALID" }
        );
        for err in &report.errors {
            eprintln!("  [ERROR] {err}");
        }
        for warn in &report.warnings {
            eprintln!("  [WARN]  {warn}");
        }
    }

    if report.valid {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn cmd_parse_decision(args: &[String]) -> ExitCode {
    let mut event_id: Option<String> = None;
    let mut character_id: Option<String> = None;
    let mut raw_input: Option<String> = None;
    let mut file_path: Option<String> = None;
    let mut request_path: Option<String> = None;
    let mut require_reply = false;
    let mut check_jargon = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--event-id" if i + 1 < args.len() => {
                event_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--character-id" if i + 1 < args.len() => {
                character_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--raw" if i + 1 < args.len() => {
                raw_input = Some(args[i + 1].clone());
                i += 2;
            }
            "--file" if i + 1 < args.len() => {
                file_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--request-file" if i + 1 < args.len() => {
                request_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--require-reply" => {
                require_reply = true;
                i += 1;
            }
            "--no-jargon-check" => {
                check_jargon = false;
                i += 1;
            }
            flag => {
                eprintln!("Error: Unknown or incomplete option: {flag}");
                print_usage();
                return ExitCode::from(2);
            }
        }
    }

    let Some(expected_event_id) = event_id else {
        eprintln!("Error: --event-id is required");
        print_usage();
        return ExitCode::from(2);
    };

    let raw = if let Some(text) = raw_input {
        text
    } else if let Some(path) = file_path {
        match fs::read_to_string(&path) {
            Ok(content) => content,
            Err(err) => {
                eprintln!("Error reading {path}: {err}");
                return ExitCode::from(1);
            }
        }
    } else {
        let mut buf = String::new();
        if let Err(err) = io::stdin().read_to_string(&mut buf) {
            eprintln!("Error reading stdin: {err}");
            return ExitCode::from(1);
        }
        buf
    };

    let mut opts = ParseDecisionOptions::new(&expected_event_id);
    opts.character_id = character_id.as_deref();
    opts.check_jargon = check_jargon;
    opts.require_reply = require_reply;
    let request_value = if let Some(path) = request_path {
        match fs::read_to_string(&path)
            .and_then(|content| serde_json::from_str(&content).map_err(io::Error::other))
        {
            Ok(value) => Some(value),
            Err(err) => {
                eprintln!("Error reading pending request {path}: {err}");
                return ExitCode::from(1);
            }
        }
    } else {
        None
    };
    opts.request_payload = request_value.as_ref();

    let outcome = parse_decision(&raw, &opts);
    println!(
        "{}",
        serde_json::to_string_pretty(&outcome).expect("serialize outcome")
    );

    if outcome.is_valid() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parse_decision_returns_success_for_valid_raw() {
        let args = vec![
            "parse-decision".to_string(),
            "--event-id".to_string(),
            "evt_cli_1".to_string(),
            "--character-id".to_string(),
            "talia".to_string(),
            "--raw".to_string(),
            "{\"id\":\"evt_cli_1\",\"action\":\"Listens.\"}".to_string(),
        ];
        assert_eq!(run_cli(&args), ExitCode::SUCCESS);
    }

    #[test]
    fn cli_parse_decision_returns_failure_for_invalid_raw() {
        let args = vec![
            "parse-decision".to_string(),
            "--event-id".to_string(),
            "evt_cli_2".to_string(),
            "--raw".to_string(),
            "{\"id\":\"wrong\"}".to_string(),
        ];
        assert_eq!(run_cli(&args), ExitCode::from(1));
    }
}
