use std::env;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use icarus_core::{parse_decision, validate_somatic_map, CharacterBundle, ParseDecisionOptions};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    run_cli(&args)
}

fn run_cli(args: &[String]) -> ExitCode {
    match args.first().map(String::as_str) {
        Some("bundle-info") => cmd_bundle_info(&args[1..]),
        Some("bundle-check") => cmd_bundle_check(&args[1..]),
        Some("parse-decision") => cmd_parse_decision(&args[1..]),
        Some("validate-somatic") => cmd_validate_somatic(&args[1..]),
        Some("--help" | "-h" | "help") => {
            print_usage();
            ExitCode::SUCCESS
        }
        _ => {
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    eprintln!("Icarus native portable runtime CLI");
    eprintln!("Usage:");
    eprintln!(
        "  icarus-cli bundle-info <characters_dir> <character_id> [--model <gguf>] [--lora <gguf>] [--json]"
    );
    eprintln!(
        "  icarus-cli bundle-check <characters_dir> <character_id> [--model <gguf>] [--lora <gguf>] [--json]"
    );
    eprintln!(
        "  icarus-cli parse-decision --event-id <id> [--character-id <cid>] [--request-file <path>] [--identity-anchor-file <path>] [--require-reply] [--allow-missing-body-check] [--no-jargon-check] [--raw <text> | --file <path>]"
    );
    eprintln!("  icarus-cli validate-somatic [--raw <json> | --file <path>]");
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
        if let Some(cid) = &report.card_character_id {
            println!("  card_character_id: {cid}");
        }
        if let Some(lid) = &report.log_character_id {
            println!("  log_character_id:  {lid}");
        }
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

fn read_json_file(path: &str) -> Result<serde_json::Value, String> {
    let content = fs::read_to_string(path).map_err(|err| format!("reading {path}: {err}"))?;
    serde_json::from_str(&content).map_err(|err| format!("parsing JSON in {path}: {err}"))
}

fn read_raw_input(raw_input: Option<String>, file_path: Option<String>) -> Result<String, String> {
    if let Some(text) = raw_input {
        return Ok(text);
    }
    if let Some(path) = file_path {
        return fs::read_to_string(&path).map_err(|err| format!("reading {path}: {err}"));
    }
    let mut buf = String::new();
    io::stdin()
        .read_to_string(&mut buf)
        .map_err(|err| format!("reading stdin: {err}"))?;
    Ok(buf)
}

fn cmd_parse_decision(args: &[String]) -> ExitCode {
    let mut event_id: Option<String> = None;
    let mut character_id: Option<String> = None;
    let mut raw_input: Option<String> = None;
    let mut file_path: Option<String> = None;
    let mut request_path: Option<String> = None;
    let mut anchor_path: Option<String> = None;
    let mut require_reply = false;
    let mut require_body_check = true;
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
            "--identity-anchor-file" if i + 1 < args.len() => {
                anchor_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--require-reply" => {
                require_reply = true;
                i += 1;
            }
            "--allow-missing-body-check" => {
                require_body_check = false;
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

    let raw = match read_raw_input(raw_input, file_path) {
        Ok(text) => text,
        Err(msg) => {
            eprintln!("Error {msg}");
            return ExitCode::from(1);
        }
    };

    let request_value = match request_path.as_deref() {
        Some(path) => match read_json_file(path) {
            Ok(v) => Some(v),
            Err(msg) => {
                eprintln!("Error {msg}");
                return ExitCode::from(1);
            }
        },
        None => None,
    };

    let anchor_value = match anchor_path.as_deref() {
        Some(path) => match read_json_file(path) {
            Ok(v) => Some(v),
            Err(msg) => {
                eprintln!("Error {msg}");
                return ExitCode::from(1);
            }
        },
        None => None,
    };

    let mut opts = ParseDecisionOptions::new(&expected_event_id);
    opts.character_id = character_id.as_deref();
    opts.check_jargon = check_jargon;
    opts.require_reply = require_reply;
    opts.require_body_check = require_body_check;
    opts.request_payload = request_value.as_ref();
    opts.identity_anchor = anchor_value.as_ref();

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

fn cmd_validate_somatic(args: &[String]) -> ExitCode {
    let mut raw_input: Option<String> = None;
    let mut file_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--raw" if i + 1 < args.len() => {
                raw_input = Some(args[i + 1].clone());
                i += 2;
            }
            "--file" if i + 1 < args.len() => {
                file_path = Some(args[i + 1].clone());
                i += 2;
            }
            flag => {
                eprintln!("Error: Unknown or incomplete option: {flag}");
                print_usage();
                return ExitCode::from(2);
            }
        }
    }

    let raw = match read_raw_input(raw_input, file_path) {
        Ok(text) => text,
        Err(msg) => {
            eprintln!("Error {msg}");
            return ExitCode::from(1);
        }
    };

    let value: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("Error parsing somatic_map JSON: {err}");
            return ExitCode::from(1);
        }
    };

    let issues = validate_somatic_map(&value);
    let report = serde_json::json!({
        "valid": issues.is_empty(),
        "issues": issues,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("serialize report")
    );

    if issues.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use icarus_core::{GGUF_MAGIC, SQLITE3_MAGIC};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn cli_parse_decision_returns_success_for_valid_raw() {
        let args = vec![
            "parse-decision".to_string(),
            "--event-id".to_string(),
            "evt_cli_1".to_string(),
            "--character-id".to_string(),
            "maren".to_string(),
            "--raw".to_string(),
            "{\"id\":\"evt_cli_1\",\"body_check\":{\"ate\":false,\"slept\":false,\"sensation\":\"none\"},\"action\":\"Listens.\"}".to_string(),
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

    #[test]
    fn cli_validate_somatic_checks_regions_and_intensities() {
        let ok_args = vec![
            "validate-somatic".to_string(),
            "--raw".to_string(),
            "{\"left_hand\":{\"warmth\":45},\"skin\":{\"chills\":20}}".to_string(),
        ];
        assert_eq!(run_cli(&ok_args), ExitCode::SUCCESS);

        let bad_args = vec![
            "validate-somatic".to_string(),
            "--raw".to_string(),
            "{\"left_skin\":{\"chills\":20}}".to_string(),
        ];
        assert_eq!(run_cli(&bad_args), ExitCode::from(1));
    }

    #[test]
    fn cli_bundle_check_validates_on_disk_bundle() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("icarus_cli_bundle_{}_{nanos}", std::process::id()));
        let char_dir = root.join("maren");
        fs::create_dir_all(&char_dir).expect("create dir");
        fs::write(char_dir.join("character.yaml"), "character_id: maren\n").expect("card");
        fs::write(char_dir.join("character_log.yaml"), "character_id: maren\n").expect("log");
        let mut db = Vec::from(SQLITE3_MAGIC.as_slice());
        db.extend_from_slice(&[0u8; 32]);
        fs::write(char_dir.join("runtime.sqlite3"), db).expect("db");
        let mut gguf = Vec::from(GGUF_MAGIC.as_slice());
        gguf.extend_from_slice(&[3, 0, 0, 0]);
        fs::write(char_dir.join("model.gguf"), gguf).expect("gguf");

        let args = vec![
            "bundle-check".to_string(),
            root.to_str().unwrap().to_string(),
            "maren".to_string(),
            "--json".to_string(),
        ];
        assert_eq!(run_cli(&args), ExitCode::SUCCESS);

        let _ = fs::remove_dir_all(&root);
    }
}
