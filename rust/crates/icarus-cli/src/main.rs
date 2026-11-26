use std::env;
use std::process::ExitCode;

use icarus_core::CharacterBundle;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("bundle-info") if args.len() >= 3 => {
            let bundle = CharacterBundle::from_profile_dir(&args[1], &args[2]);
            println!("character_id: {}", bundle.character_id);
            println!("card:         {}", bundle.card_path.display());
            println!("log:          {}", bundle.log_path.display());
            println!("runtime_db:   {}", bundle.runtime_db_path.display());
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!("Icarus native runtime CLI");
            eprintln!("Usage:");
            eprintln!("  icarus-cli bundle-info <characters_dir> <character_id>");
            ExitCode::from(2)
        }
    }
}
