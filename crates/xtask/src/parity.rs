use std::process::{Command, ExitCode};

macro_rules! parity_shapes {
    ($($name:literal => $feature:literal,)+) => {
        const SHAPES: &[(&str, &str)] = &[$(($name, $feature)),+];
    };
}
include!("../../../tests/parity_shapes.rs");

pub fn run(shape: &str) -> ExitCode {
    if shape == "list" {
        for (name, feature) in SHAPES {
            println!("{name:12} {feature}");
        }
        return ExitCode::SUCCESS;
    }
    let mut count = 0;
    for &(name, feature) in SHAPES {
        if shape != "all" && shape != name && shape != feature {
            continue;
        }
        eprintln!("Checking {name} ({feature})");
        let output = Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
            .args([
                "test",
                "--locked",
                "--profile",
                "parity",
                "-p",
                "attic-protocol",
                "--test",
                "yaneuraou_parity",
                "--no-default-features",
                "--features",
                &format!("{feature},yo10,ref_check_time"),
                "--",
                "--exact",
                "search_matches_yaneuraou_10_synthetic",
                "--color",
                "never",
                "--format",
                "pretty",
            ])
            .output()
            .expect("start cargo test");
        // Rust's test harness also exits successfully when a filter selects zero tests.
        let stdout = String::from_utf8_lossy(&output.stdout);
        if !output.status.success()
            || !stdout.contains("test search_matches_yaneuraou_10_synthetic ... ok")
        {
            eprint!("{}{stdout}", String::from_utf8_lossy(&output.stderr));
            eprintln!("Parity failed: {name}");
            return ExitCode::FAILURE;
        }
        println!("{name}: {PARITY_POSITIONS}/{PARITY_POSITIONS} positions matched");
        count += 1;
    }
    if count == 0 {
        eprintln!("Unknown shape {shape}. Run cargo parity list.");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
