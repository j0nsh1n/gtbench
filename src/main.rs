use gtbench::harness::Failure;
use std::process::ExitCode;

fn main() -> ExitCode {
    match gtbench::cli::main(std::env::args_os().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("gtbench: {failure}");
            ExitCode::from(match failure {
                Failure::Check(_) => 1,
                Failure::Input(_) => 2,
            })
        }
    }
}
