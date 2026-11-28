//! Install the default NNUE without starting the engine.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Duration;

use sha2::{Digest, Sha256};
use stockcrab::evaluate::EVAL_FILE_DEFAULT_NAME;
use tempfile::NamedTempFile;

const CHECKSUM: &str = env!("STOCKCRAB_NETWORK_SHA256");
const USAGE: &str = "Usage: stockcrab fetch-net [DIRECTORY]\n\
    Download the default NNUE from Stockfish and verify its SHA-256.\n\
    DIRECTORY defaults to the directory containing the executable.";

pub(super) fn run(
    mut args: impl Iterator<Item = std::ffi::OsString>,
) -> Result<(), Box<dyn std::error::Error>> {
    let directory = args.next();
    if args.next().is_some() {
        return Err(USAGE.into());
    }
    let directory = match directory {
        Some(arg) if arg == "--help" || arg == "-h" => {
            println!("{USAGE}");
            return Ok(());
        }
        Some(arg) => PathBuf::from(arg),
        None => std::env::current_exe()?
            .parent()
            .ok_or("cannot determine the executable directory")?
            .to_path_buf(),
    };
    let destination = directory.join(EVAL_FILE_DEFAULT_NAME);
    if verify_existing(&destination)? {
        println!("Already verified {}", destination.display());
        return Ok(());
    }

    let mut temporary = NamedTempFile::new_in(&directory).map_err(|e| {
        format!(
            "cannot create a temporary file in {}: {e}",
            directory.display()
        )
    })?;
    let url = format!("https://tests.stockfishchess.org/api/nn/{EVAL_FILE_DEFAULT_NAME}");
    let agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_global(Some(Duration::from_secs(1800)))
        .build()
        .new_agent();
    println!("Downloading {EVAL_FILE_DEFAULT_NAME} from Stockfish…");
    let mut response = agent.get(&url).call()?;
    io::copy(&mut response.body_mut().as_reader(), &mut temporary)?;
    if !checksum_matches(temporary.reopen()?)? {
        return Err(format!("download checksum mismatch for {EVAL_FILE_DEFAULT_NAME}").into());
    }

    match temporary.persist_noclobber(&destination) {
        Ok(_) => println!("Installed {}", destination.display()),
        Err(e) if e.error.kind() == io::ErrorKind::AlreadyExists => {
            // A concurrent invocation can finish downloading first.
            if !verify_existing(&destination)? {
                return Err(e.error.into());
            }
            println!("Already verified {}", destination.display());
        }
        Err(e) => {
            return Err(format!("cannot install {}: {}", destination.display(), e.error).into());
        }
    }
    Ok(())
}

fn verify_existing(path: &Path) -> io::Result<bool> {
    match File::open(path) {
        Ok(file) if checksum_matches(&file)? => Ok(true),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} failed SHA-256 verification. Move it aside or choose another directory.",
                path.display()
            ),
        )),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(io::Error::new(
            e.kind(),
            format!("cannot open {}: {e}", path.display()),
        )),
    }
}

fn checksum_matches(mut reader: impl Read) -> io::Result<bool> {
    let mut hasher = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    let mut hex = String::with_capacity(64);
    for byte in hasher.finalize() {
        write!(hex, "{byte:02x}").expect("writing to a String cannot fail");
    }
    Ok(hex.eq_ignore_ascii_case(CHECKSUM))
}
