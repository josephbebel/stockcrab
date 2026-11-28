use std::error::Error;
use std::io;

use stockcrab::analysis::{Analyzer, SearchLimit};
use stockcrab::uci::UciEngine;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: analyze NETWORK.nnue 'FEN' [DEPTH]",
        )
    };
    let network = args.next().ok_or_else(usage)?;
    let fen = args
        .next()
        .ok_or_else(usage)?
        .into_string()
        .map_err(|_| usage())?;
    let depth = match args.next() {
        Some(arg) => arg.to_str().ok_or_else(usage)?.parse()?,
        None => 10,
    };
    if args.next().is_some() {
        return Err(usage().into());
    }

    let mut analyzer = Analyzer::new(network)?;
    let result = analyzer.analyze(&fen, SearchLimit::Depth(depth))?;
    if let Some(mv) = result.best_move {
        println!("Best move: {}", UciEngine::move_str(mv, false));
    } else {
        println!("No legal move");
    }
    println!("Score: {} ({:?})", result.score, result.score_bound);
    println!(
        "Depth: {} | Nodes: {} | Time: {:?}",
        result.depth, result.nodes, result.elapsed
    );
    let pv = result
        .principal_variation
        .iter()
        .map(|&mv| UciEngine::move_str(mv, false))
        .collect::<Vec<_>>()
        .join(" ");
    println!("PV: {pv}");
    Ok(())
}
