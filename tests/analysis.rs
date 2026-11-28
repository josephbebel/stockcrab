mod common;

use std::io::ErrorKind;
use std::path::Path;
use std::time::Duration;

use stockcrab::analysis::{AnalysisError, Analyzer, Score, SearchLimit};
use stockcrab::evaluate::EVAL_FILE_DEFAULT_NAME;
use stockcrab::position::Position;
use stockcrab::uci::START_FEN;

#[test]
fn explicit_network_errors_are_returned_to_the_caller() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join(EVAL_FILE_DEFAULT_NAME);
    assert!(matches!(
        Analyzer::new(&path),
        Err(AnalysisError::Network { path: failed, source })
            if failed == path && source.kind() == ErrorKind::NotFound
    ));

    std::fs::write(&path, b"not a network").unwrap();
    assert!(matches!(
        Analyzer::new(&path),
        Err(AnalysisError::Network { source, .. }) if source.kind() == ErrorKind::InvalidData
    ));
}

#[test]
fn reusable_analyzer_returns_typed_lines_and_handles_terminal_positions() {
    let path = Path::new(EVAL_FILE_DEFAULT_NAME);
    let beside_exe = std::env::current_exe().unwrap().with_file_name(path);
    let path = if path.is_file() { path } else { &beside_exe };
    if !path.is_file() {
        common::network_missing(
            "reusable_analyzer_returns_typed_lines_and_handles_terminal_positions",
        );
        return;
    }

    let mut analyzer = Analyzer::new(path).unwrap();
    let fen960 = "4k3/8/8/8/8/8/8/1R1K2R1 w GB - 0 1";
    let mut position = Position::from_fen(fen960, true).unwrap();
    let result = analyzer
        .analyze_position(&position, SearchLimit::Depth(3))
        .unwrap();
    assert_eq!(position.fen(), fen960);
    assert!(result.best_move.is_some());
    assert_eq!(
        result.best_move,
        result.principal_variation.first().copied()
    );
    for mv in result.principal_variation {
        assert!(
            position.do_move_owned(mv),
            "illegal Chess960 PV move: {mv:?}"
        );
    }

    assert!(matches!(
        analyzer.analyze("bad FEN", SearchLimit::Depth(2)),
        Err(AnalysisError::Position(_))
    ));
    for limit in [
        SearchLimit::Depth(0),
        SearchLimit::Depth(u16::MAX),
        SearchLimit::Nodes(0),
        SearchLimit::Time(Duration::from_micros(1)),
        SearchLimit::Time(Duration::MAX),
    ] {
        assert!(matches!(
            analyzer.analyze(START_FEN, limit),
            Err(AnalysisError::InvalidLimit(rejected)) if rejected == limit
        ));
    }

    for limit in [
        SearchLimit::Depth(4),
        SearchLimit::Nodes(1),
        SearchLimit::Time(Duration::from_millis(1)),
    ] {
        let result = analyzer.analyze(START_FEN, limit).unwrap();
        assert!(result.best_move.is_some());
        assert_eq!(
            result.best_move,
            result.principal_variation.first().copied()
        );
        assert!(result.nodes > 0);
        if let SearchLimit::Depth(depth) = limit {
            assert_eq!(result.depth, i32::from(depth));
        }
        let mut position = Position::default();
        for mv in result.principal_variation {
            assert!(position.do_move_owned(mv), "illegal PV move: {mv:?}");
        }
    }

    let mate = analyzer
        .analyze("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", SearchLimit::Depth(2))
        .unwrap();
    assert_eq!(mate.best_move, None);
    assert!(mate.principal_variation.is_empty());
    assert_eq!(mate.depth, 0);
    assert_eq!(mate.nodes, 0);
    assert!(matches!(mate.score, Score::Mate(_)));
}
