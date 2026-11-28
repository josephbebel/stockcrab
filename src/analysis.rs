//! Blocking, in-process analysis of standard and Chess960 positions.
//!
//! Reuse an [`Analyzer`] to analyze multiple positions with one loaded NNUE network.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::engine::Engine;
use crate::nnue::network::Network;
use crate::position::{Position, PositionSetError};
use crate::search::LimitsType;
use crate::types::MAX_PLY;

pub use crate::score::Score;
pub use crate::types::Move;

/// A stopping limit for one analysis. Node and time limits are approximate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SearchLimit {
    /// Maximum search depth, in plies. Must be positive and below the engine's ply limit.
    Depth(u16),
    /// Approximate node budget. Must be greater than zero.
    Nodes(u64),
    /// Approximate wall time budget. Must be at least one millisecond.
    Time(Duration),
}

impl SearchLimit {
    fn into_limits(self) -> Result<LimitsType, AnalysisError> {
        let mut limits = LimitsType::default();
        match self {
            Self::Depth(depth) if (1..MAX_PLY).contains(&i32::from(depth)) => {
                limits.depth = i32::from(depth);
            }
            Self::Nodes(nodes) if nodes > 0 => limits.nodes = nodes,
            Self::Time(time) => {
                limits.movetime = i64::try_from(time.as_millis())
                    .ok()
                    .filter(|&ms| ms > 0)
                    .ok_or(AnalysisError::InvalidLimit(self))?;
            }
            _ => return Err(AnalysisError::InvalidLimit(self)),
        }
        Ok(limits)
    }
}

/// How to interpret the reported score.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScoreBound {
    Exact,
    Lower,
    Upper,
}

/// The best line and statistics from a completed or budget-limited search.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Analysis {
    /// The selected move. Checkmate and stalemate have no move.
    pub best_move: Option<Move>,
    /// The best line, starting with `best_move` when there is one.
    /// Castling moves use the king's square and the rook's starting square.
    pub principal_variation: Vec<Move>,
    /// Evaluation from the root side to move's perspective.
    pub score: Score,
    pub score_bound: ScoreBound,
    /// Depth of the reported score, in plies. Zero for a terminal position.
    pub depth: i32,
    /// Deepest line searched for the reported variation, in plies.
    pub selective_depth: i32,
    pub nodes: u64,
    pub elapsed: Duration,
}

/// An analysis input or search error.
#[derive(Debug)]
#[non_exhaustive]
pub enum AnalysisError {
    Network { path: PathBuf, source: io::Error },
    Setup(io::Error),
    Position(PositionSetError),
    InvalidLimit(SearchLimit),
    NoResult,
}

impl fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Network { path, source } => {
                write!(f, "cannot load NNUE {}: {source}", path.display())
            }
            Self::Setup(error) => write!(f, "cannot start analysis engine: {error}"),
            Self::Position(error) => write!(f, "invalid position: {error}"),
            Self::InvalidLimit(limit) => write!(f, "invalid search limit: {limit:?}"),
            Self::NoResult => f.write_str("search finished without producing an analysis"),
        }
    }
}

impl std::error::Error for AnalysisError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Network { source, .. } | Self::Setup(source) => Some(source),
            Self::Position(source) => Some(source),
            _ => None,
        }
    }
}

/// A reusable, single-threaded analysis engine with a 16 MiB hash table.
pub struct Analyzer {
    engine: Engine,
}

impl Analyzer {
    /// Load the specified NNUE file and start the search worker.
    pub fn new(network_path: impl AsRef<Path>) -> Result<Self, AnalysisError> {
        let path = network_path.as_ref();
        let network = Network::from_path(path).map_err(|source| AnalysisError::Network {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(Self {
            engine: Engine::with_analysis_network(network).map_err(AnalysisError::Setup)?,
        })
    }

    /// Analyze a standard chess FEN. A FEN has no prior move history for repetition detection.
    pub fn analyze(&mut self, fen: &str, limit: SearchLimit) -> Result<Analysis, AnalysisError> {
        let limits = limit.into_limits()?;
        let position = Position::from_fen(fen, false).map_err(AnalysisError::Position)?;
        self.search(position, limits)
    }

    /// Analyze an existing position, preserving its Chess960 setting and repetition history.
    pub fn analyze_position(
        &mut self,
        position: &Position,
        limit: SearchLimit,
    ) -> Result<Analysis, AnalysisError> {
        let limits = limit.into_limits()?;
        self.search(position.clone(), limits)
    }

    fn search(
        &mut self,
        position: Position,
        limits: LimitsType,
    ) -> Result<Analysis, AnalysisError> {
        self.engine
            .analyze_position(position, limits)
            .ok_or(AnalysisError::NoResult)
    }
}
