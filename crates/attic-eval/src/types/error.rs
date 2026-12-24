//! The error type of the network-file loaders.

use std::fmt;

/// Errors returned by the network-file loader, which never panics on malformed
/// input.
#[derive(Debug)]
pub enum NnueError {
    Io {
        path: String,
        source: std::io::Error,
    },
    SizeMismatch {
        expected: usize,
        got: usize,
    },
    InvalidFormat {
        reason: String,
    },
    NotLoaded,
}

impl fmt::Display for NnueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NnueError::Io { path, source } => {
                write!(f, "failed to open NNUE file {path}: {source}")
            }
            NnueError::SizeMismatch { expected, got } => write!(
                f,
                "NNUE file has unexpected size: expected {expected} bytes, got {got}"
            ),
            NnueError::InvalidFormat { reason } => {
                write!(f, "NNUE file is malformed: {reason}")
            }
            NnueError::NotLoaded => write!(
                f,
                "no NNUE network loaded; point the EvalDir USI option at a directory containing nn.bin"
            ),
        }
    }
}

impl std::error::Error for NnueError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NnueError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}
