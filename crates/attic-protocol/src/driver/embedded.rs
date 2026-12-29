//! What an embedded host (the Apple bridge) needs of the driver: it shares the process, so the
//! engine may neither exit it nor leave threads behind, and its memory is bounded.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use attic_search::{Prng, WorkerHistories};
use attic_storage::Book;

use super::{UsiDriver, build_worker_shared};
use crate::option_profile::{ENGINE_OPTION_PROFILE_FILE, read_engine_option_profile};
use crate::options::OptionStore;

/// What an opened book counts: an Apery record is one move, a `.ybb` one a position.
pub(super) fn record_unit(book: &Book) -> &'static str {
    if book.is_apery() {
        "moves"
    } else {
        "positions"
    }
}

impl<R: BufRead, W: Write + Send + 'static> UsiDriver<R, W> {
    /// A driver whose pool and search histories start sized to `initial_threads` (also the
    /// stored `Threads` value), so the host never allocates the default pool only to rebuild
    /// it at `isready`.
    pub fn with_initial_threads(reader: R, writer: Arc<Mutex<W>>, initial_threads: usize) -> Self {
        let profile = read_engine_option_profile(Path::new(ENGINE_OPTION_PROFILE_FILE));
        let mut options = OptionStore::with_book_options(profile);
        // Out of range or fixed by the profile: keep the stored value.
        let _ = options.set_value("Threads", &initial_threads.max(1).to_string());
        Self::with_options(reader, writer, Prng::random_seed(), options)
    }

    /// Allocate the shared tables for `requested` workers once every holder of the old ones
    /// (helpers, `worker_shared`, the coordinator) has let go of them, so that peak memory is
    /// the larger of the two sets and not their sum. The coordinator's own tables are kept.
    pub(super) fn replace_shared_tables(&mut self, requested: usize) {
        self.pool.shutdown();
        self.worker_shared.clear();
        let build = |driver: &mut Self| {
            driver.worker_shared =
                build_worker_shared(&driver.numa_config, &driver.numa_bound, requested);
        };
        let Some(histories) = self.histories.take() else {
            return build(self);
        };
        let WorkerHistories {
            main,
            low_ply,
            capture,
            continuation_correction,
            tt_move,
            shared,
        } = histories;
        drop(shared);
        build(self);
        self.histories = Some(WorkerHistories {
            main,
            low_ply,
            capture,
            continuation_correction,
            tt_move,
            shared: Arc::clone(&self.worker_shared[0]),
        });
    }

    /// End `run` with an error where the stand-alone engine exits the process.
    pub(super) fn end_on_critical_error(&mut self, reason: &str) -> io::Result<()> {
        self.finish_search_join();
        Err(io::Error::other(format!("critical error: {reason}")))
    }
}

/// Join a still-running search however `run` ends, an early `?` on an I/O error included, so
/// that its thread is never detached while the pool tears down.
impl<R: BufRead, W: Write + Send + 'static> Drop for UsiDriver<R, W> {
    fn drop(&mut self) {
        self.finish_search_join();
    }
}
