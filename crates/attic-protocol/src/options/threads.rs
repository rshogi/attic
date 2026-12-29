//! How many threads the `Threads` option starts with.

use super::max_threads;

/// `Threads`' default: YaneuraOu's 4, or under Rijin's release build every logical core.
/// iOS starts at 1; the embedded host sets the count it wants.
pub(super) fn threads_default() -> i64 {
    if cfg!(target_os = "ios") {
        1
    } else if cfg!(feature = "rijin") {
        std::thread::available_parallelism()
            .map(|n| n.get() as i64)
            .unwrap_or(1)
            .clamp(1, max_threads())
    } else {
        4
    }
}
