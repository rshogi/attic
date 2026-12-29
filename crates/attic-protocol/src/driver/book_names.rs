//! Book-file name resolution: the Multiple Book priority series and the `.db` to `.ybb`
//! fallback.

use std::path::{Path, PathBuf};

/// The two book extensions the reference's name resolution knows about.
pub(super) const BOOK_EXT_YBB: &str = "ybb";
pub(super) const BOOK_EXT_DB: &str = "db";

/// True when `path` carries extension `ext`.
///
/// The reference compares the raw suffix and is therefore case-sensitive; this
/// test is case-insensitive, one convention for every book path in the module.
pub(super) fn has_book_ext(path: &Path, ext: &str) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// Strip a trailing `.db` / `.ybb` from a book name, returning the stem
/// (`book_name_without_extension`).
///
/// Any other name — notably the `no_book` sentinel — yields `None`, the
/// reference's empty stem: this name has no numbered priority series.
pub(super) fn book_name_without_extension(name: &Path) -> Option<PathBuf> {
    if has_book_ext(name, BOOK_EXT_DB) || has_book_ext(name, BOOK_EXT_YBB) {
        Some(name.with_extension(""))
    } else {
        None
    }
}

/// `<stem>-<index zero-padded to 3><extension>`. An index past 999 grows past
/// three digits, as the reference's padding loop does.
pub(super) fn priority_book_filename(stem: &Path, index: usize, extension: &str) -> PathBuf {
    let mut name = stem.as_os_str().to_os_string();
    name.push(format!("-{index:03}.{extension}"));
    PathBuf::from(name)
}

/// Resolve priority book `index` for `base` (`resolve_priority_book_filename`).
///
/// The primary extension is the base name's own; the secondary is the other one,
/// and the primary wins when both files exist, producing the reference's
/// `priority book file exists twice` notice as the second tuple element.
///
/// `None` means neither extension exists at this index, which ends the series.
pub(super) fn resolve_priority_book_filename(
    base: &Path,
    index: usize,
) -> Option<(PathBuf, Option<String>)> {
    let stem = book_name_without_extension(base)?;

    let (primary_ext, secondary_ext) = if has_book_ext(base, BOOK_EXT_YBB) {
        (BOOK_EXT_YBB, BOOK_EXT_DB)
    } else {
        (BOOK_EXT_DB, BOOK_EXT_YBB)
    };
    let primary = priority_book_filename(&stem, index, primary_ext);
    let secondary = priority_book_filename(&stem, index, secondary_ext);

    if primary.exists() {
        let notice = secondary.exists().then(|| {
            format!(
                "priority book file exists twice. use : {}",
                primary.display()
            )
        });
        return Some((primary, notice));
    }
    if secondary.exists() {
        return Some((secondary, None));
    }
    None
}

/// The Multiple Book priority list for `base`: `<stem>-000`, `<stem>-001`, …
/// stopping at the first index where neither extension exists — a gap ends the
/// series, so a `-003` after a missing `-002` is never reached — then the plain
/// `base` last.
///
/// The second tuple element carries the notices the enumeration produced, in
/// list order, for the caller to emit.
pub(super) fn book_names(base: &Path) -> (Vec<PathBuf>, Vec<String>) {
    let mut names = Vec::new();
    let mut notices = Vec::new();
    for index in 0.. {
        let Some((name, notice)) = resolve_priority_book_filename(base, index) else {
            break;
        };
        names.push(name);
        notices.extend(notice);
    }
    names.push(base.to_path_buf());
    (names, notices)
}

/// Resolve `<name>.db` whose file is absent to its `<name>.ybb` sibling
/// (`resolve_book_filename_with_ybb_fallback`). Returns the original path when
/// it exists, or when no `.ybb` sibling is present.
pub(super) fn resolve_book_filename_with_ybb_fallback(requested: &Path) -> PathBuf {
    if requested.exists() {
        return requested.to_path_buf();
    }
    if has_book_ext(requested, BOOK_EXT_DB) {
        let sibling = requested.with_extension(BOOK_EXT_YBB);
        if sibling.exists() {
            return sibling;
        }
    }
    requested.to_path_buf()
}
