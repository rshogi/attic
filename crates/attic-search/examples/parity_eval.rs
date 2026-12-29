use attic_search::Search;
use attic_state::parse_sfen;
use std::io::{self, BufRead, Write};
use std::path::Path;

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let eval = args.next().expect("evaluation file");
    let scale = args.next().expect("scale").parse().expect("integer scale");
    attic_eval::set_fv_scale(scale);
    let (search, warnings) =
        Search::from_network_file_with_warnings(Path::new(&eval)).expect("load evaluation");
    assert!(warnings.is_empty(), "{warnings:?}");
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let (index, sfen) = line.split_once('\t').unwrap();
        match parse_sfen(sfen.strip_prefix("sfen ").unwrap_or(sfen)) {
            Ok(pos) => writeln!(
                out,
                "{index}\t{}",
                attic_eval::evaluate(search.network(), &pos)
            )?,
            Err(err) => writeln!(out, "{index}\tINVALID {err:?}")?,
        }
    }
    Ok(())
}
