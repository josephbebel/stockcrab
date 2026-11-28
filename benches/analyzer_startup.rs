use std::{hint::black_box, path::PathBuf};

use criterion::{Criterion, criterion_group, criterion_main};
use stockcrab::{analysis::Analyzer, evaluate::EVAL_FILE_DEFAULT_NAME};

fn analyzer_startup(c: &mut Criterion) {
    let path = std::env::var_os("STOCKCRAB_BENCH_NET")
        .map_or_else(|| PathBuf::from(EVAL_FILE_DEFAULT_NAME), PathBuf::from);
    let open = || {
        Analyzer::new(black_box(&path)).unwrap_or_else(|error| {
            panic!("{error}. Run scripts/fetch-net.sh or set STOCKCRAB_BENCH_NET.");
        })
    };

    // Prime the file cache and process-wide chess tables before measuring fresh analyzers.
    drop(open());
    c.bench_function("analyzer/create_and_drop/warm_file_cache", |b| {
        b.iter(|| drop(open()));
    });
}

criterion_group!(benches, analyzer_startup);
criterion_main!(benches);
