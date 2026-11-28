use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use stockcrab::{perft::perft_count, position::Position, uci::START_FEN};

const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

fn perft(c: &mut Criterion) {
    let mut group = c.benchmark_group("perft");
    for (name, fen, depth, nodes) in [
        ("startpos_depth_4", START_FEN, 4, 197_281),
        ("kiwipete_depth_3", KIWIPETE, 3, 97_862),
    ] {
        let mut position = Position::from_fen(fen, false).unwrap();
        assert_eq!(perft_count(&mut position, depth), nodes);
        group.throughput(Throughput::Elements(nodes));
        // Perft restores the root, so the same position can be reused without timing FEN parsing.
        group.bench_function(name, |b| {
            b.iter(|| perft_count(black_box(&mut position), black_box(depth)));
        });
    }
    group.finish();
}

criterion_group!(benches, perft);
criterion_main!(benches);
