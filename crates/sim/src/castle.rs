use std::ops::RangeInclusive;

use markward_core::{VoxelCoord, VoxelId};

use crate::chunk_map::ChunkMap;
use crate::landscape::LandscapePalette;

const BASE_Y: i32 = 4;
const X0: i32 = -12;
const X1: i32 = 23;
const Z0: i32 = -24;
const Z1: i32 = 11;
const WALL_WALK_Y: i32 = 13;

pub fn build_playtest_castle(chunks: &mut ChunkMap, palette: LandscapePalette) {
    build_courtyard_and_approach(chunks, palette);
    build_curtain_walls(chunks, palette);
    build_corner_towers(chunks, palette);
    build_south_gatehouse(chunks, palette);
    build_west_wall_stairs(chunks, palette);
    build_courtyard_well(chunks, palette);
    build_inner_keep(chunks, palette);
}

fn fill_box(
    chunks: &mut ChunkMap,
    xs: RangeInclusive<i32>,
    ys: RangeInclusive<i32>,
    zs: RangeInclusive<i32>,
    id: VoxelId,
) {
    for vz in zs {
        for vy in ys.clone() {
            for vx in xs.clone() {
                chunks.set_voxel(VoxelCoord::new(vx, vy, vz), id);
            }
        }
    }
}

fn build_courtyard_and_approach(chunks: &mut ChunkMap, palette: LandscapePalette) {
    fill_box(chunks, -13..=24, 5..=28, -25..=12, VoxelId::AIR);
    fill_box(
        chunks,
        X0..=X1,
        BASE_Y..=BASE_Y,
        Z0..=Z1,
        palette.cobblestone,
    );
    fill_box(chunks, 3..=8, BASE_Y..=BASE_Y, 12..=24, palette.cobblestone);
    fill_box(chunks, 2..=2, BASE_Y..=BASE_Y, 12..=24, palette.stone);
    fill_box(chunks, 9..=9, BASE_Y..=BASE_Y, 12..=24, palette.stone);
}

fn build_curtain_walls(chunks: &mut ChunkMap, palette: LandscapePalette) {
    fill_box(
        chunks,
        X0..=X1,
        5..=WALL_WALK_Y,
        Z0..=(Z0 + 1),
        palette.stone_brick,
    );
    fill_box(
        chunks,
        X0..=X1,
        5..=WALL_WALK_Y,
        (Z1 - 1)..=Z1,
        palette.stone_brick,
    );
    fill_box(
        chunks,
        X0..=(X0 + 1),
        5..=WALL_WALK_Y,
        Z0..=Z1,
        palette.stone_brick,
    );
    fill_box(
        chunks,
        (X1 - 1)..=X1,
        5..=WALL_WALK_Y,
        Z0..=Z1,
        palette.stone_brick,
    );

    fill_box(
        chunks,
        (X0 + 2)..=(X1 - 2),
        12..=12,
        (Z0 + 2)..=(Z0 + 3),
        palette.stone_brick,
    );
    fill_box(
        chunks,
        (X0 + 2)..=(X1 - 2),
        12..=12,
        (Z1 - 3)..=(Z1 - 2),
        palette.stone_brick,
    );
    fill_box(
        chunks,
        (X0 + 2)..=(X0 + 3),
        12..=12,
        (Z0 + 2)..=(Z1 - 2),
        palette.stone_brick,
    );
    fill_box(
        chunks,
        (X1 - 3)..=(X1 - 2),
        12..=12,
        (Z0 + 2)..=(Z1 - 2),
        palette.stone_brick,
    );

    fill_box(
        chunks,
        (X0 + 1)..=(X1 - 1),
        WALL_WALK_Y..=WALL_WALK_Y,
        (Z0 + 1)..=(Z0 + 3),
        palette.cobblestone,
    );
    fill_box(
        chunks,
        (X0 + 1)..=(X1 - 1),
        WALL_WALK_Y..=WALL_WALK_Y,
        (Z1 - 3)..=(Z1 - 1),
        palette.cobblestone,
    );
    fill_box(
        chunks,
        (X0 + 1)..=(X0 + 3),
        WALL_WALK_Y..=WALL_WALK_Y,
        (Z0 + 1)..=(Z1 - 1),
        palette.cobblestone,
    );
    fill_box(
        chunks,
        (X1 - 3)..=(X1 - 1),
        WALL_WALK_Y..=WALL_WALK_Y,
        (Z0 + 1)..=(Z1 - 1),
        palette.cobblestone,
    );

    build_curtain_parapet(chunks, palette);
}

fn build_curtain_parapet(chunks: &mut ChunkMap, palette: LandscapePalette) {
    for vx in X0..=X1 {
        place_parapet_column(chunks, vx, Z0, palette.stone_brick);
        place_parapet_column(chunks, vx, Z1, palette.stone_brick);
    }
    for vz in (Z0 + 1)..Z1 {
        place_parapet_column(chunks, X0, vz, palette.stone_brick);
        place_parapet_column(chunks, X1, vz, palette.stone_brick);
    }
}

fn place_parapet_column(chunks: &mut ChunkMap, vx: i32, vz: i32, id: VoxelId) {
    chunks.set_voxel(VoxelCoord::new(vx, 14, vz), id);
    if (vx + vz).rem_euclid(4) < 2 {
        chunks.set_voxel(VoxelCoord::new(vx, 15, vz), id);
        chunks.set_voxel(VoxelCoord::new(vx, 16, vz), id);
    }
}

fn build_corner_towers(chunks: &mut ChunkMap, palette: LandscapePalette) {
    let towers = [
        (-13, -6, -25, -18),
        (17, 24, -25, -18),
        (-13, -6, 5, 12),
        (17, 24, 5, 12),
    ];

    for (tx0, tx1, tz0, tz1) in towers {
        fill_box(chunks, tx0..=tx1, 5..=19, tz0..=tz1, palette.stone_brick);
        fill_box(
            chunks,
            tx0..=tx1,
            BASE_Y..=BASE_Y,
            tz0..=tz1,
            palette.cobblestone,
        );
        fill_box(
            chunks,
            (tx0 + 1)..=(tx1 - 1),
            5..=12,
            (tz0 + 1)..=(tz1 - 1),
            VoxelId::AIR,
        );
        fill_box(
            chunks,
            (tx0 + 1)..=(tx1 - 1),
            WALL_WALK_Y..=WALL_WALK_Y,
            (tz0 + 1)..=(tz1 - 1),
            palette.wood_planks,
        );
        fill_box(
            chunks,
            (tx0 + 1)..=(tx1 - 1),
            14..=18,
            (tz0 + 1)..=(tz1 - 1),
            VoxelId::AIR,
        );
        build_tower_parapet(chunks, tx0, tx1, tz0, tz1, palette.stone_brick);
    }

    carve_tower_openings(chunks);
}

fn build_tower_parapet(chunks: &mut ChunkMap, tx0: i32, tx1: i32, tz0: i32, tz1: i32, id: VoxelId) {
    for vz in tz0..=tz1 {
        for vx in tx0..=tx1 {
            let on_edge = vx == tx0 || vx == tx1 || vz == tz0 || vz == tz1;
            if !on_edge {
                continue;
            }
            chunks.set_voxel(VoxelCoord::new(vx, 20, vz), id);
            if (vx + vz).rem_euclid(2) == 0 {
                chunks.set_voxel(VoxelCoord::new(vx, 21, vz), id);
            }
        }
    }
}

fn carve_tower_openings(chunks: &mut ChunkMap) {
    fill_box(chunks, -6..=-6, 14..=18, -23..=-21, VoxelId::AIR);
    fill_box(chunks, -11..=-9, 14..=18, -18..=-18, VoxelId::AIR);
    fill_box(chunks, 17..=17, 14..=18, -23..=-21, VoxelId::AIR);
    fill_box(chunks, 20..=22, 14..=18, -18..=-18, VoxelId::AIR);
    fill_box(chunks, -6..=-6, 14..=18, 8..=10, VoxelId::AIR);
    fill_box(chunks, -11..=-9, 14..=18, 5..=5, VoxelId::AIR);
    fill_box(chunks, 17..=17, 14..=18, 8..=10, VoxelId::AIR);
    fill_box(chunks, 20..=22, 14..=18, 5..=5, VoxelId::AIR);

    fill_box(chunks, -6..=-6, 5..=9, -22..=-21, VoxelId::AIR);
    fill_box(chunks, 17..=17, 5..=9, -22..=-21, VoxelId::AIR);
    fill_box(chunks, -6..=-6, 5..=9, 8..=9, VoxelId::AIR);
    fill_box(chunks, 17..=17, 5..=9, 8..=9, VoxelId::AIR);

    let slits = [
        (-13, -22),
        (-13, -21),
        (-13, 8),
        (-13, 9),
        (24, -22),
        (24, -21),
        (24, 8),
        (24, 9),
    ];
    for (vx, vz) in slits {
        fill_box(chunks, vx..=vx, 7..=9, vz..=vz, VoxelId::AIR);
        fill_box(chunks, vx..=vx, 15..=17, vz..=vz, VoxelId::AIR);
    }

    let z_slits = [
        (-10, -25),
        (-9, -25),
        (20, -25),
        (21, -25),
        (-10, 12),
        (-9, 12),
        (20, 12),
        (21, 12),
    ];
    for (vx, vz) in z_slits {
        fill_box(chunks, vx..=vx, 7..=9, vz..=vz, VoxelId::AIR);
        fill_box(chunks, vx..=vx, 15..=17, vz..=vz, VoxelId::AIR);
    }
}

fn build_south_gatehouse(chunks: &mut ChunkMap, palette: LandscapePalette) {
    fill_box(chunks, 2..=9, 5..=19, 8..=12, palette.stone_brick);
    fill_box(chunks, 4..=7, 5..=10, 8..=12, VoxelId::AIR);
    fill_box(chunks, 4..=7, 11..=11, 8..=12, palette.wood_planks);
    fill_box(chunks, 4..=4, 10..=10, 8..=12, palette.stone_brick);
    fill_box(chunks, 7..=7, 10..=10, 8..=12, palette.stone_brick);

    fill_box(chunks, 2..=9, 12..=12, 8..=10, palette.stone_brick);
    fill_box(
        chunks,
        2..=9,
        WALL_WALK_Y..=WALL_WALK_Y,
        8..=10,
        palette.cobblestone,
    );
    fill_box(chunks, 2..=9, 14..=18, 8..=10, VoxelId::AIR);
    fill_box(chunks, 3..=8, 14..=18, 11..=11, VoxelId::AIR);
    fill_box(chunks, 4..=4, 15..=17, 12..=12, VoxelId::AIR);
    fill_box(chunks, 7..=7, 15..=17, 12..=12, VoxelId::AIR);

    build_tower_parapet(chunks, 2, 9, 8, 12, palette.stone_brick);
}

fn build_west_wall_stairs(chunks: &mut ChunkMap, palette: LandscapePalette) {
    for step in 0..9 {
        let vz = -step;
        let top_y = 5 + step;
        fill_box(chunks, -8..=-6, 5..=top_y, vz..=vz, palette.stone_brick);
        fill_box(chunks, -8..=-6, top_y..=top_y, vz..=vz, palette.cobblestone);
    }
    fill_box(chunks, -8..=-6, 5..=12, -11..=-9, palette.stone_brick);
    fill_box(
        chunks,
        -8..=-6,
        WALL_WALK_Y..=WALL_WALK_Y,
        -11..=-9,
        palette.cobblestone,
    );
}

fn build_courtyard_well(chunks: &mut ChunkMap, palette: LandscapePalette) {
    fill_box(chunks, -3..=-1, 5..=6, 0..=2, palette.stone_brick);
    fill_box(chunks, -2..=-2, 5..=6, 1..=1, VoxelId::AIR);
    fill_box(chunks, -2..=-2, BASE_Y..=BASE_Y, 1..=1, palette.stone);
    fill_box(chunks, -3..=-3, 7..=9, 1..=1, palette.wood_planks);
    fill_box(chunks, -1..=-1, 7..=9, 1..=1, palette.wood_planks);
    fill_box(chunks, -3..=-1, 10..=10, 0..=2, palette.wood_planks);
}

fn build_inner_keep(chunks: &mut ChunkMap, palette: LandscapePalette) {
    fill_box(chunks, 1..=15, 5..=21, -20..=-6, palette.stone_brick);
    fill_box(chunks, 2..=14, 5..=20, -19..=-7, VoxelId::AIR);

    fill_box(
        chunks,
        2..=14,
        BASE_Y..=BASE_Y,
        -19..=-7,
        palette.cobblestone,
    );
    fill_box(chunks, 2..=14, 12..=13, -19..=-7, palette.wood_planks);
    fill_box(chunks, 2..=14, 20..=20, -19..=-7, palette.wood_planks);
    fill_box(chunks, 2..=14, 21..=21, -19..=-7, palette.cobblestone);

    build_keep_battlements(chunks, palette);
    carve_keep_openings(chunks, palette);
    build_keep_staircases(chunks, palette);
}

fn build_keep_battlements(chunks: &mut ChunkMap, palette: LandscapePalette) {
    for vz in -20..=-6 {
        for vx in 1..=15 {
            let on_edge = vx == 1 || vx == 15 || vz == -20 || vz == -6;
            if !on_edge {
                continue;
            }
            chunks.set_voxel(VoxelCoord::new(vx, 22, vz), palette.stone_brick);
            if (vx + vz).rem_euclid(4) < 2 {
                chunks.set_voxel(VoxelCoord::new(vx, 23, vz), palette.stone_brick);
                chunks.set_voxel(VoxelCoord::new(vx, 24, vz), palette.stone_brick);
            }
        }
    }

    let corner_piers = [(1, -20), (14, -20), (1, -7), (14, -7)];
    for (px, pz) in corner_piers {
        fill_box(
            chunks,
            px..=(px + 1),
            22..=24,
            pz..=(pz + 1),
            palette.stone_brick,
        );
    }
}

fn carve_keep_openings(chunks: &mut ChunkMap, palette: LandscapePalette) {
    fill_box(chunks, 7..=9, 5..=9, -6..=-6, VoxelId::AIR);
    fill_box(chunks, 7..=9, 14..=18, -20..=-20, VoxelId::AIR);
    fill_box(
        chunks,
        7..=9,
        WALL_WALK_Y..=WALL_WALK_Y,
        -20..=-20,
        palette.cobblestone,
    );

    fill_box(chunks, 1..=1, 7..=9, -14..=-13, VoxelId::AIR);
    fill_box(chunks, 15..=15, 7..=9, -14..=-13, VoxelId::AIR);
    fill_box(chunks, 3..=4, 7..=9, -6..=-6, VoxelId::AIR);
    fill_box(chunks, 12..=13, 7..=9, -6..=-6, VoxelId::AIR);

    fill_box(chunks, 1..=1, 15..=17, -14..=-13, VoxelId::AIR);
    fill_box(chunks, 15..=15, 15..=17, -14..=-13, VoxelId::AIR);
    fill_box(chunks, 7..=9, 15..=17, -6..=-6, VoxelId::AIR);
}

fn build_keep_staircases(chunks: &mut ChunkMap, palette: LandscapePalette) {
    for step in 0..9 {
        let vz = -9 - step;
        let step_y = 5 + step;
        fill_box(chunks, 2..=3, 5..=step_y, vz..=vz, palette.wood_planks);
    }
    fill_box(chunks, 2..=3, 12..=13, -16..=-10, VoxelId::AIR);

    for step in 0..8 {
        let vz = -17 + step;
        let step_y = 14 + step;
        fill_box(chunks, 13..=14, 14..=step_y, vz..=vz, palette.wood_planks);
    }
    fill_box(chunks, 13..=14, 20..=21, -16..=-11, VoxelId::AIR);
    fill_box(chunks, 12..=12, 22..=22, -16..=-11, palette.stone_brick);
}
