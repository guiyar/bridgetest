/// We anchor on the latest `total_ticks` we saw, then advance it by the change in
/// `game_time` to get a continuously-updating daytime phase.
#[derive(Clone, Copy)]
pub struct TimeState {
    /// the most recent world-clock total_ticks (daylight-cycle tick counter).
    pub clock_total: u64,
    /// the game_time value that was present when `clock_total` was last updated.
    pub anchor_game_time: u64,
}

impl Default for TimeState {
    fn default() -> Self {
        Self {
            clock_total: 0,
            anchor_game_time: 0,
        }
    }
}

#[derive(Clone, PartialEq, Copy)]
pub enum Dimensions {
    Overworld,
    Nether,
    End,
    Custom, // assumes overworld height
}

impl Dimensions {
    pub const fn get_y_bounds(self: Self) -> (i16, i16) {
        match self {
            Dimensions::Nether => (0, 255), // worldgen limit is 128, but players can go above that
            Dimensions::End => (0, 255),
            Dimensions::Overworld => (-64, 320),
            Dimensions::Custom => (-64, 320),
        }
    }
}

// tracks whether we're between a ChunkBatchStart and its ChunkBatchFinished
#[derive(Clone, Copy, Default)]
pub struct ChunkBatchState {
    pub active: bool,
}

// default for sections we never got light data for
const UNKNOWN_LIGHT: u8 = 14;

// Minecraft light levels occupy four bits per channel.
#[derive(Clone)]
enum PackedLight {
    Uniform(u8),
    Voxels(Box<[u8; 4096]>),
}

impl PackedLight {
    fn new(sky: &[u8; 4096], block: &[u8; 4096]) -> Self {
        let pack = |index: usize| (sky[index] & 15) | ((block[index] & 15) << 4);
        let first = pack(0);
        if (1..4096).all(|index| pack(index) == first) {
            Self::Uniform(first)
        } else {
            Self::Voxels(Box::new(std::array::from_fn(pack)))
        }
    }

    fn at(&self, index: usize) -> (u8, u8) {
        let byte = match self {
            Self::Uniform(byte) => *byte,
            Self::Voxels(bytes) => bytes[index],
        };
        (byte & 15, byte >> 4)
    }

    fn section(&self) -> ([u8; 4096], [u8; 4096]) {
        match self {
            Self::Uniform(byte) => ([byte & 15; 4096], [byte >> 4; 4096]),
            Self::Voxels(bytes) => {
                let mut sky = [0; 4096];
                let mut block = [0; 4096];
                for (index, byte) in bytes.iter().copied().enumerate() {
                    sky[index] = byte & 15;
                    block[index] = byte >> 4;
                }
                (sky, block)
            }
        }
    }
}

#[derive(Clone, Default)]
pub struct LightCache {
    sections: std::collections::HashMap<(i16, i16, i16), PackedLight>,
}

impl LightCache {
    pub fn store(
        &mut self,
        x_pos: i16,
        y_pos: i16,
        z_pos: i16,
        sky: [u8; 4096],
        block: [u8; 4096],
    ) {
        self.sections
            .insert((x_pos, y_pos, z_pos), PackedLight::new(&sky, &block));
    }

    // same indexing as state_array, minecraft X-handedness
    pub fn get_section(&self, x_pos: i16, y_pos: i16, z_pos: i16) -> ([u8; 4096], [u8; 4096]) {
        self.sections
            .get(&(x_pos, y_pos, z_pos))
            .map(PackedLight::section)
            .unwrap_or(([UNKNOWN_LIGHT; 4096], [UNKNOWN_LIGHT; 4096]))
    }

    pub fn get_node(&self, x: i32, y: i32, z: i32) -> (u8, u8) {
        let section = (
            x.div_euclid(16) as i16,
            y.div_euclid(16) as i16,
            z.div_euclid(16) as i16,
        );
        let idx = x.rem_euclid(16) as usize
            + (y.rem_euclid(16) as usize) * 16
            + (z.rem_euclid(16) as usize) * 256;
        match self.sections.get(&section) {
            Some(light) => light.at(idx),
            None => (UNKNOWN_LIGHT, UNKNOWN_LIGHT),
        }
    }

    // Keep all positions: reset_world uses them to clear the client's map.
    pub fn take_positions(&mut self) -> Vec<(i16, i16, i16)> {
        self.sections.drain().map(|(pos, _)| pos).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_light_round_trips_both_channels_and_uniform_sections() {
        let mut cache = LightCache::default();
        let sky = std::array::from_fn(|i| (i % 16) as u8);
        let block = std::array::from_fn(|i| ((i / 16) % 16) as u8);
        cache.store(-1, -2, -3, sky, block);
        assert!(matches!(
            cache.sections.get(&(-1, -2, -3)),
            Some(PackedLight::Voxels(_))
        ));
        assert_eq!(cache.get_section(-1, -2, -3), (sky, block));
        for i in 0..4096 {
            let x = -16 + (i % 16) as i32;
            let y = -32 + ((i / 16) % 16) as i32;
            let z = -48 + (i / 256) as i32;
            assert_eq!(cache.get_node(x, y, z), (sky[i], block[i]));
        }

        cache.store(0, 0, 0, [15; 4096], [3; 4096]);
        assert!(matches!(
            cache.sections.get(&(0, 0, 0)),
            Some(PackedLight::Uniform(_))
        ));
        assert_eq!(cache.get_section(0, 0, 0), ([15; 4096], [3; 4096]));
        assert_eq!(cache.get_node(0, 0, 0), (15, 3));
    }

    #[test]
    fn packing_preserves_overwrite_reset_and_missing_section_behavior() {
        let mut cache = LightCache::default();
        cache.store(-1, 0, 1, [3; 4096], [7; 4096]);
        cache.store(-1, 0, 1, [9; 4096], [2; 4096]);
        assert_eq!(cache.get_node(-1, 0, 16), (9, 2));
        cache.store(0, 1, 0, [0; 4096], [0; 4096]);

        let mut positions = cache.take_positions();
        positions.sort_unstable();
        assert_eq!(positions, vec![(-1, 0, 1), (0, 1, 0)]);
        assert!(cache.take_positions().is_empty());
        assert_eq!(cache.get_node(-1, 0, 16), (UNKNOWN_LIGHT, UNKNOWN_LIGHT));
        assert_eq!(
            cache.get_section(-1, 0, 1),
            ([UNKNOWN_LIGHT; 4096], [UNKNOWN_LIGHT; 4096])
        );
    }
}
