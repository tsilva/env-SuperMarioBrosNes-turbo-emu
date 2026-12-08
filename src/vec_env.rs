use crate::cartridge::Cartridge;
use crate::emulator::{
    NesEmulator, StateLoadError, RGB_CHANNELS, VISIBLE_FRAME_HEIGHT, VISIBLE_FRAME_WIDTH,
};
use crate::profiler::Profiler;
use nes_turbo_nrom_core::{max_pooled_palette_gray, Ppu};
use rayon::prelude::*;
use smb_turbo_driver::{decode_extra_info, selected_extra_info_width};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub(crate) const PARALLEL_ENV_THRESHOLD: usize = 4;
const PORTABLE_VEC_SNAPSHOT_MAGIC: &[u8; 8] = b"SMBVEC2\0";
const DEFAULT_MASK_CROP_TOP: usize = 32;
const DEFAULT_AREA_SRC_WIDTH: usize = VISIBLE_FRAME_WIDTH;
const DEFAULT_AREA_SRC_HEIGHT: usize = VISIBLE_FRAME_HEIGHT - DEFAULT_MASK_CROP_TOP;
const DEFAULT_AREA_DST_WIDTH: usize = 84;
const DEFAULT_AREA_DST_HEIGHT: usize = 84;
const DEFAULT_AREA_Y0: [usize; DEFAULT_AREA_DST_HEIGHT] =
    build_default_area_axis_start(DEFAULT_AREA_SRC_HEIGHT);
const DEFAULT_AREA_Y1: [usize; DEFAULT_AREA_DST_HEIGHT] =
    build_default_area_axis_end(DEFAULT_AREA_SRC_HEIGHT);
const DEFAULT_AREA_Y_COUNT: [u16; DEFAULT_AREA_DST_HEIGHT] =
    build_default_area_axis_count(DEFAULT_AREA_SRC_HEIGHT);
const FULL_AREA_SRC_HEIGHT: usize = VISIBLE_FRAME_HEIGHT;
const FULL_AREA_Y0: [usize; DEFAULT_AREA_DST_HEIGHT] =
    build_default_area_axis_start(FULL_AREA_SRC_HEIGHT);
const FULL_AREA_Y1: [usize; DEFAULT_AREA_DST_HEIGHT] =
    build_default_area_axis_end(FULL_AREA_SRC_HEIGHT);
const FULL_AREA_Y_COUNT: [u16; DEFAULT_AREA_DST_HEIGHT] =
    build_default_area_axis_count(FULL_AREA_SRC_HEIGHT);

#[derive(Clone, Copy, Debug)]
pub struct VecEnvConfig {
    pub num_envs: usize,
    pub num_threads: usize,
    pub parallel_env_threshold: usize,
    pub frame_skip: usize,
    pub grayscale: bool,
    pub frame_stack: usize,
    pub frame_maxpool: bool,
    pub noop_reset_max: usize,
    pub sticky_action_prob: f64,
    pub crop_top: usize,
    pub crop_bottom: usize,
    pub crop_left: usize,
    pub crop_right: usize,
    pub crop_mode: CropMode,
    pub crop_fill: u8,
    pub resize_width: usize,
    pub resize_height: usize,
    pub resize_algorithm: ResizeAlgorithm,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CropMode {
    Remove,
    Mask,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResizeAlgorithm {
    Area,
    Nearest,
    Bilinear,
}

impl VecEnvConfig {
    pub fn source_width(&self) -> usize {
        match self.crop_mode {
            CropMode::Remove => VISIBLE_FRAME_WIDTH - self.crop_left - self.crop_right,
            CropMode::Mask => VISIBLE_FRAME_WIDTH,
        }
    }

    pub fn source_height(&self) -> usize {
        match self.crop_mode {
            CropMode::Remove => VISIBLE_FRAME_HEIGHT - self.crop_top - self.crop_bottom,
            CropMode::Mask => VISIBLE_FRAME_HEIGHT,
        }
    }

    pub fn obs_width(&self) -> usize {
        self.resize_width
    }

    pub fn obs_height(&self) -> usize {
        self.resize_height
    }

    pub fn channels(&self) -> usize {
        if self.grayscale {
            self.frame_stack
        } else {
            self.frame_stack * RGB_CHANNELS
        }
    }

    pub fn obs_len_per_env(&self) -> usize {
        self.channels() * self.obs_height() * self.obs_width()
    }

    fn needs_resize(&self) -> bool {
        self.resize_width != self.source_width() || self.resize_height != self.source_height()
    }

    fn uses_default_gray_area_resize(&self) -> bool {
        false
    }

    fn uses_default_gray_mask_top_area_resize(&self) -> bool {
        self.grayscale
            && self.crop_mode == CropMode::Mask
            && self.crop_top == DEFAULT_MASK_CROP_TOP
            && self.crop_bottom == 0
            && self.crop_left == 0
            && self.crop_right == 0
            && self.resize_algorithm == ResizeAlgorithm::Area
            && self.source_width() == VISIBLE_FRAME_WIDTH
            && self.source_height() == VISIBLE_FRAME_HEIGHT
            && self.resize_width == DEFAULT_AREA_DST_WIDTH
            && self.resize_height == DEFAULT_AREA_DST_HEIGHT
    }
}

pub struct MarioVecEnv {
    config: VecEnvConfig,
    resize_plan: AreaResizePlan,
    envs: Vec<NesEmulator>,
    state_catalog: Vec<InitialState>,
    active_state_indices: Vec<i32>,
    last_noop_reset_counts: Vec<i64>,
    last_actions: Vec<u8>,
    rngs: Vec<XorShift64>,
    pending_reset: Vec<bool>,
    any_pending_reset: bool,
    scratch: Vec<Vec<u8>>,
    profiler: Option<Profiler>,
    profile_shards: Vec<Profiler>,
    extra_info_ids: Vec<u8>,
    extra_info_width: usize,
    visual_rgb_active: bool,
}

#[derive(Clone)]
pub struct LiveSnapshot {
    env: NesEmulator,
    active_state_index: i32,
    last_action: u8,
    rng: XorShift64,
    observation: Vec<u8>,
}

impl LiveSnapshot {
    pub fn nbytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.env.core.heap_nbytes() + self.observation.capacity()
    }

    pub fn encode_portable(&self) -> Vec<u8> {
        let machine = self.env.encode_portable_state();
        let mut output =
            Vec::with_capacity(32 + machine.len().saturating_add(self.observation.len()));
        output.extend_from_slice(PORTABLE_VEC_SNAPSHOT_MAGIC);
        output.extend_from_slice(&self.active_state_index.to_le_bytes());
        output.push(self.last_action);
        output.extend_from_slice(&self.rng.state.to_le_bytes());
        output.extend_from_slice(&(self.observation.len() as u32).to_le_bytes());
        output.extend_from_slice(&(machine.len() as u32).to_le_bytes());
        output.extend_from_slice(&self.observation);
        output.extend_from_slice(&machine);
        output
    }

    fn decode_portable(
        template: &NesEmulator,
        payload: &[u8],
        expected_observation_len: usize,
    ) -> Result<Self, String> {
        let mut input = VecSnapshotReader::new(payload);
        input.expect(PORTABLE_VEC_SNAPSHOT_MAGIC, "magic")?;
        let active_state_index = input.i32("active_state_index")?;
        let last_action = input.u8("last_action")?;
        let rng_state = input.u64("rng_state")?;
        if rng_state == 0 {
            return Err("portable snapshot rng_state must be non-zero".to_string());
        }
        let observation_len = input.u32("observation_len")? as usize;
        let machine_len = input.u32("machine_len")? as usize;
        if observation_len != expected_observation_len {
            return Err(format!(
                "portable snapshot observation length {observation_len} does not match environment length {expected_observation_len}"
            ));
        }
        let observation = input.take(observation_len, "observation")?.to_vec();
        let machine = input.take(machine_len, "machine")?;
        input.finish()?;
        let mut env = template.clone();
        env.decode_portable_state(machine)?;
        Ok(Self {
            env,
            active_state_index,
            last_action,
            rng: XorShift64 { state: rng_state },
            observation,
        })
    }
}

impl MarioVecEnv {
    pub fn new(
        cart: Cartridge,
        config: VecEnvConfig,
        state_catalog: Vec<InitialState>,
        seed: u64,
        extra_info_ids: Vec<u8>,
    ) -> Result<Self, StateLoadError> {
        let resize_plan = AreaResizePlan::new(
            config.source_width(),
            config.source_height(),
            config.resize_width,
            config.resize_height,
        );
        let scratch_len = scratch_len(config);
        let envs = (0..config.num_envs)
            .map(|_| NesEmulator::new_with_options(cart.clone(), ()))
            .collect::<Vec<_>>();
        let scratch = (0..config.num_envs)
            .map(|_| vec![0; scratch_len])
            .collect::<Vec<_>>();
        let extra_info_width = selected_extra_info_width(&extra_info_ids)
            .expect("extra info ids must be validated before MarioVecEnv construction");
        let mut env = Self {
            config,
            resize_plan,
            envs,
            state_catalog,
            active_state_indices: vec![-1; config.num_envs],
            last_noop_reset_counts: vec![0; config.num_envs],
            last_actions: vec![0; config.num_envs],
            rngs: (0..config.num_envs)
                .map(|env_idx| XorShift64::new(seed.wrapping_add(env_idx as u64)))
                .collect(),
            pending_reset: vec![false; config.num_envs],
            any_pending_reset: false,
            scratch,
            profiler: None,
            profile_shards: Vec::new(),
            extra_info_ids,
            extra_info_width,
            visual_rgb_active: false,
        };
        if !env.state_catalog.is_empty() {
            let mut validator = NesEmulator::new_with_options(cart, ());
            for state in &env.state_catalog {
                validator.load_fceu_state(&state.data)?;
            }
        }
        env.reset_envs()?;
        Ok(env)
    }

    fn reset_envs(&mut self) -> Result<(), StateLoadError> {
        if self.state_catalog.is_empty() {
            for env_idx in 0..self.config.num_envs {
                self.envs[env_idx].reset();
                self.envs[env_idx].prime_cold_boot();
                self.last_actions[env_idx] = 0;
                let noop_count = self.apply_noop_reset(env_idx);
                self.last_noop_reset_counts[env_idx] = noop_count as i64;
            }
            self.active_state_indices.fill(-1);
            return Ok(());
        }

        for env_idx in 0..self.config.num_envs {
            self.envs[env_idx].load_fceu_state(&self.state_catalog[0].data)?;
            self.active_state_indices[env_idx] = 0;
            self.last_actions[env_idx] = 0;
            let noop_count = self.apply_noop_reset(env_idx);
            self.last_noop_reset_counts[env_idx] = noop_count as i64;
        }
        Ok(())
    }

    fn apply_noop_reset(&mut self, env_idx: usize) -> usize {
        if self.config.noop_reset_max == 0 {
            return 0;
        }
        let noop_count =
            sample_noop_reset_count(self.config.noop_reset_max, &mut self.rngs[env_idx]);
        for _ in 0..noop_count {
            self.envs[env_idx].step_frame(0);
            if self.envs[env_idx].is_done() {
                break;
            }
        }
        noop_count
    }

    fn effective_actions(&mut self, actions: &[u8]) -> Vec<u8> {
        if self.config.sticky_action_prob <= 0.0 {
            self.last_actions.copy_from_slice(actions);
            return actions.to_vec();
        }

        let mut effective = Vec::with_capacity(actions.len());
        for (env_idx, &action) in actions.iter().enumerate() {
            let chosen = if self.rngs[env_idx].next_unit_f64() < self.config.sticky_action_prob {
                self.last_actions[env_idx]
            } else {
                action
            };
            self.last_actions[env_idx] = chosen;
            effective.push(chosen);
        }
        effective
    }

    pub fn config(&self) -> VecEnvConfig {
        self.config
    }

    pub fn reset_into(&mut self, obs: &mut [u8]) -> Result<(), StateLoadError> {
        let reset_mask = vec![true; self.config.num_envs];
        let default_index = if self.state_catalog.is_empty() { -1 } else { 0 };
        let state_indices = vec![default_index; self.config.num_envs];
        let seeds = vec![None; self.config.num_envs];
        self.reset_masked_into(obs, &reset_mask, &state_indices, &seeds)
    }

    pub fn reset_masked_into(
        &mut self,
        obs: &mut [u8],
        reset_mask: &[bool],
        state_indices: &[i32],
        seeds: &[Option<u64>],
    ) -> Result<(), StateLoadError> {
        let config = self.config;
        let obs_stride = config.obs_len_per_env();
        debug_assert_eq!(reset_mask.len(), config.num_envs);
        debug_assert_eq!(state_indices.len(), config.num_envs);
        debug_assert_eq!(seeds.len(), config.num_envs);

        for env_idx in 0..config.num_envs {
            if !reset_mask[env_idx] {
                continue;
            }
            if let Some(seed) = seeds[env_idx] {
                self.rngs[env_idx] = XorShift64::from_explicit_seed(seed);
            }
            self.last_noop_reset_counts[env_idx] =
                self.reset_one_env(env_idx, state_indices[env_idx])? as i64;
            self.pending_reset[env_idx] = false;
        }

        if config.num_threads > 1
            && reset_mask.iter().filter(|&&selected| selected).count()
                >= config.parallel_env_threshold
        {
            let resize_plan = &self.resize_plan;
            self.envs
                .par_iter()
                .zip(self.scratch.par_iter_mut())
                .zip(obs.par_chunks_mut(obs_stride))
                .zip(reset_mask.par_iter())
                .for_each(|(((env, scratch), obs_chunk), &selected)| {
                    if selected {
                        write_reset_stack(config, resize_plan, env, scratch, obs_chunk);
                    }
                });
        } else {
            for (env_idx, &selected) in reset_mask.iter().enumerate() {
                if !selected {
                    continue;
                }
                let start = env_idx * obs_stride;
                let end = start + obs_stride;
                write_reset_stack(
                    config,
                    &self.resize_plan,
                    &self.envs[env_idx],
                    &mut self.scratch[env_idx],
                    &mut obs[start..end],
                );
            }
        }
        self.refresh_visual_rgb_frames(reset_mask);
        self.any_pending_reset = self.pending_reset.iter().any(|pending| *pending);
        Ok(())
    }

    pub fn capture_snapshots(
        &self,
        obs: &[u8],
        capture_mask: &[bool],
    ) -> Result<Vec<Option<LiveSnapshot>>, String> {
        let config = self.config;
        let obs_stride = config.obs_len_per_env();
        if capture_mask.len() != config.num_envs || obs.len() != config.num_envs * obs_stride {
            return Err("snapshot capture buffers have incorrect shapes".to_string());
        }
        if !capture_mask.iter().any(|&selected| selected) {
            return Err("capture_mask must select at least one lane".to_string());
        }
        if capture_mask
            .iter()
            .zip(&self.pending_reset)
            .any(|(&selected, &pending)| selected && pending)
        {
            return Err("cannot capture a lane that is pending reset".to_string());
        }

        Ok((0..config.num_envs)
            .map(|env_idx| {
                capture_mask[env_idx].then(|| {
                    let start = env_idx * obs_stride;
                    LiveSnapshot {
                        env: self.envs[env_idx].clone(),
                        active_state_index: self.active_state_indices[env_idx],
                        last_action: self.last_actions[env_idx],
                        rng: self.rngs[env_idx].clone(),
                        observation: obs[start..start + obs_stride].to_vec(),
                    }
                })
            })
            .collect())
    }

    pub fn decode_snapshots(
        &self,
        payloads: &[Option<Vec<u8>>],
    ) -> Result<Vec<Option<LiveSnapshot>>, String> {
        let config = self.config;
        if payloads.len() != config.num_envs {
            return Err(format!(
                "portable snapshot payloads must contain {} lanes, got {}",
                config.num_envs,
                payloads.len()
            ));
        }
        payloads
            .iter()
            .enumerate()
            .map(|(env_idx, payload)| {
                let Some(payload) = payload else {
                    return Ok(None);
                };
                let snapshot = LiveSnapshot::decode_portable(
                    &self.envs[env_idx],
                    payload,
                    config.obs_len_per_env(),
                )?;
                let valid_state_index = if self.state_catalog.is_empty() {
                    snapshot.active_state_index == -1
                } else {
                    snapshot.active_state_index >= 0
                        && (snapshot.active_state_index as usize) < self.state_catalog.len()
                };
                if !valid_state_index {
                    return Err(format!(
                        "portable snapshot lane {env_idx} has incompatible active_state_index {}",
                        snapshot.active_state_index
                    ));
                }
                Ok(Some(snapshot))
            })
            .collect()
    }

    pub fn reset_mixed_into(
        &mut self,
        obs: &mut [u8],
        reset_mask: &[bool],
        state_indices: &[i32],
        seeds: &[Option<u64>],
        snapshots: &[Option<LiveSnapshot>],
    ) -> Result<(), StateLoadError> {
        let config = self.config;
        let obs_stride = config.obs_len_per_env();
        debug_assert_eq!(reset_mask.len(), config.num_envs);
        debug_assert_eq!(state_indices.len(), config.num_envs);
        debug_assert_eq!(seeds.len(), config.num_envs);
        debug_assert_eq!(snapshots.len(), config.num_envs);

        let mut replacements = Vec::with_capacity(config.num_envs);
        for env_idx in 0..config.num_envs {
            if !reset_mask[env_idx] {
                replacements.push(None);
                continue;
            }
            if let Some(snapshot) = &snapshots[env_idx] {
                replacements.push(Some((snapshot.clone(), 0)));
                continue;
            }

            let mut env = self.envs[env_idx].clone();
            let mut rng = seeds[env_idx]
                .map(XorShift64::from_explicit_seed)
                .unwrap_or_else(|| self.rngs[env_idx].clone());
            let active_state_index = if self.state_catalog.is_empty() {
                env.reset();
                env.prime_cold_boot();
                -1
            } else {
                let state_index = state_indices[env_idx] as usize;
                env.load_fceu_state(&self.state_catalog[state_index].data)?;
                state_index as i32
            };
            let noop_reset_count = apply_noop_reset_to(config.noop_reset_max, &mut env, &mut rng);
            replacements.push(Some((
                LiveSnapshot {
                    env,
                    active_state_index,
                    last_action: 0,
                    rng,
                    observation: Vec::new(),
                },
                noop_reset_count,
            )));
        }

        for (env_idx, replacement) in replacements.into_iter().enumerate() {
            let Some((replacement, noop_reset_count)) = replacement else {
                continue;
            };
            self.envs[env_idx] = replacement.env;
            self.active_state_indices[env_idx] = replacement.active_state_index;
            self.last_actions[env_idx] = replacement.last_action;
            self.rngs[env_idx] = replacement.rng;
            self.last_noop_reset_counts[env_idx] = noop_reset_count as i64;
            self.pending_reset[env_idx] = false;
            let start = env_idx * obs_stride;
            let obs_chunk = &mut obs[start..start + obs_stride];
            if replacement.observation.is_empty() {
                write_reset_stack(
                    config,
                    &self.resize_plan,
                    &self.envs[env_idx],
                    &mut self.scratch[env_idx],
                    obs_chunk,
                );
            } else {
                obs_chunk.copy_from_slice(&replacement.observation);
            }
        }
        self.refresh_visual_rgb_frames(reset_mask);
        self.any_pending_reset = self.pending_reset.iter().any(|pending| *pending);
        Ok(())
    }

    pub fn state_catalog(&self) -> Vec<String> {
        self.state_catalog
            .iter()
            .map(|state| state.name.clone())
            .collect()
    }

    pub fn active_state_indices(&self) -> &[i32] {
        &self.active_state_indices
    }

    pub fn last_noop_reset_counts(&self) -> &[i64] {
        &self.last_noop_reset_counts
    }

    pub fn rgb_frames_hwc_into(&mut self, dst: &mut [u8]) {
        let frame_stride = visual_rgb_frame_len();
        debug_assert_eq!(dst.len(), self.config.num_envs * frame_stride);
        if !self.visual_rgb_active {
            // Keep the training path allocation-free; intermediate visual frames
            // are retained only after a caller actually requests RGB rendering.
            self.visual_rgb_active = true;
            let visual_scratch_len = visual_rgb_scratch_len();
            let base_scratch_len = scratch_len(self.config);
            for scratch in &mut self.scratch {
                scratch.resize(base_scratch_len + visual_scratch_len, 0);
            }
            let all_envs = vec![true; self.config.num_envs];
            self.refresh_visual_rgb_frames(&all_envs);
        }
        for env_idx in 0..self.config.num_envs {
            let start = env_idx * frame_stride;
            let base = scratch_len(self.config);
            let cached_planar = &self.scratch[env_idx][base..base + frame_stride];
            planar_rgb_to_hwc(cached_planar, &mut dst[start..start + frame_stride]);
        }
    }

    fn refresh_visual_rgb_frames(&mut self, refresh_mask: &[bool]) {
        if !self.visual_rgb_active {
            return;
        }
        let base = scratch_len(self.config);
        let frame_len = visual_rgb_frame_len();
        for (env_idx, &selected) in refresh_mask.iter().enumerate() {
            if selected {
                self.envs[env_idx].write_rgb_visible_frame_cropped(
                    &mut self.scratch[env_idx][base..base + frame_len],
                    0,
                    VISIBLE_FRAME_HEIGHT,
                );
            }
        }
    }

    pub fn seed(&mut self, seed: u64) {
        for (env_idx, rng) in self.rngs.iter_mut().enumerate() {
            *rng = XorShift64::from_explicit_seed(seed.wrapping_add(env_idx as u64));
        }
    }

    pub fn has_pending_reset(&self) -> bool {
        self.any_pending_reset
    }

    pub fn enable_profiler(&mut self) {
        self.profiler = Some(Profiler::new());
        self.profile_shards = (0..self.config.num_envs).map(|_| Profiler::new()).collect();
    }

    pub fn reset_profiler(&mut self) {
        if let Some(profiler) = &mut self.profiler {
            profiler.clear();
        }
        for shard in &mut self.profile_shards {
            shard.clear();
        }
    }

    pub fn disable_profiler(&mut self) {
        self.profiler = None;
        self.profile_shards.clear();
    }

    pub fn profiler_snapshot_json(&self, top_n: usize) -> Option<String> {
        let mut merged = self.profiler.clone()?;
        for shard in &self.profile_shards {
            merged.add(shard);
        }
        Some(merged.to_json(top_n))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn info_into(
        &self,
        x_pos: &mut [u16],
        coins: &mut [u8],
        level_hi: &mut [i16],
        level_lo: &mut [i16],
        lives: &mut [i16],
        score: &mut [u32],
        scrolling: &mut [i16],
        time: &mut [u16],
        xscroll_hi: &mut [u8],
        xscroll_lo: &mut [u8],
    ) {
        for env_idx in 0..self.config.num_envs {
            write_info_from_env(
                &self.envs[env_idx],
                &mut x_pos[env_idx],
                &mut coins[env_idx],
                &mut level_hi[env_idx],
                &mut level_lo[env_idx],
                &mut lives[env_idx],
                &mut score[env_idx],
                &mut scrolling[env_idx],
                &mut time[env_idx],
                &mut xscroll_hi[env_idx],
                &mut xscroll_lo[env_idx],
            );
        }
    }

    pub fn extra_info_width(&self) -> usize {
        self.extra_info_width
    }

    pub fn extra_info_into(&self, output: &mut [i64]) {
        debug_assert_eq!(output.len(), self.config.num_envs * self.extra_info_width);
        if self.extra_info_width == 0 {
            return;
        }
        if self.config.num_threads > 1 && self.config.num_envs >= self.config.parallel_env_threshold
        {
            let ids = &self.extra_info_ids;
            self.envs
                .par_iter()
                .zip(output.par_chunks_mut(self.extra_info_width))
                .for_each(|(env, output)| {
                    let decoded = decode_extra_info(env.ram(), ids, output);
                    debug_assert!(decoded);
                });
        } else {
            for (env, output) in self
                .envs
                .iter()
                .zip(output.chunks_mut(self.extra_info_width))
            {
                let decoded = decode_extra_info(env.ram(), &self.extra_info_ids, output);
                debug_assert!(decoded);
            }
        }
    }

    pub fn ram_into(&self, output: &mut [u8]) {
        debug_assert_eq!(output.len(), self.config.num_envs * 2048);
        for (env, output) in self.envs.iter().zip(output.chunks_mut(2048)) {
            output.copy_from_slice(env.ram());
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_into(
        &mut self,
        actions: &[u8],
        obs: &mut [u8],
        rewards: &mut [f32],
        terminated: &mut [bool],
        truncated: &mut [bool],
        x_pos: &mut [u16],
        coins: &mut [u8],
        level_hi: &mut [i16],
        level_lo: &mut [i16],
        lives: &mut [i16],
        score: &mut [u32],
        scrolling: &mut [i16],
        time: &mut [u16],
        xscroll_hi: &mut [u8],
        xscroll_lo: &mut [u8],
    ) {
        if self.profiler.is_some() {
            self.step_into_profiled(
                actions, obs, rewards, terminated, truncated, x_pos, coins, level_hi, level_lo,
                lives, score, scrolling, time, xscroll_hi, xscroll_lo,
            );
            return;
        }

        let config = self.config;
        let visual_rgb_active = self.visual_rgb_active;
        let obs_stride = config.obs_len_per_env();
        let effective_actions_storage;
        let actions = if config.sticky_action_prob > 0.0 {
            effective_actions_storage = self.effective_actions(actions);
            effective_actions_storage.as_slice()
        } else {
            self.last_actions.copy_from_slice(actions);
            actions
        };
        if config.num_threads > 1 && config.num_envs >= config.parallel_env_threshold {
            let resize_plan = &self.resize_plan;
            self.envs
                .par_iter_mut()
                .zip(self.scratch.par_iter_mut())
                .zip(actions.par_iter())
                .zip(obs.par_chunks_mut(obs_stride))
                .zip(rewards.par_iter_mut())
                .zip(terminated.par_iter_mut())
                .zip(truncated.par_iter_mut())
                .zip(x_pos.par_iter_mut())
                .zip(coins.par_iter_mut())
                .zip(level_hi.par_iter_mut())
                .zip(level_lo.par_iter_mut())
                .zip(lives.par_iter_mut())
                .zip(score.par_iter_mut())
                .zip(scrolling.par_iter_mut())
                .zip(time.par_iter_mut())
                .zip(xscroll_hi.par_iter_mut())
                .zip(xscroll_lo.par_iter_mut())
                .for_each(|zipped| {
                    let (zipped, xscroll_lo_out) = zipped;
                    let (zipped, xscroll_hi_out) = zipped;
                    let (zipped, time_out) = zipped;
                    let (zipped, scrolling_out) = zipped;
                    let (zipped, score_out) = zipped;
                    let (zipped, lives_out) = zipped;
                    let (zipped, level_lo_out) = zipped;
                    let (zipped, level_hi_out) = zipped;
                    let (zipped, coins_out) = zipped;
                    let (zipped, x_out) = zipped;
                    let (zipped, truncated_out) = zipped;
                    let (zipped, terminated_out) = zipped;
                    let (zipped, reward_out) = zipped;
                    let (zipped, obs_chunk) = zipped;
                    let ((env, scratch), action) = zipped;
                    step_one(
                        config,
                        resize_plan,
                        env,
                        scratch,
                        visual_rgb_active,
                        *action,
                        obs_chunk,
                        reward_out,
                        terminated_out,
                        truncated_out,
                        x_out,
                        coins_out,
                        level_hi_out,
                        level_lo_out,
                        lives_out,
                        score_out,
                        scrolling_out,
                        time_out,
                        xscroll_hi_out,
                        xscroll_lo_out,
                    );
                });
        } else {
            for env_idx in 0..config.num_envs {
                let start = env_idx * obs_stride;
                let end = start + obs_stride;
                step_one(
                    config,
                    &self.resize_plan,
                    &mut self.envs[env_idx],
                    &mut self.scratch[env_idx],
                    visual_rgb_active,
                    actions[env_idx],
                    &mut obs[start..end],
                    &mut rewards[env_idx],
                    &mut terminated[env_idx],
                    &mut truncated[env_idx],
                    &mut x_pos[env_idx],
                    &mut coins[env_idx],
                    &mut level_hi[env_idx],
                    &mut level_lo[env_idx],
                    &mut lives[env_idx],
                    &mut score[env_idx],
                    &mut scrolling[env_idx],
                    &mut time[env_idx],
                    &mut xscroll_hi[env_idx],
                    &mut xscroll_lo[env_idx],
                );
            }
        }

        if terminated.iter().any(|done| *done) || truncated.iter().any(|done| *done) {
            for env_idx in 0..config.num_envs {
                self.pending_reset[env_idx] = terminated[env_idx] || truncated[env_idx];
            }
            self.any_pending_reset = true;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_into_profiled(
        &mut self,
        actions: &[u8],
        obs: &mut [u8],
        rewards: &mut [f32],
        terminated: &mut [bool],
        truncated: &mut [bool],
        x_pos: &mut [u16],
        coins: &mut [u8],
        level_hi: &mut [i16],
        level_lo: &mut [i16],
        lives: &mut [i16],
        score: &mut [u32],
        scrolling: &mut [i16],
        time: &mut [u16],
        xscroll_hi: &mut [u8],
        xscroll_lo: &mut [u8],
    ) {
        if self.profile_shards.len() != self.config.num_envs {
            self.profile_shards = (0..self.config.num_envs).map(|_| Profiler::new()).collect();
        }
        if let Some(profiler) = &mut self.profiler {
            profiler.record_batch_step(self.config.num_envs);
        }

        let config = self.config;
        let visual_rgb_active = self.visual_rgb_active;
        let obs_stride = config.obs_len_per_env();
        let effective_actions_storage;
        let actions = if config.sticky_action_prob > 0.0 {
            effective_actions_storage = self.effective_actions(actions);
            effective_actions_storage.as_slice()
        } else {
            self.last_actions.copy_from_slice(actions);
            actions
        };
        if config.num_threads > 1 && config.num_envs >= config.parallel_env_threshold {
            let resize_plan = &self.resize_plan;
            self.envs
                .par_iter_mut()
                .zip(self.scratch.par_iter_mut())
                .zip(actions.par_iter())
                .zip(obs.par_chunks_mut(obs_stride))
                .zip(rewards.par_iter_mut())
                .zip(terminated.par_iter_mut())
                .zip(truncated.par_iter_mut())
                .zip(x_pos.par_iter_mut())
                .zip(coins.par_iter_mut())
                .zip(level_hi.par_iter_mut())
                .zip(level_lo.par_iter_mut())
                .zip(lives.par_iter_mut())
                .zip(score.par_iter_mut())
                .zip(scrolling.par_iter_mut())
                .zip(time.par_iter_mut())
                .zip(xscroll_hi.par_iter_mut())
                .zip(xscroll_lo.par_iter_mut())
                .zip(self.profile_shards.par_iter_mut())
                .for_each(|zipped| {
                    let (zipped, profiler) = zipped;
                    let (zipped, xscroll_lo_out) = zipped;
                    let (zipped, xscroll_hi_out) = zipped;
                    let (zipped, time_out) = zipped;
                    let (zipped, scrolling_out) = zipped;
                    let (zipped, score_out) = zipped;
                    let (zipped, lives_out) = zipped;
                    let (zipped, level_lo_out) = zipped;
                    let (zipped, level_hi_out) = zipped;
                    let (zipped, coins_out) = zipped;
                    let (zipped, x_out) = zipped;
                    let (zipped, truncated_out) = zipped;
                    let (zipped, terminated_out) = zipped;
                    let (zipped, reward_out) = zipped;
                    let (zipped, obs_chunk) = zipped;
                    let ((env, scratch), action) = zipped;
                    step_one_profiled(
                        config,
                        resize_plan,
                        env,
                        scratch,
                        visual_rgb_active,
                        *action,
                        obs_chunk,
                        reward_out,
                        terminated_out,
                        truncated_out,
                        x_out,
                        coins_out,
                        level_hi_out,
                        level_lo_out,
                        lives_out,
                        score_out,
                        scrolling_out,
                        time_out,
                        xscroll_hi_out,
                        xscroll_lo_out,
                        profiler,
                    );
                });
        } else {
            for env_idx in 0..config.num_envs {
                let start = env_idx * obs_stride;
                let end = start + obs_stride;
                step_one_profiled(
                    config,
                    &self.resize_plan,
                    &mut self.envs[env_idx],
                    &mut self.scratch[env_idx],
                    visual_rgb_active,
                    actions[env_idx],
                    &mut obs[start..end],
                    &mut rewards[env_idx],
                    &mut terminated[env_idx],
                    &mut truncated[env_idx],
                    &mut x_pos[env_idx],
                    &mut coins[env_idx],
                    &mut level_hi[env_idx],
                    &mut level_lo[env_idx],
                    &mut lives[env_idx],
                    &mut score[env_idx],
                    &mut scrolling[env_idx],
                    &mut time[env_idx],
                    &mut xscroll_hi[env_idx],
                    &mut xscroll_lo[env_idx],
                    &mut self.profile_shards[env_idx],
                );
            }
        }

        if terminated.iter().any(|done| *done) || truncated.iter().any(|done| *done) {
            for env_idx in 0..config.num_envs {
                self.pending_reset[env_idx] = terminated[env_idx] || truncated[env_idx];
            }
            self.any_pending_reset = true;
        }
    }

    fn reset_one_env(&mut self, env_idx: usize, state_index: i32) -> Result<usize, StateLoadError> {
        if self.state_catalog.is_empty() {
            self.envs[env_idx].reset();
            self.envs[env_idx].prime_cold_boot();
            self.active_state_indices[env_idx] = -1;
            self.last_actions[env_idx] = 0;
            return Ok(self.apply_noop_reset(env_idx));
        }

        let state_index = state_index as usize;
        self.envs[env_idx].load_fceu_state(&self.state_catalog[state_index].data)?;
        self.active_state_indices[env_idx] = state_index as i32;
        self.last_actions[env_idx] = 0;
        Ok(self.apply_noop_reset(env_idx))
    }

    pub fn env_ram(&self, env_idx: usize) -> Option<&[u8; 2048]> {
        self.envs.get(env_idx).map(|env| env.ram())
    }

    pub fn env_oam(&self, env_idx: usize) -> Option<&[u8; 256]> {
        self.envs.get(env_idx).map(|env| env.oam())
    }

    pub fn env_bg_pixel(&self, env_idx: usize, x: usize, y: usize) -> Option<(u8, bool)> {
        self.envs.get(env_idx).map(|env| env.debug_bg_pixel(x, y))
    }
}

#[derive(Clone)]
pub struct InitialState {
    name: String,
    data: Vec<u8>,
}

impl InitialState {
    pub fn new(name: String, data: Vec<u8>) -> Self {
        Self { name, data }
    }
}

#[derive(Clone)]
struct XorShift64 {
    state: u64,
}

fn apply_noop_reset_to(
    noop_reset_max: usize,
    env: &mut NesEmulator,
    rng: &mut XorShift64,
) -> usize {
    if noop_reset_max == 0 {
        return 0;
    }
    let noop_count = sample_noop_reset_count(noop_reset_max, rng);
    for _ in 0..noop_count {
        env.step_frame(0);
        if env.is_done() {
            break;
        }
    }
    noop_count
}

fn sample_noop_reset_count(noop_reset_max: usize, rng: &mut XorShift64) -> usize {
    if noop_reset_max == 0 {
        0
    } else {
        1 + rng.next_bounded_usize(noop_reset_max)
    }
}

impl XorShift64 {
    fn from_explicit_seed(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    fn new(seed: u64) -> Self {
        let state = if seed == 0 {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos() as u64)
                .unwrap_or(0x9e37_79b9_7f4a_7c15)
                ^ 0x9e37_79b9_7f4a_7c15
        } else {
            seed
        };
        Self {
            state: state.max(1),
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut value = self.state;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.state = value;
        value
    }

    fn next_unit_f64(&mut self) -> f64 {
        const DENOM: f64 = (1u64 << 53) as f64;
        ((self.next_u64() >> 11) as f64) / DENOM
    }

    fn next_bounded_usize(&mut self, upper_exclusive: usize) -> usize {
        if upper_exclusive <= 1 {
            return 0;
        }
        (self.next_u64() % upper_exclusive as u64) as usize
    }
}

struct VecSnapshotReader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> VecSnapshotReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(&mut self, count: usize, field: &str) -> Result<&'a [u8], String> {
        let end = self
            .offset
            .checked_add(count)
            .ok_or_else(|| format!("portable snapshot {field} length overflow"))?;
        let value = self.bytes.get(self.offset..end).ok_or_else(|| {
            format!(
                "portable snapshot is truncated at {field}: need {count} bytes, have {}",
                self.bytes.len().saturating_sub(self.offset)
            )
        })?;
        self.offset = end;
        Ok(value)
    }

    fn expect(&mut self, expected: &[u8], field: &str) -> Result<(), String> {
        if self.take(expected.len(), field)? != expected {
            return Err(format!("portable snapshot has invalid {field}"));
        }
        Ok(())
    }

    fn u8(&mut self, field: &str) -> Result<u8, String> {
        Ok(self.take(1, field)?[0])
    }

    fn u32(&mut self, field: &str) -> Result<u32, String> {
        let bytes: [u8; 4] = self
            .take(4, field)?
            .try_into()
            .expect("snapshot reader returned the requested field width");
        Ok(u32::from_le_bytes(bytes))
    }

    fn i32(&mut self, field: &str) -> Result<i32, String> {
        let bytes: [u8; 4] = self
            .take(4, field)?
            .try_into()
            .expect("snapshot reader returned the requested field width");
        Ok(i32::from_le_bytes(bytes))
    }

    fn u64(&mut self, field: &str) -> Result<u64, String> {
        let bytes: [u8; 8] = self
            .take(8, field)?
            .try_into()
            .expect("snapshot reader returned the requested field width");
        Ok(u64::from_le_bytes(bytes))
    }

    fn finish(&self) -> Result<(), String> {
        if self.offset != self.bytes.len() {
            return Err(format!(
                "portable snapshot has {} trailing bytes",
                self.bytes.len() - self.offset
            ));
        }
        Ok(())
    }
}

fn planar_rgb_to_hwc(src: &[u8], dst: &mut [u8]) {
    let plane = VISIBLE_FRAME_WIDTH * VISIBLE_FRAME_HEIGHT;
    for idx in 0..plane {
        let out = idx * RGB_CHANNELS;
        dst[out] = src[idx];
        dst[out + 1] = src[plane + idx];
        dst[out + 2] = src[plane * 2 + idx];
    }
}

#[inline]
fn visual_rgb_frame_len() -> usize {
    VISIBLE_FRAME_WIDTH * VISIBLE_FRAME_HEIGHT * RGB_CHANNELS
}

fn visual_rgb_scratch_len() -> usize {
    2 * visual_rgb_frame_len()
}

struct VisualFrameAccumulator<'a> {
    frame_a: &'a mut [u8],
    frame_b: &'a mut [u8],
    count: usize,
}

impl<'a> VisualFrameAccumulator<'a> {
    fn new(scratch: &'a mut [u8], active: bool) -> Option<Self> {
        if !active {
            return None;
        }
        let frame_len = visual_rgb_frame_len();
        debug_assert_eq!(scratch.len(), visual_rgb_scratch_len());
        let (frame_a, frame_b) = scratch.split_at_mut(frame_len);
        Some(Self {
            frame_a,
            frame_b,
            count: 0,
        })
    }

    fn capture(&mut self, env: &NesEmulator) {
        let target = if self.count & 1 == 0 {
            &mut *self.frame_a
        } else {
            &mut *self.frame_b
        };
        env.write_rgb_visible_frame_cropped(target, 0, VISIBLE_FRAME_HEIGHT);
        self.count += 1;
    }

    fn finish(&mut self) {
        if self.count == 0 {
            return;
        }
        if self.count == 1 {
            return;
        }
        // Stable Retro exposes the final native frame produced by a skipped
        // transition. Keep that exact public rendering contract even when a
        // game intentionally flickers sprites on the final frame.
        if self.count & 1 == 0 {
            self.frame_a.copy_from_slice(self.frame_b);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_info_from_env(
    env: &NesEmulator,
    x_out: &mut u16,
    coins_out: &mut u8,
    level_hi_out: &mut i16,
    level_lo_out: &mut i16,
    lives_out: &mut i16,
    score_out: &mut u32,
    scrolling_out: &mut i16,
    time_out: &mut u16,
    xscroll_hi_out: &mut u8,
    xscroll_lo_out: &mut u8,
) {
    let signals = env.signals();
    *x_out = signals.x_pos;
    *coins_out = signals.coins;
    *level_hi_out = signals.level_hi;
    *level_lo_out = signals.level_lo;
    *lives_out = signals.lives;
    *score_out = signals.score;
    *scrolling_out = signals.scrolling;
    *time_out = signals.time;
    *xscroll_hi_out = signals.xscroll_hi;
    *xscroll_lo_out = signals.xscroll_lo;
}

fn step_pooled_frames(
    config: VecEnvConfig,
    env: &mut NesEmulator,
    controller_state: u8,
    mut frames: [&mut [u8]; 2],
    mut profiler: Option<&mut Profiler>,
) -> (f32, bool, usize) {
    let joint_palette = config.uses_default_gray_mask_top_area_resize();
    let first_needed = config
        .frame_skip
        .saturating_sub(if joint_palette { 1 } else { 2 });
    let mut previous = None;
    let mut reward = 0.0;
    for index in 0..config.frame_skip {
        reward += match &mut profiler {
            Some(profiler) => env.step_frame_profiled(controller_state, profiler),
            None => env.step_frame(controller_state),
        };
        let done = env.is_done();
        if !done && index < first_needed {
            // The final pair or an early game over may need this frame.
            previous = Some(env.ppu.clone());
            continue;
        }

        if let Some(ppu) = previous.as_ref().filter(|_| joint_palette) {
            let start = profiler.as_ref().map(|_| Instant::now());
            if index & 1 == 0 {
                frames.swap(0, 1);
            }
            let [first, second] = frames;
            let top_len = DEFAULT_MASK_CROP_TOP * VISIBLE_FRAME_WIDTH;
            ppu.write_default_palette_frame_pair(
                &env.ppu,
                [&mut first[top_len..], &mut second[top_len..]],
            );
            if let (Some(profiler), Some(start)) = (&mut profiler, start) {
                profiler.record_render(start.elapsed());
            }
            return (reward, done, index + 1);
        }

        if done {
            if let Some(ppu) = previous.as_ref() {
                write_pooled_source_frame(config, ppu, frames[(index - 1) & 1], &mut profiler);
            }
        }
        write_pooled_source_frame(config, &env.ppu, frames[index & 1], &mut profiler);
        if done {
            return (reward, true, index + 1);
        }
        previous = None;
    }
    (reward, false, config.frame_skip)
}

fn write_pooled_source_frame(
    config: VecEnvConfig,
    ppu: &Ppu,
    dst: &mut [u8],
    profiler: &mut Option<&mut Profiler>,
) {
    let start = profiler.as_ref().map(|_| Instant::now());
    if config.uses_default_gray_mask_top_area_resize() {
        let top_len = DEFAULT_MASK_CROP_TOP * VISIBLE_FRAME_WIDTH;
        ppu.write_visible_palette_frame_region(
            &mut dst[top_len..],
            DEFAULT_MASK_CROP_TOP,
            0,
            VISIBLE_FRAME_WIDTH,
            VISIBLE_FRAME_HEIGHT - DEFAULT_MASK_CROP_TOP,
        );
    } else {
        write_rgb_source_frame(config, ppu, dst);
    }
    if let (Some(profiler), Some(start)) = (profiler, start) {
        profiler.record_render(start.elapsed());
    }
}

#[allow(clippy::too_many_arguments)]
fn step_one(
    config: VecEnvConfig,
    resize_plan: &AreaResizePlan,
    env: &mut NesEmulator,
    scratch: &mut [u8],
    visual_rgb_active: bool,
    controller_state: u8,
    obs_chunk: &mut [u8],
    reward_out: &mut f32,
    terminated_out: &mut bool,
    truncated_out: &mut bool,
    x_out: &mut u16,
    coins_out: &mut u8,
    level_hi_out: &mut i16,
    level_lo_out: &mut i16,
    lives_out: &mut i16,
    score_out: &mut u32,
    scrolling_out: &mut i16,
    time_out: &mut u16,
    xscroll_hi_out: &mut u8,
    xscroll_lo_out: &mut u8,
) {
    let base_scratch_len = scratch_len(config);
    let (scratch, visual_scratch) = scratch.split_at_mut(base_scratch_len);
    let mut visual_frames = VisualFrameAccumulator::new(visual_scratch, visual_rgb_active);
    let mut reward = 0.0;
    let mut done = false;
    if config.frame_maxpool {
        let source_len = pooled_source_frame_len(config);
        let (frame_a, frame_b_rest) = scratch.split_at_mut(source_len);
        let frame_b = &mut frame_b_rest[..source_len];
        let recent_count;
        (reward, done, recent_count) =
            step_pooled_frames(config, env, controller_state, [frame_a, frame_b], None);
        if let Some(visual_frames) = &mut visual_frames {
            visual_frames.capture(env);
        }
        shift_stack_left(config, obs_chunk);
        write_maxpooled_rgb_frame_to_last_stack_slot(
            config,
            resize_plan,
            frame_a,
            frame_b,
            recent_count,
            obs_chunk,
        );
    } else {
        for _ in 0..config.frame_skip {
            reward += env.step_frame(controller_state);
            if let Some(visual_frames) = &mut visual_frames {
                visual_frames.capture(env);
            }
            done = env.is_done();
            if done {
                break;
            }
        }
        shift_stack_left(config, obs_chunk);
        write_current_frame_to_last_stack_slot(config, resize_plan, env, scratch, obs_chunk);
    }
    if let Some(visual_frames) = &mut visual_frames {
        visual_frames.finish();
    }

    *reward_out = reward;
    *terminated_out = done;
    *truncated_out = false;
    write_info_from_env(
        env,
        x_out,
        coins_out,
        level_hi_out,
        level_lo_out,
        lives_out,
        score_out,
        scrolling_out,
        time_out,
        xscroll_hi_out,
        xscroll_lo_out,
    );
}

#[allow(clippy::too_many_arguments)]
fn step_one_profiled(
    config: VecEnvConfig,
    resize_plan: &AreaResizePlan,
    env: &mut NesEmulator,
    scratch: &mut [u8],
    visual_rgb_active: bool,
    controller_state: u8,
    obs_chunk: &mut [u8],
    reward_out: &mut f32,
    terminated_out: &mut bool,
    truncated_out: &mut bool,
    x_out: &mut u16,
    coins_out: &mut u8,
    level_hi_out: &mut i16,
    level_lo_out: &mut i16,
    lives_out: &mut i16,
    score_out: &mut u32,
    scrolling_out: &mut i16,
    time_out: &mut u16,
    xscroll_hi_out: &mut u8,
    xscroll_lo_out: &mut u8,
    profiler: &mut Profiler,
) {
    let base_scratch_len = scratch_len(config);
    let (scratch, visual_scratch) = scratch.split_at_mut(base_scratch_len);
    let mut visual_frames = VisualFrameAccumulator::new(visual_scratch, visual_rgb_active);
    let mut reward = 0.0;
    let mut done = false;
    if config.frame_maxpool {
        let source_len = pooled_source_frame_len(config);
        let (frame_a, frame_b_rest) = scratch.split_at_mut(source_len);
        let frame_b = &mut frame_b_rest[..source_len];
        let recent_count;
        (reward, done, recent_count) = step_pooled_frames(
            config,
            env,
            controller_state,
            [frame_a, frame_b],
            Some(profiler),
        );
        if let Some(visual_frames) = &mut visual_frames {
            let render_start = Instant::now();
            visual_frames.capture(env);
            profiler.record_render(render_start.elapsed());
        }
        let shift_start = Instant::now();
        shift_stack_left(config, obs_chunk);
        profiler.record_stack_shift(shift_start.elapsed());
        let resize_start = Instant::now();
        write_maxpooled_rgb_frame_to_last_stack_slot(
            config,
            resize_plan,
            frame_a,
            frame_b,
            recent_count,
            obs_chunk,
        );
        profiler.record_resize(resize_start.elapsed());
    } else {
        for _ in 0..config.frame_skip {
            reward += env.step_frame_profiled(controller_state, profiler);
            if let Some(visual_frames) = &mut visual_frames {
                let render_start = Instant::now();
                visual_frames.capture(env);
                profiler.record_render(render_start.elapsed());
            }
            done = env.is_done();
            if done {
                break;
            }
        }
        let shift_start = Instant::now();
        shift_stack_left(config, obs_chunk);
        profiler.record_stack_shift(shift_start.elapsed());
        write_current_frame_to_last_stack_slot_profiled(
            config,
            resize_plan,
            env,
            scratch,
            obs_chunk,
            profiler,
        );
    }
    if let Some(visual_frames) = &mut visual_frames {
        visual_frames.finish();
    }

    *reward_out = reward;
    *terminated_out = done;
    *truncated_out = false;
    write_info_from_env(
        env,
        x_out,
        coins_out,
        level_hi_out,
        level_lo_out,
        lives_out,
        score_out,
        scrolling_out,
        time_out,
        xscroll_hi_out,
        xscroll_lo_out,
    );
}

fn write_reset_stack(
    config: VecEnvConfig,
    resize_plan: &AreaResizePlan,
    env: &NesEmulator,
    scratch: &mut [u8],
    obs_chunk: &mut [u8],
) {
    let frame_len = frame_len(config);
    for stack_i in 0..config.frame_stack {
        let dst_start = stack_i * frame_len;
        let dst_end = dst_start + frame_len;
        write_current_frame(
            config,
            resize_plan,
            env,
            scratch,
            &mut obs_chunk[dst_start..dst_end],
        );
    }
}

fn shift_stack_left(config: VecEnvConfig, obs_chunk: &mut [u8]) {
    if config.frame_stack <= 1 {
        return;
    }

    let frame_len = frame_len(config);
    let move_len = (config.frame_stack - 1) * frame_len;
    obs_chunk.copy_within(frame_len..frame_len + move_len, 0);
}

fn write_current_frame_to_last_stack_slot(
    config: VecEnvConfig,
    resize_plan: &AreaResizePlan,
    env: &NesEmulator,
    scratch: &mut [u8],
    obs_chunk: &mut [u8],
) {
    let frame_len = frame_len(config);
    let dst_start = (config.frame_stack - 1) * frame_len;
    let dst_end = dst_start + frame_len;
    write_current_frame(
        config,
        resize_plan,
        env,
        scratch,
        &mut obs_chunk[dst_start..dst_end],
    );
}

fn write_current_frame_to_last_stack_slot_profiled(
    config: VecEnvConfig,
    resize_plan: &AreaResizePlan,
    env: &NesEmulator,
    scratch: &mut [u8],
    obs_chunk: &mut [u8],
    profiler: &mut Profiler,
) {
    let frame_len = frame_len(config);
    let dst_start = (config.frame_stack - 1) * frame_len;
    let dst_end = dst_start + frame_len;
    write_current_frame_profiled(
        config,
        resize_plan,
        env,
        scratch,
        &mut obs_chunk[dst_start..dst_end],
        profiler,
    );
}

fn write_maxpooled_rgb_frame_to_last_stack_slot(
    config: VecEnvConfig,
    resize_plan: &AreaResizePlan,
    frame_a: &mut [u8],
    frame_b: &[u8],
    recent_count: usize,
    obs_chunk: &mut [u8],
) {
    let frame_len = frame_len(config);
    let dst_start = (config.frame_stack - 1) * frame_len;
    let dst = &mut obs_chunk[dst_start..dst_start + frame_len];
    if recent_count == 0 {
        return;
    }
    if config.uses_default_gray_mask_top_area_resize() {
        let top_len = DEFAULT_MASK_CROP_TOP * VISIBLE_FRAME_WIDTH;
        for pixel in top_len..frame_a.len() {
            let color = frame_a[pixel];
            let second = if recent_count == 1 {
                color
            } else {
                frame_b[pixel]
            };
            frame_a[pixel] = max_pooled_palette_gray(color, second);
        }
        resize_full_gray_area_mask_top_32(frame_a, dst, config.crop_fill);
        return;
    }
    if recent_count == 1 {
        process_rgb_source_frame(config, resize_plan, frame_a, dst);
        return;
    }
    if config.grayscale && config.needs_resize() && config.resize_algorithm == ResizeAlgorithm::Area
    {
        let plane = resize_plan.src_width * resize_plan.src_height;
        let (red_a, other_a) = frame_a.split_at_mut(plane);
        let (green_a, blue_a) = other_a.split_at(plane);
        let (red_b, other_b) = frame_b.split_at(plane);
        let (green_b, blue_b) = other_b.split_at(plane);
        // Store the grayscale plane in the first input frame's red plane.
        for pixel in 0..plane {
            red_a[pixel] = rgb_to_gray(
                red_a[pixel].max(red_b[pixel]),
                green_a[pixel].max(green_b[pixel]),
                blue_a[pixel].max(blue_b[pixel]),
            );
        }
        resize_frame_area(config, resize_plan, red_a, dst);
        return;
    }
    let source_len = rgb_source_frame_len(config);
    for idx in 0..source_len {
        frame_a[idx] = frame_a[idx].max(frame_b[idx]);
    }
    process_rgb_source_frame(config, resize_plan, &frame_a[..source_len], dst);
}

fn write_current_frame(
    config: VecEnvConfig,
    resize_plan: &AreaResizePlan,
    env: &NesEmulator,
    scratch: &mut [u8],
    dst: &mut [u8],
) {
    if config.uses_default_gray_area_resize() {
        env.write_gray_frame_cropped_area_84x84(dst, scratch);
        return;
    }
    if config.uses_default_gray_mask_top_area_resize() {
        write_default_gray_mask_top_area_frame(config, resize_plan, env, scratch, dst);
        return;
    }

    if config.needs_resize() {
        let native_len = native_frame_len(config);
        let native = &mut scratch[..native_len];
        write_native_frame(config, env, native);
        resize_frame(config, resize_plan, native, dst);
    } else {
        write_native_frame(config, env, dst);
    }
}

fn write_current_frame_profiled(
    config: VecEnvConfig,
    resize_plan: &AreaResizePlan,
    env: &NesEmulator,
    scratch: &mut [u8],
    dst: &mut [u8],
    profiler: &mut Profiler,
) {
    if config.uses_default_gray_area_resize() {
        let start = Instant::now();
        env.write_gray_frame_cropped_area_84x84(dst, scratch);
        profiler.record_render(start.elapsed());
        return;
    }
    if config.uses_default_gray_mask_top_area_resize() {
        let render_start = Instant::now();
        write_default_gray_mask_top_area_frame(config, resize_plan, env, scratch, dst);
        profiler.record_render(render_start.elapsed());
        return;
    }

    if config.needs_resize() {
        let native_len = native_frame_len(config);
        let native = &mut scratch[..native_len];
        let render_start = Instant::now();
        write_native_frame(config, env, native);
        profiler.record_render(render_start.elapsed());
        let resize_start = Instant::now();
        resize_frame(config, resize_plan, native, dst);
        profiler.record_resize(resize_start.elapsed());
    } else {
        let start = Instant::now();
        write_native_frame(config, env, dst);
        profiler.record_render(start.elapsed());
    }
}

fn write_default_gray_mask_top_area_frame(
    config: VecEnvConfig,
    resize_plan: &AreaResizePlan,
    env: &NesEmulator,
    scratch: &mut [u8],
    dst: &mut [u8],
) {
    debug_assert_eq!(resize_plan.src_width, DEFAULT_AREA_SRC_WIDTH);
    debug_assert_eq!(resize_plan.src_height, FULL_AREA_SRC_HEIGHT);
    debug_assert_eq!(resize_plan.dst_width, DEFAULT_AREA_DST_WIDTH);
    debug_assert_eq!(resize_plan.dst_height, DEFAULT_AREA_DST_HEIGHT);
    let native_len = VISIBLE_FRAME_WIDTH * VISIBLE_FRAME_HEIGHT;
    let top_len = config.crop_top * VISIBLE_FRAME_WIDTH;
    let native = &mut scratch[..native_len];
    env.write_gray_visible_mask_lower_frame(
        &mut native[top_len..],
        config.crop_top,
        VISIBLE_FRAME_HEIGHT - config.crop_top,
    );
    resize_full_gray_area_mask_top_32(native, dst, config.crop_fill);
}

fn write_native_frame(config: VecEnvConfig, env: &NesEmulator, dst: &mut [u8]) {
    let crop_top = native_crop_top(config);
    let crop_left = native_crop_left(config);
    let width = config.source_width();
    let height = config.source_height();
    if config.grayscale {
        env.write_gray_visible_frame_region(dst, crop_top, crop_left, width, height);
    } else {
        env.write_rgb_visible_frame_region(dst, crop_top, crop_left, width, height);
    }
    if config.crop_mode == CropMode::Mask {
        mask_native_frame(config, dst);
    }
}

fn write_rgb_source_frame(config: VecEnvConfig, ppu: &Ppu, dst: &mut [u8]) {
    let crop_top = native_crop_top(config);
    let crop_left = native_crop_left(config);
    ppu.write_rgb_visible_frame_region(
        dst,
        crop_top,
        crop_left,
        config.source_width(),
        config.source_height(),
    );
    if config.crop_mode == CropMode::Mask {
        mask_native_rgb_frame(config, dst);
    }
}

fn process_rgb_source_frame(
    config: VecEnvConfig,
    plan: &AreaResizePlan,
    src: &[u8],
    dst: &mut [u8],
) {
    if config.grayscale {
        if config.needs_resize() {
            resize_gray_from_rgb_source(config, src, dst, plan);
        } else {
            gray_from_rgb_source(src, dst);
        }
    } else if config.needs_resize() {
        resize_frame(config, plan, src, dst);
    } else {
        dst.copy_from_slice(&src[..frame_len(config)]);
    }
}

#[inline]
fn native_crop_top(config: VecEnvConfig) -> usize {
    match config.crop_mode {
        CropMode::Remove => config.crop_top,
        CropMode::Mask => 0,
    }
}

#[inline]
fn native_crop_left(config: VecEnvConfig) -> usize {
    match config.crop_mode {
        CropMode::Remove => config.crop_left,
        CropMode::Mask => 0,
    }
}

fn mask_native_frame(config: VecEnvConfig, dst: &mut [u8]) {
    if config.grayscale {
        mask_native_plane(config, dst, 0);
    } else {
        mask_native_rgb_frame(config, dst);
    }
}

fn mask_native_rgb_frame(config: VecEnvConfig, dst: &mut [u8]) {
    let plane = config.source_width() * config.source_height();
    for channel in 0..RGB_CHANNELS {
        mask_native_plane(config, dst, channel * plane);
    }
}

fn mask_native_plane(config: VecEnvConfig, dst: &mut [u8], offset: usize) {
    let width = config.source_width();
    let height = config.source_height();
    let fill = config.crop_fill;
    let plane = &mut dst[offset..offset + width * height];

    if config.crop_top > 0 {
        plane[..config.crop_top * width].fill(fill);
    }
    if config.crop_bottom > 0 {
        let start = (height - config.crop_bottom) * width;
        plane[start..].fill(fill);
    }
    if config.crop_left > 0 || config.crop_right > 0 {
        for row in plane.chunks_exact_mut(width) {
            if config.crop_left > 0 {
                row[..config.crop_left].fill(fill);
            }
            if config.crop_right > 0 {
                let start = width - config.crop_right;
                row[start..].fill(fill);
            }
        }
    }
}

#[inline]
fn frame_len(config: VecEnvConfig) -> usize {
    if config.grayscale {
        config.obs_width() * config.obs_height()
    } else {
        config.obs_width() * config.obs_height() * RGB_CHANNELS
    }
}

#[inline]
fn native_frame_len(config: VecEnvConfig) -> usize {
    if config.grayscale {
        config.source_width() * config.source_height()
    } else {
        config.source_width() * config.source_height() * RGB_CHANNELS
    }
}

#[inline]
fn rgb_source_frame_len(config: VecEnvConfig) -> usize {
    config.source_width() * config.source_height() * RGB_CHANNELS
}

fn pooled_source_frame_len(config: VecEnvConfig) -> usize {
    if config.uses_default_gray_mask_top_area_resize() {
        VISIBLE_FRAME_WIDTH * VISIBLE_FRAME_HEIGHT
    } else {
        rgb_source_frame_len(config)
    }
}

#[inline]
fn native_scratch_len(config: VecEnvConfig) -> usize {
    if config.needs_resize() {
        native_frame_len(config)
    } else {
        0
    }
}

#[inline]
fn scratch_len(config: VecEnvConfig) -> usize {
    if config.frame_maxpool {
        2 * pooled_source_frame_len(config)
    } else {
        native_scratch_len(config)
    }
}

fn resize_frame_area(config: VecEnvConfig, plan: &AreaResizePlan, src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(config.resize_algorithm, ResizeAlgorithm::Area);
    if config.grayscale {
        if plan.src_width == DEFAULT_AREA_SRC_WIDTH
            && plan.src_height == DEFAULT_AREA_SRC_HEIGHT
            && plan.dst_width == DEFAULT_AREA_DST_WIDTH
            && plan.dst_height == DEFAULT_AREA_DST_HEIGHT
        {
            resize_default_gray_area(src, dst);
            return;
        }
        if plan.src_width == DEFAULT_AREA_SRC_WIDTH
            && plan.src_height == FULL_AREA_SRC_HEIGHT
            && plan.dst_width == DEFAULT_AREA_DST_WIDTH
            && plan.dst_height == DEFAULT_AREA_DST_HEIGHT
        {
            resize_full_gray_area(src, dst);
            return;
        }
        resize_plane_area(src, dst, plan, 0, 0);
    } else {
        let src_plane = plan.src_width * plan.src_height;
        let dst_plane = plan.dst_width * plan.dst_height;
        for channel in 0..RGB_CHANNELS {
            resize_plane_area(src, dst, plan, channel * src_plane, channel * dst_plane);
        }
    }
}

fn resize_default_gray_area(src: &[u8], dst: &mut [u8]) {
    debug_assert!(src.len() >= DEFAULT_AREA_SRC_WIDTH * DEFAULT_AREA_SRC_HEIGHT);
    debug_assert!(dst.len() >= DEFAULT_AREA_DST_WIDTH * DEFAULT_AREA_DST_HEIGHT);

    for dy in 0..DEFAULT_AREA_DST_HEIGHT {
        let mut sums = [0u16; DEFAULT_AREA_DST_WIDTH];
        for sy in DEFAULT_AREA_Y0[dy]..DEFAULT_AREA_Y1[dy] {
            let row_start = sy * DEFAULT_AREA_SRC_WIDTH;
            accumulate_default_area_row(
                &src[row_start..row_start + DEFAULT_AREA_SRC_WIDTH],
                &mut sums,
            );
        }

        let dst_row = dy * DEFAULT_AREA_DST_WIDTH;
        let y_count = DEFAULT_AREA_Y_COUNT[dy];
        if y_count == 2 {
            for group in 0..12usize {
                let out = dst_row + group * 7;
                let sum = group * 7;
                dst[out] = (sums[sum] / 4) as u8;
                dst[out + 1] = (sums[sum + 1] / 6) as u8;
                dst[out + 2] = (sums[sum + 2] / 6) as u8;
                dst[out + 3] = (sums[sum + 3] / 6) as u8;
                dst[out + 4] = (sums[sum + 4] / 6) as u8;
                dst[out + 5] = (sums[sum + 5] / 6) as u8;
                dst[out + 6] = (sums[sum + 6] / 6) as u8;
            }
        } else {
            for group in 0..12usize {
                let out = dst_row + group * 7;
                let sum = group * 7;
                dst[out] = (sums[sum] / 6) as u8;
                dst[out + 1] = (sums[sum + 1] / 9) as u8;
                dst[out + 2] = (sums[sum + 2] / 9) as u8;
                dst[out + 3] = (sums[sum + 3] / 9) as u8;
                dst[out + 4] = (sums[sum + 4] / 9) as u8;
                dst[out + 5] = (sums[sum + 5] / 9) as u8;
                dst[out + 6] = (sums[sum + 6] / 9) as u8;
            }
        }
    }
}

fn resize_full_gray_area(src: &[u8], dst: &mut [u8]) {
    debug_assert!(src.len() >= DEFAULT_AREA_SRC_WIDTH * FULL_AREA_SRC_HEIGHT);
    debug_assert!(dst.len() >= DEFAULT_AREA_DST_WIDTH * DEFAULT_AREA_DST_HEIGHT);

    for dy in 0..DEFAULT_AREA_DST_HEIGHT {
        let mut sums = [0u16; DEFAULT_AREA_DST_WIDTH];
        for sy in FULL_AREA_Y0[dy]..FULL_AREA_Y1[dy] {
            let row_start = sy * DEFAULT_AREA_SRC_WIDTH;
            accumulate_default_area_row(
                &src[row_start..row_start + DEFAULT_AREA_SRC_WIDTH],
                &mut sums,
            );
        }

        let dst_row = dy * DEFAULT_AREA_DST_WIDTH;
        write_default_area_sum_row(&sums, FULL_AREA_Y_COUNT[dy], &mut dst[dst_row..]);
    }
}

fn resize_full_gray_area_mask_top_32(src: &[u8], dst: &mut [u8], fill: u8) {
    debug_assert!(src.len() >= DEFAULT_AREA_SRC_WIDTH * FULL_AREA_SRC_HEIGHT);
    debug_assert!(dst.len() >= DEFAULT_AREA_DST_WIDTH * DEFAULT_AREA_DST_HEIGHT);

    for dy in 0..DEFAULT_AREA_DST_HEIGHT {
        let y0 = FULL_AREA_Y0[dy];
        let y1 = FULL_AREA_Y1[dy];
        let mut sums = [0u16; DEFAULT_AREA_DST_WIDTH];
        if y0 < DEFAULT_MASK_CROP_TOP && fill != 0 {
            let masked_rows = y1.min(DEFAULT_MASK_CROP_TOP) - y0;
            add_default_area_fill_rows(fill, masked_rows as u16, &mut sums);
        }
        for sy in y0.max(DEFAULT_MASK_CROP_TOP)..y1 {
            let row_start = sy * DEFAULT_AREA_SRC_WIDTH;
            accumulate_default_area_row(
                &src[row_start..row_start + DEFAULT_AREA_SRC_WIDTH],
                &mut sums,
            );
        }

        let dst_row = dy * DEFAULT_AREA_DST_WIDTH;
        write_default_area_sum_row(&sums, FULL_AREA_Y_COUNT[dy], &mut dst[dst_row..]);
    }
}

fn write_default_area_sum_row(sums: &[u16; DEFAULT_AREA_DST_WIDTH], y_count: u16, dst: &mut [u8]) {
    debug_assert!(dst.len() >= DEFAULT_AREA_DST_WIDTH);
    if y_count == 2 {
        for group in 0..12usize {
            let out = group * 7;
            let sum = group * 7;
            dst[out] = (sums[sum] / 4) as u8;
            dst[out + 1] = (sums[sum + 1] / 6) as u8;
            dst[out + 2] = (sums[sum + 2] / 6) as u8;
            dst[out + 3] = (sums[sum + 3] / 6) as u8;
            dst[out + 4] = (sums[sum + 4] / 6) as u8;
            dst[out + 5] = (sums[sum + 5] / 6) as u8;
            dst[out + 6] = (sums[sum + 6] / 6) as u8;
        }
    } else {
        for group in 0..12usize {
            let out = group * 7;
            let sum = group * 7;
            dst[out] = (sums[sum] / 6) as u8;
            dst[out + 1] = (sums[sum + 1] / 9) as u8;
            dst[out + 2] = (sums[sum + 2] / 9) as u8;
            dst[out + 3] = (sums[sum + 3] / 9) as u8;
            dst[out + 4] = (sums[sum + 4] / 9) as u8;
            dst[out + 5] = (sums[sum + 5] / 9) as u8;
            dst[out + 6] = (sums[sum + 6] / 9) as u8;
        }
    }
}

fn add_default_area_fill_rows(fill: u8, row_count: u16, sums: &mut [u16; DEFAULT_AREA_DST_WIDTH]) {
    let fill = u16::from(fill);
    for group in 0..12usize {
        let dst = group * 7;
        sums[dst] += fill * row_count * 2;
        sums[dst + 1] += fill * row_count * 3;
        sums[dst + 2] += fill * row_count * 3;
        sums[dst + 3] += fill * row_count * 3;
        sums[dst + 4] += fill * row_count * 3;
        sums[dst + 5] += fill * row_count * 3;
        sums[dst + 6] += fill * row_count * 3;
    }
}

#[inline(always)]
fn accumulate_default_area_row(row: &[u8], sums: &mut [u16; DEFAULT_AREA_DST_WIDTH]) {
    debug_assert!(row.len() >= DEFAULT_AREA_SRC_WIDTH);
    for group in 0..12usize {
        let src = group * 20;
        let dst = group * 7;
        // SAFETY: callers pass exactly one 240-pixel default source row; each
        // 20-pixel group maps into seven bins and the loop covers 12 groups.
        unsafe {
            sums[dst] += *row.get_unchecked(src) as u16 + *row.get_unchecked(src + 1) as u16;
            sums[dst + 1] += *row.get_unchecked(src + 2) as u16
                + *row.get_unchecked(src + 3) as u16
                + *row.get_unchecked(src + 4) as u16;
            sums[dst + 2] += *row.get_unchecked(src + 5) as u16
                + *row.get_unchecked(src + 6) as u16
                + *row.get_unchecked(src + 7) as u16;
            sums[dst + 3] += *row.get_unchecked(src + 8) as u16
                + *row.get_unchecked(src + 9) as u16
                + *row.get_unchecked(src + 10) as u16;
            sums[dst + 4] += *row.get_unchecked(src + 11) as u16
                + *row.get_unchecked(src + 12) as u16
                + *row.get_unchecked(src + 13) as u16;
            sums[dst + 5] += *row.get_unchecked(src + 14) as u16
                + *row.get_unchecked(src + 15) as u16
                + *row.get_unchecked(src + 16) as u16;
            sums[dst + 6] += *row.get_unchecked(src + 17) as u16
                + *row.get_unchecked(src + 18) as u16
                + *row.get_unchecked(src + 19) as u16;
        }
    }
}

fn resize_frame(config: VecEnvConfig, plan: &AreaResizePlan, src: &[u8], dst: &mut [u8]) {
    match config.resize_algorithm {
        ResizeAlgorithm::Area => resize_frame_area(config, plan, src, dst),
        ResizeAlgorithm::Nearest => resize_frame_nearest(config, plan, src, dst),
        ResizeAlgorithm::Bilinear => resize_frame_bilinear(config, plan, src, dst),
    }
}

fn gray_from_rgb_source(src: &[u8], dst: &mut [u8]) {
    let plane = dst.len();
    for idx in 0..plane {
        dst[idx] = rgb_to_gray(src[idx], src[plane + idx], src[2 * plane + idx]);
    }
}

fn resize_gray_from_rgb_source(
    config: VecEnvConfig,
    src: &[u8],
    dst: &mut [u8],
    plan: &AreaResizePlan,
) {
    match config.resize_algorithm {
        ResizeAlgorithm::Area => resize_gray_from_rgb_source_area(src, dst, plan),
        ResizeAlgorithm::Nearest => resize_gray_from_rgb_source_nearest(src, dst, plan),
        ResizeAlgorithm::Bilinear => resize_gray_from_rgb_source_bilinear(src, dst, plan),
    }
}

fn resize_gray_from_rgb_source_area(src: &[u8], dst: &mut [u8], plan: &AreaResizePlan) {
    let src_plane = plan.src_width * plan.src_height;
    for (dst_idx, bin) in plan.bins.iter().enumerate() {
        let mut sum = 0u32;
        for sy in bin.y0..bin.y1 {
            let src_row = sy * plan.src_width;
            for sx in bin.x0..bin.x1 {
                let idx = src_row + sx;
                sum += rgb_to_gray(src[idx], src[src_plane + idx], src[2 * src_plane + idx]) as u32;
            }
        }
        dst[dst_idx] = (sum / bin.count) as u8;
    }
}

#[inline]
fn rgb_to_gray(r: u8, g: u8, b: u8) -> u8 {
    (((r as u32) * 77 + (g as u32) * 150 + (b as u32) * 29 + 128) >> 8) as u8
}

fn resize_frame_nearest(config: VecEnvConfig, plan: &AreaResizePlan, src: &[u8], dst: &mut [u8]) {
    let channels = if config.grayscale { 1 } else { RGB_CHANNELS };
    for channel in 0..channels {
        resize_plane_nearest(
            src,
            dst,
            plan,
            channel * plan.src_width * plan.src_height,
            channel * plan.dst_width * plan.dst_height,
        );
    }
}

fn resize_frame_bilinear(config: VecEnvConfig, plan: &AreaResizePlan, src: &[u8], dst: &mut [u8]) {
    let channels = if config.grayscale { 1 } else { RGB_CHANNELS };
    for channel in 0..channels {
        resize_plane_bilinear(
            src,
            dst,
            plan,
            channel * plan.src_width * plan.src_height,
            channel * plan.dst_width * plan.dst_height,
        );
    }
}

fn resize_gray_from_rgb_source_nearest(src: &[u8], dst: &mut [u8], plan: &AreaResizePlan) {
    let src_plane = plan.src_width * plan.src_height;
    for dy in 0..plan.dst_height {
        let sy = (dy * plan.src_height / plan.dst_height).min(plan.src_height - 1);
        for dx in 0..plan.dst_width {
            let sx = (dx * plan.src_width / plan.dst_width).min(plan.src_width - 1);
            let src_idx = sy * plan.src_width + sx;
            let dst_idx = dy * plan.dst_width + dx;
            dst[dst_idx] = rgb_to_gray(
                src[src_idx],
                src[src_plane + src_idx],
                src[2 * src_plane + src_idx],
            );
        }
    }
}

fn resize_gray_from_rgb_source_bilinear(src: &[u8], dst: &mut [u8], plan: &AreaResizePlan) {
    let src_plane = plan.src_width * plan.src_height;
    for dy in 0..plan.dst_height {
        let (y0, y1, wy) = bilinear_axis(dy, plan.dst_height, plan.src_height);
        for dx in 0..plan.dst_width {
            let (x0, x1, wx) = bilinear_axis(dx, plan.dst_width, plan.src_width);
            let top = rgb_gray_lerp(src, src_plane, y0, x0, x1, plan.src_width, wx);
            let bottom = rgb_gray_lerp(src, src_plane, y1, x0, x1, plan.src_width, wx);
            dst[dy * plan.dst_width + dx] = round_u8(top * (1.0 - wy) + bottom * wy);
        }
    }
}

fn rgb_gray_lerp(
    src: &[u8],
    src_plane: usize,
    y: usize,
    x0: usize,
    x1: usize,
    width: usize,
    wx: f32,
) -> f32 {
    let left_idx = y * width + x0;
    let right_idx = y * width + x1;
    let left = rgb_to_gray(
        src[left_idx],
        src[src_plane + left_idx],
        src[2 * src_plane + left_idx],
    ) as f32;
    let right = rgb_to_gray(
        src[right_idx],
        src[src_plane + right_idx],
        src[2 * src_plane + right_idx],
    ) as f32;
    left * (1.0 - wx) + right * wx
}

fn resize_plane_area(
    src: &[u8],
    dst: &mut [u8],
    plan: &AreaResizePlan,
    src_offset: usize,
    dst_offset: usize,
) {
    debug_assert!(src.len() >= src_offset + plan.src_width * plan.src_height);
    debug_assert!(dst.len() >= dst_offset + plan.dst_width * plan.dst_height);

    for (dst_i, bin) in plan.bins.iter().enumerate() {
        let mut sum = 0u32;
        for sy in bin.y0..bin.y1 {
            let src_row = src_offset + sy * plan.src_width;
            for sx in bin.x0..bin.x1 {
                // SAFETY: AreaResizePlan bins are built from dimensions validated above.
                sum += unsafe { *src.get_unchecked(src_row + sx) } as u32;
            }
        }
        // SAFETY: dst_i iterates over exactly dst_width * dst_height planned pixels.
        unsafe {
            *dst.get_unchecked_mut(dst_offset + dst_i) = (sum / bin.count) as u8;
        }
    }
}

fn resize_plane_nearest(
    src: &[u8],
    dst: &mut [u8],
    plan: &AreaResizePlan,
    src_offset: usize,
    dst_offset: usize,
) {
    debug_assert!(src.len() >= src_offset + plan.src_width * plan.src_height);
    debug_assert!(dst.len() >= dst_offset + plan.dst_width * plan.dst_height);

    for dy in 0..plan.dst_height {
        let sy = (dy * plan.src_height / plan.dst_height).min(plan.src_height - 1);
        for dx in 0..plan.dst_width {
            let sx = (dx * plan.src_width / plan.dst_width).min(plan.src_width - 1);
            dst[dst_offset + dy * plan.dst_width + dx] = src[src_offset + sy * plan.src_width + sx];
        }
    }
}

fn resize_plane_bilinear(
    src: &[u8],
    dst: &mut [u8],
    plan: &AreaResizePlan,
    src_offset: usize,
    dst_offset: usize,
) {
    debug_assert!(src.len() >= src_offset + plan.src_width * plan.src_height);
    debug_assert!(dst.len() >= dst_offset + plan.dst_width * plan.dst_height);

    for dy in 0..plan.dst_height {
        let (y0, y1, wy) = bilinear_axis(dy, plan.dst_height, plan.src_height);
        for dx in 0..plan.dst_width {
            let (x0, x1, wx) = bilinear_axis(dx, plan.dst_width, plan.src_width);
            let top_left = src[src_offset + y0 * plan.src_width + x0] as f32;
            let top_right = src[src_offset + y0 * plan.src_width + x1] as f32;
            let bottom_left = src[src_offset + y1 * plan.src_width + x0] as f32;
            let bottom_right = src[src_offset + y1 * plan.src_width + x1] as f32;
            let top = top_left * (1.0 - wx) + top_right * wx;
            let bottom = bottom_left * (1.0 - wx) + bottom_right * wx;
            dst[dst_offset + dy * plan.dst_width + dx] = round_u8(top * (1.0 - wy) + bottom * wy);
        }
    }
}

fn bilinear_axis(dst_index: usize, dst_len: usize, src_len: usize) -> (usize, usize, f32) {
    if dst_len == 1 {
        return (0, 0, 0.0);
    }
    let pos = (dst_index as f32) * ((src_len - 1) as f32) / ((dst_len - 1) as f32);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(src_len - 1);
    (lo, hi, pos - lo as f32)
}

fn round_u8(value: f32) -> u8 {
    value.clamp(0.0, 255.0).round() as u8
}

struct AreaResizePlan {
    src_width: usize,
    src_height: usize,
    dst_width: usize,
    dst_height: usize,
    bins: Vec<AreaResizeBin>,
}

impl AreaResizePlan {
    fn new(src_width: usize, src_height: usize, dst_width: usize, dst_height: usize) -> Self {
        let mut bins = Vec::with_capacity(dst_width * dst_height);
        for dy in 0..dst_height {
            let y0 = (dy * src_height) / dst_height;
            let y1 = (((dy + 1) * src_height) / dst_height)
                .max(y0 + 1)
                .min(src_height);
            for dx in 0..dst_width {
                let x0 = (dx * src_width) / dst_width;
                let x1 = (((dx + 1) * src_width) / dst_width)
                    .max(x0 + 1)
                    .min(src_width);
                bins.push(AreaResizeBin {
                    x0,
                    x1,
                    y0,
                    y1,
                    count: ((x1 - x0) * (y1 - y0)) as u32,
                });
            }
        }
        Self {
            src_width,
            src_height,
            dst_width,
            dst_height,
            bins,
        }
    }
}

struct AreaResizeBin {
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    count: u32,
}

const fn build_default_area_axis_start(src_len: usize) -> [usize; DEFAULT_AREA_DST_WIDTH] {
    let mut out = [0usize; DEFAULT_AREA_DST_WIDTH];
    let mut idx = 0usize;
    while idx < DEFAULT_AREA_DST_WIDTH {
        out[idx] = (idx * src_len) / DEFAULT_AREA_DST_WIDTH;
        idx += 1;
    }
    out
}

const fn build_default_area_axis_end(src_len: usize) -> [usize; DEFAULT_AREA_DST_WIDTH] {
    let mut out = [0usize; DEFAULT_AREA_DST_WIDTH];
    let mut idx = 0usize;
    while idx < DEFAULT_AREA_DST_WIDTH {
        let start = (idx * src_len) / DEFAULT_AREA_DST_WIDTH;
        let mut end = ((idx + 1) * src_len) / DEFAULT_AREA_DST_WIDTH;
        if end < start + 1 {
            end = start + 1;
        }
        if end > src_len {
            end = src_len;
        }
        out[idx] = end;
        idx += 1;
    }
    out
}

const fn build_default_area_axis_count(src_len: usize) -> [u16; DEFAULT_AREA_DST_WIDTH] {
    let mut out = [0u16; DEFAULT_AREA_DST_WIDTH];
    let mut idx = 0usize;
    while idx < DEFAULT_AREA_DST_WIDTH {
        let start = (idx * src_len) / DEFAULT_AREA_DST_WIDTH;
        let mut end = ((idx + 1) * src_len) / DEFAULT_AREA_DST_WIDTH;
        if end < start + 1 {
            end = start + 1;
        }
        if end > src_len {
            end = src_len;
        }
        out[idx] = (end - start) as u16;
        idx += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_render_test_env() -> NesEmulator {
        let prg_rom = vec![0; 32768];
        let chr_rom = (0..8192)
            .map(|idx| ((idx * 17 + idx / 13 + 29) & 0xff) as u8)
            .collect::<Vec<_>>();
        NesEmulator::new_with_options(
            Cartridge {
                prg_rom,
                chr_rom,
                vertical_mirroring: true,
            },
            (),
        )
    }

    #[test]
    fn pooled_render_keeps_the_last_two_frames_on_every_terminal_subframe() {
        let config = VecEnvConfig {
            num_envs: 1,
            num_threads: 1,
            parallel_env_threshold: PARALLEL_ENV_THRESHOLD,
            frame_skip: 4,
            grayscale: false,
            frame_stack: 1,
            frame_maxpool: true,
            noop_reset_max: 0,
            sticky_action_prob: 0.0,
            crop_top: 0,
            crop_bottom: VISIBLE_FRAME_HEIGHT - 8,
            crop_left: 0,
            crop_right: VISIBLE_FRAME_WIDTH - 8,
            crop_mode: CropMode::Remove,
            crop_fill: 0,
            resize_width: 8,
            resize_height: 8,
            resize_algorithm: ResizeAlgorithm::Nearest,
        };
        let mut prg_rom = vec![0; 32768];
        // Enable NMI and wait. Each NMI decrements lives and changes the backdrop.
        prg_rom[..8].copy_from_slice(&[0xa9, 0x80, 0x8d, 0x00, 0x20, 0x4c, 0x05, 0x80]);
        let nmi = [
            0xce, 0x5a, 0x07, 0xa9, 0x3f, 0x8d, 0x06, 0x20, 0xa9, 0x00, 0x8d, 0x06, 0x20, 0xad,
            0x5a, 0x07, 0x29, 0x0f, 0x8d, 0x07, 0x20, 0x40,
        ];
        prg_rom[0x100..0x100 + nmi.len()].copy_from_slice(&nmi);
        prg_rom[0x7ffa..0x7ffe].copy_from_slice(&[0x00, 0x81, 0x00, 0x80]);
        let cartridge = Cartridge {
            prg_rom,
            chr_rom: vec![0; 8192],
            vertical_mirroring: true,
        };
        let palette_config = VecEnvConfig {
            grayscale: true,
            crop_top: DEFAULT_MASK_CROP_TOP,
            crop_bottom: 0,
            crop_right: 0,
            crop_mode: CropMode::Mask,
            resize_width: DEFAULT_AREA_DST_WIDTH,
            resize_height: DEFAULT_AREA_DST_HEIGHT,
            resize_algorithm: ResizeAlgorithm::Area,
            ..config
        };
        assert!(palette_config.uses_default_gray_mask_top_area_resize());
        for config in [config, palette_config] {
            let source_len = pooled_source_frame_len(config);
            for terminal_frame in 1..=5 {
                let mut env = NesEmulator::new_with_options(cartridge.clone(), ());
                env.ram[0x075a] = terminal_frame - 1;
                let mut reference = env.clone();
                let mut expected = [vec![0; source_len], vec![0; source_len]];
                let frames = usize::from(terminal_frame).min(config.frame_skip);
                for index in 0..frames {
                    reference.step_frame(0);
                    assert_eq!(
                        reference.is_done(),
                        index + 1 == usize::from(terminal_frame)
                    );
                    write_pooled_source_frame(
                        config,
                        &reference.ppu,
                        &mut expected[index & 1],
                        &mut None,
                    );
                }
                if frames >= 2 {
                    assert_ne!(expected[0], expected[1]);
                }

                let mut first = vec![0; source_len];
                let mut second = vec![0; source_len];
                let (_, done, count) =
                    step_pooled_frames(config, &mut env, 0, [&mut first, &mut second], None);
                assert_eq!(count, frames);
                assert_eq!(done, reference.is_done());
                assert_eq!(env.ram, reference.ram);
                assert_eq!([first, second], expected);
            }
        }
    }

    #[test]
    fn sticky_actions_replay_the_exact_raw_controller_state() {
        let config = VecEnvConfig {
            num_envs: 1,
            num_threads: 1,
            parallel_env_threshold: PARALLEL_ENV_THRESHOLD,
            frame_skip: 1,
            grayscale: true,
            frame_stack: 1,
            frame_maxpool: false,
            noop_reset_max: 0,
            sticky_action_prob: 1.0,
            crop_top: 0,
            crop_bottom: 0,
            crop_left: 0,
            crop_right: 0,
            crop_mode: CropMode::Remove,
            crop_fill: 0,
            resize_width: VISIBLE_FRAME_WIDTH,
            resize_height: VISIBLE_FRAME_HEIGHT,
            resize_algorithm: ResizeAlgorithm::Nearest,
        };
        let cart = Cartridge {
            prg_rom: vec![0; 32768],
            chr_rom: vec![0; 8192],
            vertical_mirroring: true,
        };
        let mut env = MarioVecEnv::new(cart, config, Vec::new(), 1, Vec::new()).unwrap();
        let previous_controller_state = 0b1011_0111;
        env.last_actions[0] = previous_controller_state;

        let effective = env.effective_actions(&[0b0100_1000]);

        assert_eq!(effective, vec![previous_controller_state]);
        assert_eq!(env.last_actions, vec![previous_controller_state]);
    }

    #[test]
    fn positive_noop_reset_sampling_uses_the_inclusive_one_to_n_range() {
        let mut rng = XorShift64::from_explicit_seed(123);
        assert_eq!(sample_noop_reset_count(0, &mut rng), 0);
        let samples = (0..4096)
            .map(|_| sample_noop_reset_count(4, &mut rng))
            .collect::<Vec<_>>();
        assert!(samples.iter().all(|&value| (1..=4).contains(&value)));
        for expected in 1..=4 {
            assert!(samples.contains(&expected));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reference_resize_plane_area(
        src: &[u8],
        dst: &mut [u8],
        src_width: usize,
        src_height: usize,
        dst_width: usize,
        dst_height: usize,
        src_offset: usize,
        dst_offset: usize,
    ) {
        let plan = AreaResizePlan::new(src_width, src_height, dst_width, dst_height);
        for (dst_i, bin) in plan.bins.iter().enumerate() {
            let mut sum = 0u32;
            for sy in bin.y0..bin.y1 {
                let src_row = src_offset + sy * src_width;
                for sx in bin.x0..bin.x1 {
                    sum += src[src_row + sx] as u32;
                }
            }
            dst[dst_offset + dst_i] = (sum / bin.count) as u8;
        }
    }

    #[test]
    fn precomputed_area_resize_matches_reference_default_grayscale() {
        let config = VecEnvConfig {
            num_envs: 16,
            num_threads: 1,
            parallel_env_threshold: PARALLEL_ENV_THRESHOLD,
            frame_skip: 4,
            grayscale: true,
            frame_stack: 4,
            frame_maxpool: false,
            noop_reset_max: 0,
            sticky_action_prob: 0.0,
            crop_top: 32,
            crop_bottom: 0,
            crop_left: 0,
            crop_right: 0,
            crop_mode: CropMode::Remove,
            crop_fill: 0,
            resize_width: 84,
            resize_height: 84,
            resize_algorithm: ResizeAlgorithm::Area,
        };
        let plan = AreaResizePlan::new(config.source_width(), config.source_height(), 84, 84);
        let src_len = config.source_width() * config.source_height();
        let src = (0..src_len)
            .map(|idx| ((idx * 37 + idx / 251 + 19) & 0xff) as u8)
            .collect::<Vec<_>>();
        let mut optimized = vec![0; 84 * 84];
        let mut reference = vec![0; 84 * 84];

        resize_frame_area(config, &plan, &src, &mut optimized);
        reference_resize_plane_area(
            &src,
            &mut reference,
            config.source_width(),
            config.source_height(),
            84,
            84,
            0,
            0,
        );

        assert_eq!(optimized, reference);
    }

    #[test]
    fn precomputed_area_resize_matches_reference_full_mask_grayscale() {
        let config = VecEnvConfig {
            num_envs: 16,
            num_threads: 1,
            parallel_env_threshold: PARALLEL_ENV_THRESHOLD,
            frame_skip: 4,
            grayscale: true,
            frame_stack: 4,
            frame_maxpool: false,
            noop_reset_max: 0,
            sticky_action_prob: 0.0,
            crop_top: 32,
            crop_bottom: 0,
            crop_left: 0,
            crop_right: 0,
            crop_mode: CropMode::Mask,
            crop_fill: 7,
            resize_width: 84,
            resize_height: 84,
            resize_algorithm: ResizeAlgorithm::Area,
        };
        let plan = AreaResizePlan::new(config.source_width(), config.source_height(), 84, 84);
        let src_len = config.source_width() * config.source_height();
        let mut src = (0..src_len)
            .map(|idx| ((idx * 41 + idx / 199 + 23) & 0xff) as u8)
            .collect::<Vec<_>>();
        mask_native_frame(config, &mut src);
        let mut optimized = vec![0; 84 * 84];
        let mut reference = vec![0; 84 * 84];

        resize_frame_area(config, &plan, &src, &mut optimized);
        reference_resize_plane_area(
            &src,
            &mut reference,
            config.source_width(),
            config.source_height(),
            84,
            84,
            0,
            0,
        );

        assert_eq!(optimized, reference);
    }

    #[test]
    fn default_gray_mask_top_area_frame_matches_legacy_path() {
        let config = VecEnvConfig {
            num_envs: 16,
            num_threads: 1,
            parallel_env_threshold: PARALLEL_ENV_THRESHOLD,
            frame_skip: 4,
            grayscale: true,
            frame_stack: 4,
            frame_maxpool: false,
            noop_reset_max: 0,
            sticky_action_prob: 0.0,
            crop_top: 32,
            crop_bottom: 0,
            crop_left: 0,
            crop_right: 0,
            crop_mode: CropMode::Mask,
            crop_fill: 7,
            resize_width: 84,
            resize_height: 84,
            resize_algorithm: ResizeAlgorithm::Area,
        };
        let resize_plan = AreaResizePlan::new(
            config.source_width(),
            config.source_height(),
            config.resize_width,
            config.resize_height,
        );
        let env = make_render_test_env();
        let mut native = vec![0; native_frame_len(config)];
        let mut scratch = vec![0; native_frame_len(config)];
        let mut expected = vec![0; frame_len(config)];
        let mut actual = vec![0; frame_len(config)];

        assert!(config.uses_default_gray_mask_top_area_resize());
        write_native_frame(config, &env, &mut native);
        resize_frame(config, &resize_plan, &native, &mut expected);
        write_default_gray_mask_top_area_frame(
            config,
            &resize_plan,
            &env,
            &mut scratch,
            &mut actual,
        );

        assert_eq!(actual, expected);
    }

    #[test]
    fn precomputed_area_resize_matches_reference_rgb_planes() {
        let src_width = VISIBLE_FRAME_WIDTH;
        let src_height = VISIBLE_FRAME_HEIGHT - 32;
        let dst_width = 84;
        let dst_height = 84;
        let config = VecEnvConfig {
            num_envs: 1,
            num_threads: 1,
            parallel_env_threshold: PARALLEL_ENV_THRESHOLD,
            frame_skip: 4,
            grayscale: false,
            frame_stack: 1,
            frame_maxpool: false,
            noop_reset_max: 0,
            sticky_action_prob: 0.0,
            crop_top: 32,
            crop_bottom: 0,
            crop_left: 0,
            crop_right: 0,
            crop_mode: CropMode::Remove,
            crop_fill: 0,
            resize_width: dst_width,
            resize_height: dst_height,
            resize_algorithm: ResizeAlgorithm::Area,
        };
        let plan = AreaResizePlan::new(src_width, src_height, dst_width, dst_height);
        let src_plane = src_width * src_height;
        let dst_plane = dst_width * dst_height;
        let src = (0..src_plane * RGB_CHANNELS)
            .map(|idx| ((idx * 17 + idx / 97 + 31) & 0xff) as u8)
            .collect::<Vec<_>>();
        let mut optimized = vec![0; dst_plane * RGB_CHANNELS];
        let mut reference = vec![0; dst_plane * RGB_CHANNELS];

        resize_frame_area(config, &plan, &src, &mut optimized);
        for channel in 0..RGB_CHANNELS {
            reference_resize_plane_area(
                &src,
                &mut reference,
                src_width,
                src_height,
                dst_width,
                dst_height,
                channel * src_plane,
                channel * dst_plane,
            );
        }

        assert_eq!(optimized, reference);
    }

    #[test]
    fn mask_native_frame_fills_crop_margins_without_changing_visible_center() {
        let config = VecEnvConfig {
            num_envs: 1,
            num_threads: 1,
            parallel_env_threshold: PARALLEL_ENV_THRESHOLD,
            frame_skip: 4,
            grayscale: true,
            frame_stack: 1,
            frame_maxpool: false,
            noop_reset_max: 0,
            sticky_action_prob: 0.0,
            crop_top: 3,
            crop_bottom: 5,
            crop_left: 7,
            crop_right: 11,
            crop_mode: CropMode::Mask,
            crop_fill: 42,
            resize_width: VISIBLE_FRAME_WIDTH,
            resize_height: VISIBLE_FRAME_HEIGHT,
            resize_algorithm: ResizeAlgorithm::Area,
        };
        let width = config.source_width();
        let height = config.source_height();
        let mut frame = (0..width * height)
            .map(|idx| (idx % 251) as u8)
            .collect::<Vec<_>>();
        let center_idx = config.crop_top * width + config.crop_left;
        let center_before = frame[center_idx];

        mask_native_frame(config, &mut frame);

        assert_eq!(config.source_width(), VISIBLE_FRAME_WIDTH);
        assert_eq!(config.source_height(), VISIBLE_FRAME_HEIGHT);
        for y in 0..height {
            for x in 0..width {
                let pixel = frame[y * width + x];
                let masked = y < config.crop_top
                    || y >= height - config.crop_bottom
                    || x < config.crop_left
                    || x >= width - config.crop_right;
                if masked {
                    assert_eq!(pixel, config.crop_fill);
                }
            }
        }
        assert_eq!(frame[center_idx], center_before);
    }

    #[test]
    fn remove_crop_source_geometry_accounts_for_all_sides() {
        let config = VecEnvConfig {
            num_envs: 1,
            num_threads: 1,
            parallel_env_threshold: PARALLEL_ENV_THRESHOLD,
            frame_skip: 4,
            grayscale: true,
            frame_stack: 1,
            frame_maxpool: false,
            noop_reset_max: 0,
            sticky_action_prob: 0.0,
            crop_top: 32,
            crop_bottom: 4,
            crop_left: 10,
            crop_right: 6,
            crop_mode: CropMode::Remove,
            crop_fill: 0,
            resize_width: VISIBLE_FRAME_WIDTH - 16,
            resize_height: VISIBLE_FRAME_HEIGHT - 36,
            resize_algorithm: ResizeAlgorithm::Area,
        };

        assert_eq!(config.source_width(), VISIBLE_FRAME_WIDTH - 16);
        assert_eq!(config.source_height(), VISIBLE_FRAME_HEIGHT - 36);
        assert!(!config.needs_resize());
    }
}
