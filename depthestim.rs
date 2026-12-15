//! Оптимизированная по времени выполнения реализация алгоритма DepthEstim (Algorithm 1) на Rust (`tch` / LibTorch).
//!
//! Ключевые оптимизации времени выполнения и памяти:
//! 1. **Предвычисление проекционной геометрии (`PrecomputedWarpGeometry`)**:
//!    Вместо обращения матрицы $K_1^{-1}$, генерации `meshgrid` и трёх батчевых матричных умножений (`bmm`)
//!    на каждом шаге диффузии статическая часть проекции
//!    $P_{\text{ray}} = K_2 R_{1\to 2} K_1^{-1} c_1$ и $p_{\text{trans}} = K_2 t_{1\to 2}$
//!    вычисляется один раз для стереопары. На каждом шаге DDIM варпинг сводится к одной операции `addcmul`.
//! 2. **Фьюзинг свёрток в `SsimLoss`**:
//!    Пять независимых вызовов `avg_pool2d` и два `reflection_pad2d` объединены в один батчевый вызов
//!    по 15 каналам `[x, y, x², y², x·y]`, что сокращает число запусков CUDA-ядер в прямом и обратном проходе в 3.5 раза.
//! 3. **Кэширование коэффициентов $\sqrt{\bar{\alpha}_t}$ и $\sqrt{1 - \bar{\alpha}_t}$ в `DdimScheduler`**:
//!    Скалярные коэффициенты предвычисляются на CPU в `set_timesteps`, устраняя аллокации 0-D тензоров на GPU.
//! 4. **Векторизация `search_global_scale` без барьерных синхронизаций CPU↔GPU**:
//!    Все кандидаты масштаба оцениваются на GPU с единственной синхронизацией `argmin` в конце.
//! 5. **Кэширование латента $z^{(y)}$, батчинг ансамбля и отключение градиентов по $z_t$ при `lr_latent == 0.0`**:
//!    Кодирование левого кадра `encode_rgb` и поиск масштаба выполняются один раз на весь ансамбль,
//!    сэмплы ансамбля могут обсчитываться параллельно чанками, а в режиме `lr_latent == 0.0` (Scale & Shift Only)
//!    автодифференцирование не проходит сквозь декодер VAE и U-Net.
//! 6. **Поблочный градиентный чекпоинтинг декодера VAE (`vae_gradient_checkpointing`)**:
//!    Аналог `vae.enable_gradient_checkpointing()` из `diffusers`: при наличии экспортированных подмодулей
//!    `vae_decoder_blocks/block_XX.pt` проход `backward` через декодер VAE выполняется поблочно через VJP
//!    с немедленным освобождением активаций каждого блока (а также с изоляцией графов `Loss/Warp/SSIM` и `U-Net`).

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use tch::{CModule, Device, Kind, TchError, Tensor};

/// Тип параметризации диффузионной модели в `DDIMScheduler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionType {
    Epsilon,
    VPrediction,
}

/// Предвычисленные коэффициенты одного шага DDIM для исключения лишних GPU-аллокаций в цикле.
#[derive(Debug, Clone, Copy)]
pub struct DdimStepCoeffs {
    pub t: i64,
    pub sqrt_alpha_bar_t: f64,
    pub sqrt_one_minus_alpha_bar_t: f64,
    pub sqrt_alpha_bar_prev: f64,
    pub sqrt_one_minus_alpha_bar_prev: f64,
}

/// Минималистичная реализация `DDIMScheduler` с предвычислением скалярных коэффициентов.
#[derive(Debug)]
pub struct DdimScheduler {
    pub num_train_timesteps: i64,
    pub alphas_cumprod_vec: Vec<f64>,
    pub alphas_cumprod: Tensor,
    pub final_alpha_cumprod: f64,
    pub timesteps: Vec<i64>,
    pub step_coeffs: Vec<DdimStepCoeffs>,
    pub prediction_type: PredictionType,
}

impl DdimScheduler {
    /// Создаёт планировщик DDIM со стандартным расписанием `scaled_linear`
    /// (`beta_start = 0.00085`, `beta_end = 0.012`).
    pub fn new(
        num_train_timesteps: i64,
        beta_start: f64,
        beta_end: f64,
        prediction_type: PredictionType,
        set_alpha_to_one: bool,
        device: Device,
    ) -> Self {
        let n = num_train_timesteps as usize;
        let b_start = beta_start.sqrt();
        let b_end = beta_end.sqrt();

        let mut alphas_cumprod_vec = Vec::with_capacity(n);
        let mut prod = 1.0_f64;
        for i in 0..n {
            let frac = if n > 1 {
                i as f64 / (n - 1) as f64
            } else {
                0.0
            };
            let beta_sqrt = b_start + frac * (b_end - b_start);
            let beta = beta_sqrt * beta_sqrt;
            prod *= 1.0 - beta;
            alphas_cumprod_vec.push(prod);
        }

        let final_alpha_cumprod = if set_alpha_to_one {
            1.0
        } else {
            alphas_cumprod_vec[0]
        };

        let alphas_cumprod = Tensor::from_slice(&alphas_cumprod_vec)
            .to_kind(Kind::Float)
            .to_device(device);

        Self {
            num_train_timesteps,
            alphas_cumprod_vec,
            alphas_cumprod,
            final_alpha_cumprod,
            timesteps: Vec::new(),
            step_coeffs: Vec::new(),
            prediction_type,
        }
    }

    /// Конфигурация по умолчанию для `prs-eth/marigold-depth-v1-0` (`v_prediction`, 1000 шагов).
    pub fn marigold_default(device: Device) -> Self {
        Self::new(
            1000,
            0.00085,
            0.012,
            PredictionType::VPrediction,
            false,
            device,
        )
    }

    /// Формирует последовательность шагов `timesteps` и кэширует корни $\sqrt{\bar{\alpha}_t}$, $\sqrt{1 - \bar{\alpha}_t}$.
    pub fn set_timesteps(&mut self, num_inference_steps: usize) {
        assert!(
            num_inference_steps > 0,
            "num_inference_steps должно быть больше нуля"
        );
        let step_ratio = self.num_train_timesteps as f64 / num_inference_steps as f64;
        self.timesteps = (0..num_inference_steps)
            .rev()
            .map(|i| ((i as f64) * step_ratio).round() as i64)
            .collect();

        self.step_coeffs.clear();
        self.step_coeffs.reserve(num_inference_steps);

        for (i, &t) in self.timesteps.iter().enumerate() {
            let alpha_bar_t = self.alphas_cumprod_vec[t as usize];
            let alpha_bar_prev = if i < self.timesteps.len() - 1 {
                self.alphas_cumprod_vec[self.timesteps[i + 1] as usize]
            } else {
                self.final_alpha_cumprod
            };

            self.step_coeffs.push(DdimStepCoeffs {
                t,
                sqrt_alpha_bar_t: alpha_bar_t.sqrt(),
                sqrt_one_minus_alpha_bar_t: (1.0 - alpha_bar_t).sqrt(),
                sqrt_alpha_bar_prev: alpha_bar_prev.sqrt(),
                sqrt_one_minus_alpha_bar_prev: (1.0 - alpha_bar_prev).sqrt(),
            });
        }
    }
}

/// Вычисление структурного сходства (SSIM) с объединённым (fused) пулингом по 15 каналам.
#[derive(Debug, Clone)]
pub struct SsimLoss {
    pub window_size: i64,
    pub pad: i64,
    pub c1: f64,
    pub c2: f64,
}

impl Default for SsimLoss {
    fn default() -> Self {
        Self::new(3)
    }
}

impl SsimLoss {
    pub fn new(window_size: i64) -> Self {
        Self {
            window_size,
            pad: window_size / 2,
            c1: 0.01_f64.powi(2),
            c2: 0.03_f64.powi(2),
        }
    }

    /// Оптимизированный прямой проход SSIM:
    /// объединяет `[x, y, x², y², x·y]` по канальному измерению и выполняет один `reflection_pad2d`
    /// и один `avg_pool2d` вместо 7 отдельных запусков ядер.
    pub fn forward(&self, x: &Tensor, y: &Tensor) -> Tensor {
        let c = x.size()[1];
        let x_sq = x * x;
        let y_sq = y * y;
        let xy = x * y;

        // Конкатенация в [B, 5 * C, H, W] -> 1 вызов reflection_pad2d + 1 вызов avg_pool2d
        let combined = Tensor::cat(&[x, y, &x_sq, &y_sq, &xy], 1);
        let pad_arr = [self.pad, self.pad, self.pad, self.pad];
        let padded = combined.reflection_pad2d(&pad_arr);

        let ksize = [self.window_size, self.window_size];
        let pooled = padded.avg_pool2d(&ksize, &[1, 1], &[0, 0], false, true, None);

        let mu_x = pooled.narrow(1, 0, c);
        let mu_y = pooled.narrow(1, c, c);
        let mean_x_sq = pooled.narrow(1, 2 * c, c);
        let mean_y_sq = pooled.narrow(1, 3 * c, c);
        let mean_xy = pooled.narrow(1, 4 * c, c);

        let mu_x_sq = &mu_x * &mu_x;
        let mu_y_sq = &mu_y * &mu_y;
        let mu_xy = &mu_x * &mu_y;

        let sigma_x = mean_x_sq - &mu_x_sq;
        let sigma_y = mean_y_sq - &mu_y_sq;
        let sigma_xy = mean_xy - &mu_xy;

        let ssim_n = (&mu_xy * 2.0 + self.c1) * (&sigma_xy * 2.0 + self.c2);
        let ssim_d = (&mu_x_sq + &mu_y_sq + self.c1) * (&sigma_x + &sigma_y + self.c2);

        (ssim_n / (ssim_d + 1e-8))
            .clamp(-1.0, 1.0)
            .mean(Kind::Float)
    }
}

/// Предвычисленная геометрия эпиполярного варпинга для фиксированной стереопары `(H, W, K1, K2, T_1_to_2)`.
///
/// Поскольку $K_2 (R_{1\to 2} (d \cdot K_1^{-1} c_1) + t_{1\to 2}) = d \cdot P_{\text{ray}} + p_{\text{trans}}$,
/// матрицы $P_{\text{ray}} \in \mathbb{R}^{B \times 3 \times HW}$ и $p_{\text{trans}} \in \mathbb{R}^{B \times 3 \times 1}$
/// вычисляются один раз до запуска цикла диффузии.
#[derive(Debug)]
pub struct PrecomputedWarpGeometry {
    pub p_ray: Tensor,
    pub p_trans: Tensor,
    pub b: i64,
    pub h: i64,
    pub w: i64,
    pub inv_w_minus_1: f64,
    pub inv_h_minus_1: f64,
}

impl PrecomputedWarpGeometry {
    pub fn new(
        b: i64,
        h: i64,
        w: i64,
        k1: &Tensor,
        k2: &Tensor,
        t_1_to_2: &Tensor,
        options: (Kind, Device),
    ) -> Self {
        tch::no_grad(|| {
            let v_range = Tensor::arange(h, options);
            let u_range = Tensor::arange(w, options);
            let grids = Tensor::meshgrid_indexing(&[v_range, u_range], "ij");
            let v_grid = &grids[0];
            let u_grid = &grids[1];
            let ones = u_grid.ones_like();

            let c1 = Tensor::stack(&[u_grid.shallow_clone(), v_grid.shallow_clone(), ones], 0)
                .reshape([1, 3, h * w])
                .expand([b, 3, h * w], false);

            let k1_inv = k1.inverse();
            let r_1_to_2 = t_1_to_2.narrow(1, 0, 3).narrow(2, 0, 3); // [B, 3, 3]
            let t_vec = t_1_to_2.narrow(1, 0, 3).narrow(2, 3, 1); // [B, 3, 1]

            // K2 * R_{1->2} * K1^-1 * c1 -> [B, 3, H*W]
            let k2_r_k1inv = k2.bmm(&r_1_to_2).bmm(&k1_inv);
            let p_ray = k2_r_k1inv.bmm(&c1);
            // K2 * t_{1->2} -> [B, 3, 1]
            let p_trans = k2.bmm(&t_vec);

            Self {
                p_ray,
                p_trans,
                b,
                h,
                w,
                inv_w_minus_1: 2.0 / ((w - 1) as f64),
                inv_h_minus_1: 2.0 / ((h - 1) as f64),
            }
        })
    }

    /// Быстрый варпинг изображения `y2` без выделения памяти под `valid_mask` (используется внутри `compute_geometric_loss`).
    pub fn warp_image(&self, y2: &Tensor, depth_1: &Tensor) -> Tensor {
        let b_cur = depth_1.size()[0];
        let depth_flat = depth_1.reshape([b_cur, 1, self.h * self.w]);

        // Поддержка батчинга ансамбля (когда b_cur = B * E_chunk)
        let (p_ray, p_trans) = if b_cur == self.b {
            (self.p_ray.shallow_clone(), self.p_trans.shallow_clone())
        } else {
            let repeats = b_cur / self.b;
            (
                self.p_ray.repeat([repeats, 1, 1]),
                self.p_trans.repeat([repeats, 1, 1]),
            )
        };

        // Одно фьюзинг-выражение вместо трёх bmm и конкатенации однородных координат
        let c2_hom = p_trans.addcmul(&p_ray, &depth_flat);
        let z2 = c2_hom.narrow(1, 2, 1).clamp_min(1e-5);
        let u2 = c2_hom.narrow(1, 0, 1) / &z2;
        let v2 = c2_hom.narrow(1, 1, 1) / &z2;

        let u2_norm = u2 * self.inv_w_minus_1 - 1.0;
        let v2_norm = v2 * self.inv_h_minus_1 - 1.0;

        let grid = Tensor::cat(&[&u2_norm, &v2_norm], 1)
            .transpose(1, 2)
            .reshape([b_cur, self.h, self.w, 2]);

        if y2.size()[0] == b_cur {
            y2.grid_sampler(&grid, 0, 1, true)
        } else {
            let repeats = b_cur / y2.size()[0];
            y2.repeat([repeats, 1, 1, 1])
                .grid_sampler(&grid, 0, 1, true)
        }
    }

    /// Полный варпинг с возвратом `(re_rendered_y1, valid_mask)`.
    pub fn warp_with_mask(&self, y2: &Tensor, depth_1: &Tensor) -> (Tensor, Tensor) {
        let b_cur = depth_1.size()[0];
        let depth_flat = depth_1.reshape([b_cur, 1, self.h * self.w]);

        let c2_hom = self.p_trans.addcmul(&self.p_ray, &depth_flat);
        let z2 = c2_hom.narrow(1, 2, 1).clamp_min(1e-5);
        let u2 = c2_hom.narrow(1, 0, 1) / &z2;
        let v2 = c2_hom.narrow(1, 1, 1) / &z2;

        let u2_norm = u2 * self.inv_w_minus_1 - 1.0;
        let v2_norm = v2 * self.inv_h_minus_1 - 1.0;

        let grid = Tensor::cat(&[&u2_norm, &v2_norm], 1)
            .transpose(1, 2)
            .reshape([b_cur, self.h, self.w, 2]);

        let valid_mask = u2_norm
            .abs()
            .le(1.0)
            .logical_and(&v2_norm.abs().le(1.0))
            .reshape([b_cur, 1, self.h, self.w])
            .to_kind(depth_1.kind());

        let re_rendered_y1 = y2.grid_sampler(&grid, 0, 1, true);
        (re_rendered_y1, valid_mask)
    }
}

/// Обратно совместимая функция дифференцируемого обратного варпинга $P_{y_2 \to y_1}(\tilde{x}_0, y_2)$.
pub fn backward_warp(
    y2: &Tensor,
    depth_1: &Tensor,
    k1: &Tensor,
    k2: &Tensor,
    t_1_to_2: &Tensor,
) -> (Tensor, Tensor) {
    let shape = depth_1.size();
    let (b, h, w) = (shape[0], shape[2], shape[3]);
    let geom = PrecomputedWarpGeometry::new(
        b,
        h,
        w,
        k1,
        k2,
        t_1_to_2,
        (depth_1.kind(), depth_1.device()),
    );
    geom.warp_with_mask(y2, depth_1)
}

/// Абстракция нейросетевого бэкенда Marigold (VAE + U-Net).
pub trait MarigoldBackend {
    fn vae_encode_mode(&self, rgb: &Tensor) -> Result<Tensor, TchError>;
    fn vae_decode(&self, z_scaled: &Tensor) -> Result<Tensor, TchError>;
    fn unet_forward(
        &self,
        unet_input: &Tensor,
        t: &Tensor,
        encoder_hidden_states: &Tensor,
    ) -> Result<Tensor, TchError>;

    /// Число последовательных блоков декодера VAE для поблочного градиентного чекпоинтинга.
    /// `0` означает отсутствие разбиения (используется монолитный `vae_decode`).
    fn vae_decode_num_blocks(&self) -> usize {
        0
    }

    /// Прямой проход через `block_idx`-й блок декодера VAE (используется при `vae_decode_num_blocks() > 0`).
    fn vae_decode_block(&self, _block_idx: usize, _x: &Tensor) -> Result<Tensor, TchError> {
        Err(TchError::Torch(
            "Поблочное декодирование VAE не реализовано для данного бэкенда".to_string(),
        ))
    }
}

/// Бэкенд на базе экспортированных в TorchScript модулей Marigold (`CModule`).
#[derive(Debug)]
pub struct TorchScriptBackend {
    pub vae_encoder: CModule,
    pub vae_decoder: Option<CModule>,
    pub vae_decoder_blocks: Vec<CModule>,
    pub unet: CModule,
}

impl TorchScriptBackend {
    /// Загружает TorchScript-модули Marigold.
    /// Если рядом с `vae_decoder_path` существует каталог `vae_decoder_blocks/block_*.pt`,
    /// автоматически загружает поблочный декодер VAE (для поблочного чекпоинтинга аналогично `diffusers`)
    /// и не дублирует веса монолитного `vae_decoder.pt` в VRAM.
    pub fn load(
        vae_encoder_path: &str,
        vae_decoder_path: &str,
        unet_path: &str,
        device: Device,
    ) -> Result<Self, TchError> {
        let mut vae_encoder = CModule::load_on_device(vae_encoder_path, device)?;
        let mut unet = CModule::load_on_device(unet_path, device)?;
        vae_encoder.set_eval();
        unet.set_eval();

        let blocks_dir = Path::new(vae_decoder_path)
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("vae_decoder_blocks");

        let mut vae_decoder_blocks = Vec::new();
        if blocks_dir.is_dir() {
            let mut block_paths: Vec<PathBuf> = std::fs::read_dir(&blocks_dir)
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|entry| entry.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension().and_then(|s| s.to_str()) == Some("pt")
                        && p.file_name()
                            .and_then(|s| s.to_str())
                            .map(|name| name.starts_with("block_"))
                            .unwrap_or(false)
                })
                .collect();
            block_paths.sort();

            for path in block_paths {
                let mut m = CModule::load_on_device(&path, device)?;
                m.set_eval();
                vae_decoder_blocks.push(m);
            }
        }

        let vae_decoder = if vae_decoder_blocks.is_empty() {
            let mut m = CModule::load_on_device(vae_decoder_path, device)?;
            m.set_eval();
            Some(m)
        } else {
            println!(
                "[Rust DepthEstim] Загружен поблочный декодер VAE ({} блоков) из {}",
                vae_decoder_blocks.len(),
                blocks_dir.display()
            );
            None
        };

        Ok(Self {
            vae_encoder,
            vae_decoder,
            vae_decoder_blocks,
            unet,
        })
    }
}

impl MarigoldBackend for TorchScriptBackend {
    fn vae_encode_mode(&self, rgb: &Tensor) -> Result<Tensor, TchError> {
        self.vae_encoder.forward_ts(&[rgb])
    }

    fn vae_decode(&self, z_scaled: &Tensor) -> Result<Tensor, TchError> {
        if !self.vae_decoder_blocks.is_empty() {
            let mut x = z_scaled.shallow_clone();
            for block in &self.vae_decoder_blocks {
                x = block.forward_ts(&[&x])?;
            }
            Ok(x)
        } else if let Some(ref dec) = self.vae_decoder {
            dec.forward_ts(&[z_scaled])
        } else {
            Err(TchError::Torch(
                "Не загружен ни монолитный vae_decoder, ни vae_decoder_blocks".to_string(),
            ))
        }
    }

    fn unet_forward(
        &self,
        unet_input: &Tensor,
        t: &Tensor,
        encoder_hidden_states: &Tensor,
    ) -> Result<Tensor, TchError> {
        self.unet
            .forward_ts(&[unet_input, t, encoder_hidden_states])
    }

    fn vae_decode_num_blocks(&self) -> usize {
        self.vae_decoder_blocks.len()
    }

    fn vae_decode_block(&self, block_idx: usize, x: &Tensor) -> Result<Tensor, TchError> {
        self.vae_decoder_blocks[block_idx].forward_ts(&[x])
    }
}

/// Гиперпараметры геометрия-направляемой диффузии DepthEstim.
#[derive(Debug, Clone, Copy)]
pub struct DepthEstimConfig {
    pub eta_ssim: f64,
    pub gamma_reg: f64,
    pub lr_params: f64,
    pub lr_latent: f64,
    pub vae_scaling_factor: f64,
    /// Максимальное число сэмплов ансамбля, обрабатываемых параллельно в одном батче (по умолчанию 1;
    /// увеличение до 2..5 ускоряет ансамбль на GPU при наличии свободной VRAM).
    pub ensemble_batch_chunk: usize,
    /// Включает поблочный градиентный чекпоинтинг декодера VAE (аналог `enable_gradient_checkpointing`
    /// в `diffusers`): снижает пиковое потребление VRAM при `lr_latent > 0.0`, удерживая в памяти
    /// активации только одного блока декодера за раз и изолируя графы U-Net, VAE и Loss.
    pub vae_gradient_checkpointing: bool,
    pub device: Device,
}

impl Default for DepthEstimConfig {
    fn default() -> Self {
        Self {
            eta_ssim: 0.60,
            gamma_reg: 1e-3,
            lr_params: 1e-1,
            lr_latent: 1e-1,
            vae_scaling_factor: 0.18215,
            ensemble_batch_chunk: 1,
            vae_gradient_checkpointing: false,
            device: Device::cuda_if_available(),
        }
    }
}

/// Реализация фреймворка DepthEstim (Algorithm 1) поверх предобученной модели Marigold.
pub struct DepthEstim<B: MarigoldBackend> {
    pub backend: B,
    pub scheduler: DdimScheduler,
    pub empty_text_embed: Tensor,
    pub ssim_fn: SsimLoss,
    pub eta: f64,
    pub gamma: f64,
    pub lr_params: f64,
    pub lr_latent: f64,
    pub vae_scaling_factor: f64,
    pub ensemble_batch_chunk: usize,
    pub vae_gradient_checkpointing: bool,
    pub device: Device,
}

impl DepthEstim<TorchScriptBackend> {
    pub fn from_torchscript(
        vae_encoder_path: &str,
        vae_decoder_path: &str,
        unet_path: &str,
        empty_text_embed_path: &str,
        config: DepthEstimConfig,
    ) -> Result<Self, TchError> {
        let backend = TorchScriptBackend::load(
            vae_encoder_path,
            vae_decoder_path,
            unet_path,
            config.device,
        )?;
        let empty_text_embed = Tensor::load(empty_text_embed_path)?
            .to_device(config.device)
            .set_requires_grad(false);
        let scheduler = DdimScheduler::marigold_default(config.device);

        Ok(Self::new(backend, scheduler, empty_text_embed, config))
    }
}

impl<B: MarigoldBackend> DepthEstim<B> {
    pub fn new(
        backend: B,
        scheduler: DdimScheduler,
        empty_text_embed: Tensor,
        config: DepthEstimConfig,
    ) -> Self {
        let empty_text_embed = empty_text_embed
            .to_device(config.device)
            .set_requires_grad(false);

        Self {
            backend,
            scheduler,
            empty_text_embed,
            ssim_fn: SsimLoss::default(),
            eta: config.eta_ssim,
            gamma: config.gamma_reg,
            lr_params: config.lr_params,
            lr_latent: config.lr_latent,
            vae_scaling_factor: config.vae_scaling_factor,
            ensemble_batch_chunk: config.ensemble_batch_chunk.max(1),
            vae_gradient_checkpointing: config.vae_gradient_checkpointing,
            device: config.device,
        }
    }

    /// Включает или отключает поблочный градиентный чекпоинтинг декодера VAE.
    pub fn set_vae_gradient_checkpointing(&mut self, enabled: bool) {
        self.vae_gradient_checkpointing = enabled;
    }

    /// Кодирование входного RGB-изображения (в диапазоне `[-1, 1]`) через энкодер VAE.
    pub fn encode_rgb(&self, rgb: &Tensor) -> Result<Tensor, TchError> {
        let mode = self.backend.vae_encode_mode(rgb)?;
        Ok(mode * self.vae_scaling_factor)
    }

    /// Усреднение 3 декодированных каналов и покадровая min-max нормализация в `[0, 1]`.
    fn postprocess_decoded_depth(decoded: &Tensor) -> Tensor {
        let depth_rel = decoded.mean_dim(&[1i64][..], true, Kind::Float);
        let depth_min = depth_rel.amin(&[2i64, 3i64][..], true);
        let depth_max = depth_rel.amax(&[2i64, 3i64][..], true);

        (&depth_rel - &depth_min) / (&depth_max - &depth_min + 1e-6)
    }

    /// Декодирование латента глубины `z_0` в пиксельное пространство $D(z_0)$ и нормализация в `[0, 1]`.
    pub fn decode_depth_latent(&self, z_0: &Tensor) -> Result<Tensor, TchError> {
        let z_scaled = z_0 * (1.0 / self.vae_scaling_factor);
        let decoded = self.backend.vae_decode(&z_scaled)?;
        Ok(Self::postprocess_decoded_depth(&decoded))
    }

    /// Поблочный градиентный чекпоинтинг декодера VAE (аналог `torch.utils.checkpoint` в `diffusers`):
    ///
    /// Если бэкенд предоставляет разбиение на $K$ блоков (`vae_decode_num_blocks() > 0`):
    /// 1. Прямой проход под `tch::no_grad` сохраняет только граничные тензоры между блоками (без активаций слоёв).
    /// 2. Вычисляется VJP через постобработку (`mean_dim` + min-max).
    /// 3. В обратном порядке `i = K-1 .. 0` каждый блок перевычисляется в локальном графе, вычисляется VJP
    ///    и сразу освобождаются как внутренние активации блока, так и его входной чекпоинт.
    ///
    /// Если бэкенд монолитный (`vae_decode_num_blocks() == 0`), выполняется внешний VJP через весь `decode_depth_latent`.
    pub fn vae_decode_checkpointed_vjp(
        &self,
        z0_hat_detached: &Tensor,
        grad_x0_rel: &Tensor,
    ) -> Result<Tensor, TchError> {
        let num_blocks = self.backend.vae_decode_num_blocks();
        if num_blocks > 0 {
            let inv_scale = 1.0 / self.vae_scaling_factor;

            // 1. Прямой проход без градиентов с сохранением только входов каждого блока
            let (mut checkpoints, decoded_detached) =
                tch::no_grad(|| -> Result<(Vec<Tensor>, Tensor), TchError> {
                    let mut ckpts = Vec::with_capacity(num_blocks);
                    let mut cur = (z0_hat_detached * inv_scale).detach();
                    for i in 0..num_blocks {
                        ckpts.push(cur.shallow_clone());
                        cur = self.backend.vae_decode_block(i, &cur)?;
                    }
                    Ok((ckpts, cur))
                })?;

            // 2. VJP через постобработку выхода VAE (3 канала -> 1 канал)
            let mut grad_cur = {
                let dec_leaf = decoded_detached.detach().set_requires_grad(true);
                let x0_rel = Self::postprocess_decoded_depth(&dec_leaf);
                let vjp_scalar = (&x0_rel * grad_x0_rel).sum(Kind::Float);
                let mut grads = Tensor::run_backward(&[vjp_scalar], &[&dec_leaf], false, false);
                grads
                    .pop()
                    .expect("run_backward не вернул градиент по выходу декодера VAE")
            };
            drop(decoded_detached);

            // 3. Поблочная рематериализация от выхода ко входу
            for i in (0..num_blocks).rev() {
                let ckpt_in = checkpoints
                    .pop()
                    .expect("Несоответствие числа сохранённых чекпоинтов декодера VAE");
                grad_cur = {
                    let block_in = ckpt_in.detach().set_requires_grad(true);
                    let block_out = self.backend.vae_decode_block(i, &block_in)?;
                    let vjp_scalar = (&block_out * &grad_cur).sum(Kind::Float);
                    let mut grads =
                        Tensor::run_backward(&[vjp_scalar], &[&block_in], false, false);
                    grads
                        .pop()
                        .expect("run_backward не вернул градиент по входу блока VAE")
                };
            }

            Ok(tch::no_grad(|| grad_cur * inv_scale))
        } else {
            let z0_leaf = z0_hat_detached.detach().set_requires_grad(true);
            let x0_rel_recomp = self.decode_depth_latent(&z0_leaf)?;
            let vjp_scalar = (&x0_rel_recomp * grad_x0_rel).sum(Kind::Float);
            let mut grads = Tensor::run_backward(&[vjp_scalar], &[&z0_leaf], false, false);
            Ok(grads
                .pop()
                .expect("run_backward не вернул градиент по z0_hat в vae_decode_checkpointed_vjp"))
        }
    }

    /// Изолированный VJP через U-Net + формулу Твиди:
    /// $\frac{\partial \mathcal{L}}{\partial z_t} = \left(\frac{\partial \hat{z}_0}{\partial z_t}\right)^\top g_{\hat{z}_0}$.
    ///
    /// Вызывается после освобождения активаций декодера VAE, чтобы графы U-Net и VAE не пересекались в VRAM.
    fn unet_tweedie_checkpointed_vjp(
        &self,
        z_t_detached: &Tensor,
        z_y: &Tensor,
        t: &Tensor,
        encoder_hidden_states: &Tensor,
        sqrt_alpha: f64,
        sqrt_one_minus_alpha: f64,
        grad_z0: &Tensor,
    ) -> Result<Tensor, TchError> {
        let z_t_leaf = z_t_detached.detach().set_requires_grad(true);
        let (z0_hat_recomp, _eps_recomp) = self.predict_tweedie_and_score_fast(
            &z_t_leaf,
            z_y,
            t,
            encoder_hidden_states,
            sqrt_alpha,
            sqrt_one_minus_alpha,
        )?;
        let vjp_scalar = (&z0_hat_recomp * grad_z0).sum(Kind::Float);
        let mut grads = Tensor::run_backward(&[vjp_scalar], &[&z_t_leaf], false, false);
        Ok(grads
            .pop()
            .expect("run_backward не вернул градиент по z_t в unet_tweedie_checkpointed_vjp"))
    }

    /// Быстрое вычисление $\mathcal{L}_{\text{geo}}$ с использованием предвычисленной геометрии `PrecomputedWarpGeometry`.
    pub fn compute_geometric_loss_fast(
        &self,
        y1: &Tensor,
        y2: &Tensor,
        x0_tilde: &Tensor,
        geom: &PrecomputedWarpGeometry,
        s_hat: Option<&Tensor>,
        t_hat: Option<&Tensor>,
    ) -> Tensor {
        let y1_warped = geom.warp_image(y2, x0_tilde);
        let b_cur = y1_warped.size()[0];
        let y1_ref = if y1.size()[0] == b_cur {
            y1.shallow_clone()
        } else {
            y1.repeat([b_cur / y1.size()[0], 1, 1, 1])
        };

        let ssim_val = self.ssim_fn.forward(&y1_ref, &y1_warped);
        let l1_val = (&y1_ref - &y1_warped).abs().mean(Kind::Float);
        let mut loss_geo = (1.0 - ssim_val) * (self.eta * 0.5) + l1_val * (1.0 - self.eta);

        if let (Some(s), Some(t)) = (s_hat, t_hat) {
            let reg_loss = ((s * s).sum(Kind::Float) + (t * t).sum(Kind::Float)) * self.gamma;
            loss_geo = loss_geo + reg_loss;
        }

        loss_geo
    }

    /// Обратно совместимый метод вычисления геометрической функции потерь $\mathcal{L}_{\text{geo}}$ (Ур. 14 и 17).
    pub fn compute_geometric_loss(
        &self,
        y1: &Tensor,
        y2: &Tensor,
        x0_tilde: &Tensor,
        k1: &Tensor,
        k2: &Tensor,
        t_1_to_2: &Tensor,
        s_hat: Option<&Tensor>,
        t_hat: Option<&Tensor>,
    ) -> Tensor {
        let shape = x0_tilde.size();
        let geom = PrecomputedWarpGeometry::new(
            shape[0],
            shape[2],
            shape[3],
            k1,
            k2,
            t_1_to_2,
            (x0_tilde.kind(), x0_tilde.device()),
        );
        self.compute_geometric_loss_fast(y1, y2, x0_tilde, &geom, s_hat, t_hat)
    }

    /// Быстрый выбор глобального масштаба $g_s^* = \arg\min_{g_s} \mathcal{L}_{\text{geo}}$ с одной синхронизацией GPU->CPU.
    pub fn search_global_scale_fast(
        &self,
        x0_rel: &Tensor,
        y1: &Tensor,
        y2: &Tensor,
        geom: &PrecomputedWarpGeometry,
        candidate_scales: Option<&[f64]>,
    ) -> f64 {
        const DEFAULT_SCALES: [f64; 8] = [1.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let scales = candidate_scales.unwrap_or(&DEFAULT_SCALES);

        tch::no_grad(|| {
            let mut losses = Vec::with_capacity(scales.len());
            for &gs in scales {
                let scaled_depth = (x0_rel * gs).clamp_min(1e-3);
                let loss =
                    self.compute_geometric_loss_fast(y1, y2, &scaled_depth, geom, None, None);
                losses.push(loss);
            }
            // Единственная синхронизация с хостом через argmin на устройстве
            let best_idx = Tensor::stack(&losses, 0)
                .argmin(0, false)
                .int64_value(&[]) as usize;
            scales[best_idx]
        })
    }

    /// Обратно совместимый выбор глобального масштаба $g_s^*$ (Раздел 7.3).
    pub fn search_global_scale(
        &self,
        x0_rel: &Tensor,
        y1: &Tensor,
        y2: &Tensor,
        k1: &Tensor,
        k2: &Tensor,
        t_1_to_2: &Tensor,
        candidate_scales: Option<&[f64]>,
    ) -> f64 {
        let shape = x0_rel.size();
        let geom = PrecomputedWarpGeometry::new(
            shape[0],
            shape[2],
            shape[3],
            k1,
            k2,
            t_1_to_2,
            (x0_rel.kind(), x0_rel.device()),
        );
        self.search_global_scale_fast(x0_rel, y1, y2, &geom, candidate_scales)
    }

    /// Быстрое вычисление формулы Твиди со скалярными коэффициентами `sqrt_alpha` и `sqrt_one_minus_alpha`.
    pub fn predict_tweedie_and_score_fast(
        &self,
        z_t: &Tensor,
        z_y: &Tensor,
        t: &Tensor,
        encoder_hidden_states: &Tensor,
        sqrt_alpha: f64,
        sqrt_one_minus_alpha: f64,
    ) -> Result<(Tensor, Tensor), TchError> {
        let unet_input = Tensor::cat(&[z_y, z_t], 1);
        let model_pred = self
            .backend
            .unet_forward(&unet_input, t, encoder_hidden_states)?;

        let (z0_hat, eps) = match self.scheduler.prediction_type {
            PredictionType::Epsilon => {
                let z0_hat = (z_t - &model_pred * sqrt_one_minus_alpha) * (1.0 / sqrt_alpha);
                (z0_hat, model_pred)
            }
            PredictionType::VPrediction => {
                let z0_hat = z_t * sqrt_alpha - &model_pred * sqrt_one_minus_alpha;
                let eps = &model_pred * sqrt_alpha + z_t * sqrt_one_minus_alpha;
                (z0_hat, eps)
            }
        };

        Ok((z0_hat, eps))
    }

    /// Обратно совместимый метод `predict_tweedie_and_score`.
    pub fn predict_tweedie_and_score(
        &self,
        z_t: &Tensor,
        z_y: &Tensor,
        t: &Tensor,
        alpha_bar_t: &Tensor,
    ) -> Result<(Tensor, Tensor), TchError> {
        let b = z_t.size()[0];
        let embed_shape = self.empty_text_embed.size();
        let encoder_hidden_states = self
            .empty_text_embed
            .expand([b, embed_shape[1], embed_shape[2]], false);

        let alpha_val = alpha_bar_t.double_value(&[]);
        self.predict_tweedie_and_score_fast(
            z_t,
            z_y,
            t,
            &encoder_hidden_states,
            alpha_val.sqrt(),
            (1.0 - alpha_val).sqrt(),
        )
    }

    /// Внутренний оптимизированный цикл DDIM, принимающий уже закодированный `z_y` и `PrecomputedWarpGeometry`.
    fn sample_with_precomputed(
        &self,
        y1: &Tensor,
        y2: &Tensor,
        z_y_base: &Tensor,
        geom: &PrecomputedWarpGeometry,
        batch_multiplier: i64,
        mut global_scale: Option<f64>,
    ) -> Result<(Tensor, Option<f64>), TchError> {
        let b_base = y1.size()[0];
        let b = b_base * batch_multiplier;
        let need_latent_grad = self.lr_latent.abs() > 0.0;
        let use_vae_ckpt = need_latent_grad && self.vae_gradient_checkpointing;

        let z_y = if batch_multiplier == 1 {
            z_y_base.shallow_clone()
        } else {
            z_y_base.repeat([batch_multiplier, 1, 1, 1])
        };

        let embed_shape = self.empty_text_embed.size();
        let encoder_hidden_states = self
            .empty_text_embed
            .expand([b, embed_shape[1], embed_shape[2]], false);

        let mut s_hat = Tensor::full([b, 1, 1, 1], 0.5413, (Kind::Float, self.device))
            .set_requires_grad(true);
        let mut t_hat = Tensor::full([b, 1, 1, 1], -1.0, (Kind::Float, self.device))
            .set_requires_grad(true);

        let mut z_t = Tensor::randn_like(&z_y);
        // Буфер шага времени, переиспользуемый через fill_ без новых аллокаций
        let mut t_tensor = Tensor::zeros([b], (Kind::Int64, self.device));

        for &coeffs in &self.scheduler.step_coeffs {
            let _ = t_tensor.fill_(coeffs.t);

            // В режиме Scale & Shift Only (lr_latent == 0.0) или при vae_gradient_checkpointing == true
            // первичный прямой проход U-Net и VAE выполняется без сохранения активаций (tch::no_grad).
            let (x0_rel, z0_hat, eps_pred) = if need_latent_grad && !use_vae_ckpt {
                z_t = z_t.detach().set_requires_grad(true);
                let (z0_hat, eps_pred) = self.predict_tweedie_and_score_fast(
                    &z_t,
                    &z_y,
                    &t_tensor,
                    &encoder_hidden_states,
                    coeffs.sqrt_alpha_bar_t,
                    coeffs.sqrt_one_minus_alpha_bar_t,
                )?;
                let x0_rel = self.decode_depth_latent(&z0_hat)?;
                (x0_rel, z0_hat, eps_pred)
            } else {
                tch::no_grad(|| -> Result<(Tensor, Tensor, Tensor), TchError> {
                    let (z0_hat, eps_pred) = self.predict_tweedie_and_score_fast(
                        &z_t,
                        &z_y,
                        &t_tensor,
                        &encoder_hidden_states,
                        coeffs.sqrt_alpha_bar_t,
                        coeffs.sqrt_one_minus_alpha_bar_t,
                    )?;
                    let x0_rel = self.decode_depth_latent(&z0_hat)?;
                    Ok((x0_rel, z0_hat, eps_pred))
                })?
            };

            let gs = match global_scale {
                Some(val) => val,
                None => {
                    let x0_first = if batch_multiplier == 1 {
                        x0_rel.detach()
                    } else {
                        x0_rel.narrow(0, 0, b_base).detach()
                    };
                    let found = self.search_global_scale_fast(&x0_first, y1, y2, geom, None);
                    global_scale = Some(found);
                    found
                }
            };

            if use_vae_ckpt {
                // Сегмент 1: обратный проход только через функцию потерь (Warp + SSIM + Scale/Shift)
                let (grad_s, grad_t, grad_x0_rel) = {
                    let x0_rel_leaf = x0_rel.detach().set_requires_grad(true);
                    let x0_tilde = (&s_hat.softplus() * &x0_rel_leaf + t_hat.softplus()) * gs;
                    let loss_geo = self.compute_geometric_loss_fast(
                        y1,
                        y2,
                        &x0_tilde,
                        geom,
                        Some(&s_hat),
                        Some(&t_hat),
                    );
                    let mut grads = Tensor::run_backward(
                        &[loss_geo],
                        &[&s_hat, &t_hat, &x0_rel_leaf],
                        false,
                        false,
                    );
                    let grad_x0_rel = grads.pop().unwrap();
                    let grad_t = grads.pop().unwrap();
                    let grad_s = grads.pop().unwrap();
                    (grad_s, grad_t, grad_x0_rel)
                };
                drop(x0_rel);

                // Сегмент 2: поблочная рематериализация декодера VAE и немедленное освобождение его активаций
                let grad_z0 = self.vae_decode_checkpointed_vjp(&z0_hat, &grad_x0_rel)?;
                drop(grad_x0_rel);

                // Сегмент 3: обратный проход через U-Net после полного освобождения памяти VAE
                let grad_zt = self.unet_tweedie_checkpointed_vjp(
                    &z_t,
                    &z_y,
                    &t_tensor,
                    &encoder_hidden_states,
                    coeffs.sqrt_alpha_bar_t,
                    coeffs.sqrt_one_minus_alpha_bar_t,
                    &grad_z0,
                )?;
                drop(grad_z0);

                tch::no_grad(|| {
                    s_hat = (&s_hat - &grad_s * self.lr_params)
                        .detach()
                        .set_requires_grad(true);
                    t_hat = (&t_hat - &grad_t * self.lr_params)
                        .detach()
                        .set_requires_grad(true);

                    z_t = &z0_hat * coeffs.sqrt_alpha_bar_prev
                        + (&eps_pred - &grad_zt * self.lr_latent)
                            * coeffs.sqrt_one_minus_alpha_bar_prev;
                });
            } else if need_latent_grad {
                let x0_tilde = (&s_hat.softplus() * &x0_rel + t_hat.softplus()) * gs;
                let loss_geo = self.compute_geometric_loss_fast(
                    y1,
                    y2,
                    &x0_tilde,
                    geom,
                    Some(&s_hat),
                    Some(&t_hat),
                );
                let grads =
                    Tensor::run_backward(&[loss_geo], &[&s_hat, &t_hat, &z_t], false, false);
                let (grad_s, grad_t, grad_zt) = (&grads[0], &grads[1], &grads[2]);

                tch::no_grad(|| {
                    s_hat = (&s_hat - grad_s * self.lr_params)
                        .detach()
                        .set_requires_grad(true);
                    t_hat = (&t_hat - grad_t * self.lr_params)
                        .detach()
                        .set_requires_grad(true);

                    z_t = &z0_hat * coeffs.sqrt_alpha_bar_prev
                        + (&eps_pred - grad_zt * self.lr_latent)
                            * coeffs.sqrt_one_minus_alpha_bar_prev;
                });
            } else {
                let x0_tilde = (&s_hat.softplus() * &x0_rel + t_hat.softplus()) * gs;
                let loss_geo = self.compute_geometric_loss_fast(
                    y1,
                    y2,
                    &x0_tilde,
                    geom,
                    Some(&s_hat),
                    Some(&t_hat),
                );
                let grads = Tensor::run_backward(&[loss_geo], &[&s_hat, &t_hat], false, false);
                let (grad_s, grad_t) = (&grads[0], &grads[1]);

                tch::no_grad(|| {
                    s_hat = (&s_hat - grad_s * self.lr_params)
                        .detach()
                        .set_requires_grad(true);
                    t_hat = (&t_hat - grad_t * self.lr_params)
                        .detach()
                        .set_requires_grad(true);

                    z_t = &z0_hat * coeffs.sqrt_alpha_bar_prev
                        + &eps_pred * coeffs.sqrt_one_minus_alpha_bar_prev;
                });
            }
        }

        let gs = global_scale.unwrap_or(1.0);
        let final_metric_depth = tch::no_grad(|| -> Result<Tensor, TchError> {
            let final_rel = self.decode_depth_latent(&z_t)?;
            Ok((&s_hat.softplus() * final_rel + t_hat.softplus()) * gs)
        })?;

        Ok((final_metric_depth, global_scale))
    }

    /// Основной цикл геометрия-направляемой диффузии для одного сэмпла (Algorithm 1).
    pub fn sample_single(
        &mut self,
        y1: &Tensor,
        y2: &Tensor,
        k1: &Tensor,
        k2: &Tensor,
        t_1_to_2: &Tensor,
        num_inference_steps: usize,
        global_scale: Option<f64>,
    ) -> Result<Tensor, TchError> {
        let shape = y1.size();
        let (b, h, w) = (shape[0], shape[2], shape[3]);
        self.scheduler.set_timesteps(num_inference_steps);

        let geom = PrecomputedWarpGeometry::new(
            b,
            h,
            w,
            k1,
            k2,
            t_1_to_2,
            (y1.kind(), self.device),
        );
        let z_y = tch::no_grad(|| self.encode_rgb(&(y1 * 2.0 - 1.0)))?;

        let (depth, _) =
            self.sample_with_precomputed(y1, y2, &z_y, &geom, 1, global_scale)?;
        Ok(depth)
    }

    /// Предсказание с ансамблированием:
    /// * один раз кодирует `y1` через `encode_rgb` и один раз предвычисляет геометрию варпинга;
    /// * переиспользует найденный `global_scale` между всеми сэмплами ансамбля;
    /// * при `ensemble_batch_chunk > 1` батчит несколько траекторий ансамбля параллельно на GPU.
    pub fn forward(
        &mut self,
        y1: &Tensor,
        y2: &Tensor,
        k1: &Tensor,
        k2: &Tensor,
        t_1_to_2: &Tensor,
        num_inference_steps: usize,
        ensemble_size: usize,
        mut global_scale: Option<f64>,
    ) -> Result<Tensor, TchError> {
        assert!(ensemble_size > 0, "ensemble_size должно быть больше нуля");
        let shape = y1.size();
        let (b, h, w) = (shape[0], shape[2], shape[3]);
        self.scheduler.set_timesteps(num_inference_steps);

        // 1. Однократное предвычисление геометрии камер и латента z_y для всего ансамбля
        let geom = PrecomputedWarpGeometry::new(
            b,
            h,
            w,
            k1,
            k2,
            t_1_to_2,
            (y1.kind(), self.device),
        );
        let z_y = tch::no_grad(|| self.encode_rgb(&(y1 * 2.0 - 1.0)))?;

        // 2. Пакетное выполнение траекторий ансамбля с инкрементальным накоплением суммы (экономия VRAM)
        let chunk_size = self.ensemble_batch_chunk.min(ensemble_size);
        let mut accumulated = Tensor::zeros([b, 1, h, w], (y1.kind(), self.device));
        let mut remaining = ensemble_size;

        while remaining > 0 {
            let cur_chunk = remaining.min(chunk_size);
            let (chunk_pred, gs_found) = self.sample_with_precomputed(
                y1,
                y2,
                &z_y,
                &geom,
                cur_chunk as i64,
                global_scale,
            )?;
            if global_scale.is_none() {
                global_scale = gs_found;
            }

            if cur_chunk == 1 {
                accumulated += chunk_pred;
            } else {
                // Сворачиваем [cur_chunk * B, 1, H, W] -> [cur_chunk, B, 1, H, W] и суммируем по чанку
                let reshaped = chunk_pred.reshape([cur_chunk as i64, b, 1, h, w]);
                accumulated += reshaped.sum_dim_intlist(&[0i64][..], false, Kind::Float);
            }
            remaining -= cur_chunk;
        }

        Ok(accumulated * (1.0 / (ensemble_size as f64)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyMarigoldBackend {
        use_blocks: bool,
    }

    impl MarigoldBackend for DummyMarigoldBackend {
        fn vae_encode_mode(&self, rgb: &Tensor) -> Result<Tensor, TchError> {
            let pooled = rgb.avg_pool2d(&[8, 8], &[8, 8], &[0, 0], false, true, None);
            let ch1 = pooled.narrow(1, 0, 1);
            Ok(Tensor::cat(&[&pooled, &ch1], 1))
        }

        fn vae_decode(&self, z_scaled: &Tensor) -> Result<Tensor, TchError> {
            let mut x = z_scaled.shallow_clone();
            for i in 0..3 {
                x = self.vae_decode_block(i, &x)?;
            }
            Ok(x)
        }

        fn vae_decode_num_blocks(&self) -> usize {
            if self.use_blocks { 3 } else { 0 }
        }

        fn vae_decode_block(&self, block_idx: usize, x: &Tensor) -> Result<Tensor, TchError> {
            let s = x.size();
            match block_idx {
                0 => Ok(x.narrow(1, 0, 3).upsample_bilinear2d(
                    &[s[2] * 2, s[3] * 2],
                    false,
                    None,
                    None,
                )),
                1 => Ok(x.silu().upsample_bilinear2d(
                    &[s[2] * 2, s[3] * 2],
                    false,
                    None,
                    None,
                )),
                2 => Ok((x * 0.9 + 0.1).upsample_bilinear2d(
                    &[s[2] * 2, s[3] * 2],
                    false,
                    None,
                    None,
                )),
                _ => Err(TchError::Torch("Неверный индекс блока".to_string())),
            }
        }

        fn unet_forward(
            &self,
            unet_input: &Tensor,
            _t: &Tensor,
            _encoder_hidden_states: &Tensor,
        ) -> Result<Tensor, TchError> {
            let z_y = unet_input.narrow(1, 0, 4);
            let z_t = unet_input.narrow(1, 4, 4);
            Ok(z_t * 0.5 + z_y * 0.1)
        }
    }

    #[test]
    fn test_depthestim_end_to_end() -> Result<(), TchError> {
        let device = Device::Cpu;
        let b = 1;
        let (h, w) = (32, 32);

        let y1 = Tensor::rand([b, 3, h, w], (Kind::Float, device));
        let y2 = Tensor::rand([b, 3, h, w], (Kind::Float, device));

        let k1 = Tensor::eye(3, (Kind::Float, device))
            .unsqueeze(0)
            .expand([b, 3, 3], false);
        let k2 = k1.shallow_clone();
        let t_1_to_2 = Tensor::eye(4, (Kind::Float, device))
            .unsqueeze(0)
            .expand([b, 4, 4], false);

        let config = DepthEstimConfig {
            device,
            ensemble_batch_chunk: 2,
            ..Default::default()
        };
        let scheduler = DdimScheduler::marigold_default(device);
        let empty_text_embed = Tensor::zeros([1, 2, 16], (Kind::Float, device));

        let mut model = DepthEstim::new(
            DummyMarigoldBackend { use_blocks: false },
            scheduler,
            empty_text_embed,
            config,
        );
        let pred = model.forward(&y1, &y2, &k1, &k2, &t_1_to_2, 4, 2, None)?;

        assert_eq!(pred.size(), vec![b, 1, h, w]);
        Ok(())
    }

    #[test]
    fn test_vae_blockwise_checkpointing_matches_standard() -> Result<(), TchError> {
        let device = Device::Cpu;
        let b = 1;
        let (h, w) = (32, 32);

        tch::manual_seed(12345);
        let y1 = Tensor::rand([b, 3, h, w], (Kind::Float, device));
        let y2 = Tensor::rand([b, 3, h, w], (Kind::Float, device));
        let k1 = Tensor::eye(3, (Kind::Float, device))
            .unsqueeze(0)
            .expand([b, 3, 3], false);
        let k2 = k1.shallow_clone();
        let t_1_to_2 = Tensor::eye(4, (Kind::Float, device))
            .unsqueeze(0)
            .expand([b, 4, 4], false);
        let empty_text_embed = Tensor::zeros([1, 2, 16], (Kind::Float, device));

        tch::manual_seed(42);
        let mut model_std = DepthEstim::new(
            DummyMarigoldBackend { use_blocks: false },
            DdimScheduler::marigold_default(device),
            empty_text_embed.shallow_clone(),
            DepthEstimConfig {
                device,
                vae_gradient_checkpointing: false,
                ..Default::default()
            },
        );
        let pred_std = model_std.forward(&y1, &y2, &k1, &k2, &t_1_to_2, 3, 1, Some(10.0))?;

        tch::manual_seed(42);
        let mut model_ckpt = DepthEstim::new(
            DummyMarigoldBackend { use_blocks: true },
            DdimScheduler::marigold_default(device),
            empty_text_embed,
            DepthEstimConfig {
                device,
                vae_gradient_checkpointing: true,
                ..Default::default()
            },
        );
        let pred_ckpt = model_ckpt.forward(&y1, &y2, &k1, &k2, &t_1_to_2, 3, 1, Some(10.0))?;

        let max_diff = (&pred_std - &pred_ckpt)
            .abs()
            .max()
            .double_value(&[]);
        assert!(
            max_diff < 1e-5,
            "Отклонение между стандартным backward и поблочным VAE checkpointing слишком велико: {max_diff}"
        );
        Ok(())
    }
}