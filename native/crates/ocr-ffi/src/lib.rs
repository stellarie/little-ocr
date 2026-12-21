use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const EXPECTED_ABI_VERSION: i32 = 1;

type AbiVersionFn = unsafe extern "C" fn() -> c_int;
type MaxThreadsFn = unsafe extern "C" fn() -> c_int;
type F32PackedFloatsFn = unsafe extern "C" fn(i64, i64) -> i64;
type F32PackFn = unsafe extern "C" fn(*const f32, i64, i64, *mut f32);
type F32PackMtFn = unsafe extern "C" fn(*const f32, i64, i64, *mut f32, c_int);
type F32PackTFn = unsafe extern "C" fn(*const f32, i64, i64, *mut f32, c_int);
type F32TransposeFn = unsafe extern "C" fn(*const f32, i64, i64, *mut f32, c_int);
type F32GemmFn = unsafe extern "C" fn(*const f32, i64, *const f32, i64, i64, *mut f32, c_int) -> c_int;
type F32GemvFn = unsafe extern "C" fn(*const f32, *const f32, i64, i64, *mut f32, c_int) -> c_int;
type T2GemmFn = unsafe extern "C" fn(
    *const f32,
    i64,
    *const u8,
    *const u16,
    i64,
    i64,
    *mut f32,
    c_int,
) -> c_int;
type T2GemvFn =
    unsafe extern "C" fn(*const f32, *const u8, *const u16, i64, i64, *mut f32, c_int) -> c_int;
type Q8GemmFn = unsafe extern "C" fn(
    *const f32,
    i64,
    *const i8,
    *const u16,
    i64,
    i64,
    *mut f32,
    c_int,
) -> c_int;
type Q8GemvFn =
    unsafe extern "C" fn(*const f32, *const i8, *const u16, i64, i64, *mut f32, c_int) -> c_int;
type Q8GemmDeqFn = unsafe extern "C" fn(
    *const f32,
    i64,
    *const i8,
    *const u16,
    i64,
    i64,
    *mut f32,
    c_int,
) -> c_int;

pub struct LittleGemm {
    _lib: Library,
    path: PathBuf,
    abi_version: AbiVersionFn,
    max_threads: MaxThreadsFn,
    f32_packed_floats: F32PackedFloatsFn,
    f32_pack: F32PackFn,
    f32_pack_mt: F32PackMtFn,
    f32_pack_t: F32PackTFn,
    f32_transpose: F32TransposeFn,
    f32_gemm: F32GemmFn,
    f32_gemv: F32GemvFn,
    t2_gemm: T2GemmFn,
    t2_gemv: T2GemvFn,
    q8_gemm: Q8GemmFn,
    q8_gemv: Q8GemvFn,
    q8_gemm_deq: Q8GemmDeqFn,
}

// Safety: all symbols in little_gemm are thread-safe C entry points (see little_gemm.h),
// and the Library handle is kept alive for the lifetime of LittleGemm.
unsafe impl Send for LittleGemm {}
unsafe impl Sync for LittleGemm {}

fn lib_filename() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "little_gemm.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "liblittle_gemm.dylib"
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        "liblittle_gemm.so"
    }
}

fn candidate_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let name = lib_filename();

    if let Ok(env_path) = std::env::var("LITTLE_GEMM_PATH") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_dir() {
                paths.push(p.join(name));
            } else {
                paths.push(p);
            }
            return paths;
        }
    }

    let rel_suffixes = [
        format!("../../../little-infer/gemm/build/{name}"),
        format!("../../../../little-infer/gemm/build/{name}"),
        format!("../../little-infer/gemm/build/{name}"),
        format!("../little-infer/gemm/build/{name}"),
        format!("little-infer/gemm/build/{name}"),
    ];

    // Relative to compile-time manifest dir (crates/ocr-ffi)
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in &rel_suffixes {
        paths.push(manifest_dir.join(rel));
    }

    // Relative to current working directory
    if let Ok(cwd) = std::env::current_dir() {
        for rel in &rel_suffixes {
            paths.push(cwd.join(rel));
        }
    }

    // Relative to current executable directory
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            paths.push(dir.join(name));
            for rel in &rel_suffixes {
                paths.push(dir.join(rel));
            }
        }
    }

    // System library search path fallback
    paths.push(PathBuf::from(name));
    paths
}

impl LittleGemm {
    /// Load `little_gemm` from an explicit path. Returns `None` if loading or symbol lookup fails.
    pub fn load_from_path(path: impl AsRef<Path>) -> Option<Self> {
        let path = path.as_ref();
        unsafe {
            let lib = Library::new(path).ok()?;
            let abi_version: AbiVersionFn = *lib.get(b"little_abi_version\0").ok()?;
            if abi_version() != EXPECTED_ABI_VERSION {
                return None;
            }
            let max_threads: MaxThreadsFn = *lib.get(b"little_max_threads\0").ok()?;
            let f32_packed_floats: F32PackedFloatsFn =
                *lib.get(b"little_f32_packed_floats\0").ok()?;
            let f32_pack: F32PackFn = *lib.get(b"little_f32_pack\0").ok()?;
            let f32_pack_mt: F32PackMtFn = *lib.get(b"little_f32_pack_mt\0").ok()?;
            let f32_pack_t: F32PackTFn = *lib.get(b"little_f32_pack_t\0").ok()?;
            let f32_transpose: F32TransposeFn = *lib.get(b"little_f32_transpose\0").ok()?;
            let f32_gemm: F32GemmFn = *lib.get(b"little_f32_gemm\0").ok()?;
            let f32_gemv: F32GemvFn = *lib.get(b"little_f32_gemv\0").ok()?;
            let t2_gemm: T2GemmFn = *lib.get(b"little_t2_gemm\0").ok()?;
            let t2_gemv: T2GemvFn = *lib.get(b"little_t2_gemv\0").ok()?;
            let q8_gemm: Q8GemmFn = *lib.get(b"little_q8_gemm\0").ok()?;
            let q8_gemv: Q8GemvFn = *lib.get(b"little_q8_gemv\0").ok()?;
            let q8_gemm_deq: Q8GemmDeqFn = *lib.get(b"little_q8_gemm_deq\0").ok()?;

            Some(Self {
                _lib: lib,
                path: path.to_path_buf(),
                abi_version,
                max_threads,
                f32_packed_floats,
                f32_pack,
                f32_pack_mt,
                f32_pack_t,
                f32_transpose,
                f32_gemm,
                f32_gemv,
                t2_gemm,
                t2_gemv,
                q8_gemm,
                q8_gemv,
                q8_gemm_deq,
            })
        }
    }

    /// Discover and load `little_gemm` from `LITTLE_GEMM_PATH` or standard relative build paths.
    pub fn load() -> Option<Self> {
        for candidate in candidate_paths() {
            if let Some(gemm) = Self::load_from_path(&candidate) {
                return Some(gemm);
            }
        }
        None
    }

    /// Process-wide lazily loaded `LittleGemm` instance.
    pub fn global() -> Option<&'static Self> {
        static INSTANCE: OnceLock<Option<LittleGemm>> = OnceLock::new();
        INSTANCE.get_or_init(Self::load).as_ref()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn abi_version(&self) -> i32 {
        unsafe { (self.abi_version)() as i32 }
    }

    pub fn max_threads(&self) -> i32 {
        unsafe { (self.max_threads)() as i32 }
    }

    pub fn f32_packed_floats(&self, n: usize, k: usize) -> usize {
        let v = unsafe { (self.f32_packed_floats)(n as i64, k as i64) };
        assert!(v >= 0, "f32_packed_floats returned negative: {v}");
        v as usize
    }

    pub fn f32_pack(&self, w: &[f32], n: usize, k: usize, out: &mut [f32]) {
        let w_req = n.checked_mul(k).expect("f32_pack: n * k overflow");
        let out_req = self.f32_packed_floats(n, k);
        assert!(w.len() >= w_req, "f32_pack: w.len()={} < {w_req}", w.len());
        assert!(out.len() >= out_req, "f32_pack: out.len()={} < {out_req}", out.len());
        unsafe {
            (self.f32_pack)(w.as_ptr(), n as i64, k as i64, out.as_mut_ptr());
        }
    }

    pub fn f32_pack_mt(&self, w: &[f32], n: usize, k: usize, out: &mut [f32], threads: i32) {
        let w_req = n.checked_mul(k).expect("f32_pack_mt: n * k overflow");
        let out_req = self.f32_packed_floats(n, k);
        assert!(w.len() >= w_req, "f32_pack_mt: w.len()={} < {w_req}", w.len());
        assert!(out.len() >= out_req, "f32_pack_mt: out.len()={} < {out_req}", out.len());
        unsafe {
            (self.f32_pack_mt)(
                w.as_ptr(),
                n as i64,
                k as i64,
                out.as_mut_ptr(),
                threads as c_int,
            );
        }
    }

    /// Packs the transpose of `w[k, n]` as an `N x K` panel-packed matrix without a transposed copy.
    pub fn f32_pack_t(&self, w: &[f32], k: usize, n: usize, out: &mut [f32], threads: i32) {
        let w_req = k.checked_mul(n).expect("f32_pack_t: k * n overflow");
        let out_req = self.f32_packed_floats(n, k);
        assert!(w.len() >= w_req, "f32_pack_t: w.len()={} < {w_req}", w.len());
        assert!(out.len() >= out_req, "f32_pack_t: out.len()={} < {out_req}", out.len());
        unsafe {
            (self.f32_pack_t)(
                w.as_ptr(),
                k as i64,
                n as i64,
                out.as_mut_ptr(),
                threads as c_int,
            );
        }
    }

    /// `dst[cols, rows] = src[rows, cols]`.
    pub fn f32_transpose(
        &self,
        src: &[f32],
        rows: usize,
        cols: usize,
        dst: &mut [f32],
        threads: i32,
    ) {
        let req = rows.checked_mul(cols).expect("f32_transpose: rows * cols overflow");
        assert!(src.len() >= req, "f32_transpose: src.len()={} < {req}", src.len());
        assert!(dst.len() >= req, "f32_transpose: dst.len()={} < {req}", dst.len());
        unsafe {
            (self.f32_transpose)(
                src.as_ptr(),
                rows as i64,
                cols as i64,
                dst.as_mut_ptr(),
                threads as c_int,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn f32_gemm(
        &self,
        x: &[f32],
        m: usize,
        wp: &[f32],
        n: usize,
        k: usize,
        y: &mut [f32],
        threads: i32,
    ) -> Result<(), i32> {
        let x_req = m.checked_mul(k).expect("f32_gemm: m * k overflow");
        let wp_req = self.f32_packed_floats(n, k);
        let y_req = m.checked_mul(n).expect("f32_gemm: m * n overflow");
        assert!(x.len() >= x_req, "f32_gemm: x.len()={} < {x_req}", x.len());
        assert!(wp.len() >= wp_req, "f32_gemm: wp.len()={} < {wp_req}", wp.len());
        assert!(y.len() >= y_req, "f32_gemm: y.len()={} < {y_req}", y.len());
        let rc = unsafe {
            (self.f32_gemm)(
                x.as_ptr(),
                m as i64,
                wp.as_ptr(),
                n as i64,
                k as i64,
                y.as_mut_ptr(),
                threads as c_int,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc as i32)
        }
    }

    pub fn f32_gemv(
        &self,
        x: &[f32],
        wp: &[f32],
        n: usize,
        k: usize,
        y: &mut [f32],
        threads: i32,
    ) -> Result<(), i32> {
        let wp_req = self.f32_packed_floats(n, k);
        assert!(x.len() >= k, "f32_gemv: x.len()={} < {k}", x.len());
        assert!(wp.len() >= wp_req, "f32_gemv: wp.len()={} < {wp_req}", wp.len());
        assert!(y.len() >= n, "f32_gemv: y.len()={} < {n}", y.len());
        let rc = unsafe {
            (self.f32_gemv)(
                x.as_ptr(),
                wp.as_ptr(),
                n as i64,
                k as i64,
                y.as_mut_ptr(),
                threads as c_int,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc as i32)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn t2_gemm(
        &self,
        x: &[f32],
        m: usize,
        wp: &[u8],
        ws: &[u16],
        n: usize,
        k: usize,
        y: &mut [f32],
        threads: i32,
    ) -> Result<(), i32> {
        let nb = k.div_ceil(128);
        let x_req = m.checked_mul(k).expect("t2_gemm: m * k overflow");
        let wp_req = n
            .checked_mul(nb)
            .and_then(|v| v.checked_mul(32))
            .expect("t2_gemm: n * nb * 32 overflow");
        let ws_req = n.checked_mul(nb).expect("t2_gemm: n * nb overflow");
        let y_req = m.checked_mul(n).expect("t2_gemm: m * n overflow");
        assert!(x.len() >= x_req, "t2_gemm: x.len()={} < {x_req}", x.len());
        assert!(wp.len() >= wp_req, "t2_gemm: wp.len()={} < {wp_req}", wp.len());
        assert!(ws.len() >= ws_req, "t2_gemm: ws.len()={} < {ws_req}", ws.len());
        assert!(y.len() >= y_req, "t2_gemm: y.len()={} < {y_req}", y.len());
        let rc = unsafe {
            (self.t2_gemm)(
                x.as_ptr(),
                m as i64,
                wp.as_ptr(),
                ws.as_ptr(),
                n as i64,
                k as i64,
                y.as_mut_ptr(),
                threads as c_int,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc as i32)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn t2_gemv(
        &self,
        x: &[f32],
        wp: &[u8],
        ws: &[u16],
        n: usize,
        k: usize,
        y: &mut [f32],
        threads: i32,
    ) -> Result<(), i32> {
        let nb = k.div_ceil(128);
        let wp_req = n
            .checked_mul(nb)
            .and_then(|v| v.checked_mul(32))
            .expect("t2_gemv: n * nb * 32 overflow");
        let ws_req = n.checked_mul(nb).expect("t2_gemv: n * nb overflow");
        assert!(x.len() >= k, "t2_gemv: x.len()={} < {k}", x.len());
        assert!(wp.len() >= wp_req, "t2_gemv: wp.len()={} < {wp_req}", wp.len());
        assert!(ws.len() >= ws_req, "t2_gemv: ws.len()={} < {ws_req}", ws.len());
        assert!(y.len() >= n, "t2_gemv: y.len()={} < {n}", y.len());
        let rc = unsafe {
            (self.t2_gemv)(
                x.as_ptr(),
                wp.as_ptr(),
                ws.as_ptr(),
                n as i64,
                k as i64,
                y.as_mut_ptr(),
                threads as c_int,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc as i32)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_gemm(
        &self,
        x: &[f32],
        m: usize,
        wq: &[i8],
        ws: &[u16],
        n: usize,
        k: usize,
        y: &mut [f32],
        threads: i32,
    ) -> Result<(), i32> {
        let nb = k.div_ceil(32);
        let x_req = m.checked_mul(k).expect("q8_gemm: m * k overflow");
        let wq_req = n
            .checked_mul(nb)
            .and_then(|v| v.checked_mul(32))
            .expect("q8_gemm: n * nb * 32 overflow");
        let ws_req = n.checked_mul(nb).expect("q8_gemm: n * nb overflow");
        let y_req = m.checked_mul(n).expect("q8_gemm: m * n overflow");
        assert!(x.len() >= x_req, "q8_gemm: x.len()={} < {x_req}", x.len());
        assert!(wq.len() >= wq_req, "q8_gemm: wq.len()={} < {wq_req}", wq.len());
        assert!(ws.len() >= ws_req, "q8_gemm: ws.len()={} < {ws_req}", ws.len());
        assert!(y.len() >= y_req, "q8_gemm: y.len()={} < {y_req}", y.len());
        let rc = unsafe {
            (self.q8_gemm)(
                x.as_ptr(),
                m as i64,
                wq.as_ptr(),
                ws.as_ptr(),
                n as i64,
                k as i64,
                y.as_mut_ptr(),
                threads as c_int,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc as i32)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_gemv(
        &self,
        x: &[f32],
        wq: &[i8],
        ws: &[u16],
        n: usize,
        k: usize,
        y: &mut [f32],
        threads: i32,
    ) -> Result<(), i32> {
        let nb = k.div_ceil(32);
        let wq_req = n
            .checked_mul(nb)
            .and_then(|v| v.checked_mul(32))
            .expect("q8_gemv: n * nb * 32 overflow");
        let ws_req = n.checked_mul(nb).expect("q8_gemv: n * nb overflow");
        assert!(x.len() >= k, "q8_gemv: x.len()={} < {k}", x.len());
        assert!(wq.len() >= wq_req, "q8_gemv: wq.len()={} < {wq_req}", wq.len());
        assert!(ws.len() >= ws_req, "q8_gemv: ws.len()={} < {ws_req}", ws.len());
        assert!(y.len() >= n, "q8_gemv: y.len()={} < {n}", y.len());
        let rc = unsafe {
            (self.q8_gemv)(
                x.as_ptr(),
                wq.as_ptr(),
                ws.as_ptr(),
                n as i64,
                k as i64,
                y.as_mut_ptr(),
                threads as c_int,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc as i32)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_gemm_deq(
        &self,
        x: &[f32],
        m: usize,
        wq: &[i8],
        ws: &[u16],
        n: usize,
        k: usize,
        y: &mut [f32],
        threads: i32,
    ) -> Result<(), i32> {
        let nb = k.div_ceil(32);
        let x_req = m.checked_mul(k).expect("q8_gemm_deq: m * k overflow");
        let wq_req = n
            .checked_mul(nb)
            .and_then(|v| v.checked_mul(32))
            .expect("q8_gemm_deq: n * nb * 32 overflow");
        let ws_req = n.checked_mul(nb).expect("q8_gemm_deq: n * nb overflow");
        let y_req = m.checked_mul(n).expect("q8_gemm_deq: m * n overflow");
        assert!(x.len() >= x_req, "q8_gemm_deq: x.len()={} < {x_req}", x.len());
        assert!(wq.len() >= wq_req, "q8_gemm_deq: wq.len()={} < {wq_req}", wq.len());
        assert!(ws.len() >= ws_req, "q8_gemm_deq: ws.len()={} < {ws_req}", ws.len());
        assert!(y.len() >= y_req, "q8_gemm_deq: y.len()={} < {y_req}", y.len());
        let rc = unsafe {
            (self.q8_gemm_deq)(
                x.as_ptr(),
                m as i64,
                wq.as_ptr(),
                ws.as_ptr(),
                n as i64,
                k as i64,
                y.as_mut_ptr(),
                threads as c_int,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc as i32)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_path_returns_none() {
        assert!(LittleGemm::load_from_path("nonexistent_little_gemm_xyz.dll").is_none());
    }

    #[test]
    fn loads_and_runs_kernels() {
        let Some(gemm) = LittleGemm::global() else {
            eprintln!("[ocr-ffi] little_gemm library not found; skipping kernel test");
            return;
        };
        assert_eq!(gemm.abi_version(), EXPECTED_ABI_VERSION);
        assert!(gemm.max_threads() >= 1);

        // Simple Q8 GEMV test: n=2, k=32, all weights = 1, scale = 1.0 (fp16 0x3c00)
        let x = vec![1.0f32; 32];
        let wq = vec![1i8; 2 * 32];
        let ws = vec![0x3c00u16; 2];
        let mut y = vec![0.0f32; 2];
        gemm.q8_gemv(&x, &wq, &ws, 2, 32, &mut y, 1).unwrap();
        assert!((y[0] - 32.0).abs() < 1e-3, "y[0]={}", y[0]);
        assert!((y[1] - 32.0).abs() < 1e-3, "y[1]={}", y[1]);

        // Simple Q8 GEMM test: m=2, n=2, k=32
        let x2 = vec![1.0f32; 2 * 32];
        let mut y2 = vec![0.0f32; 4];
        gemm.q8_gemm(&x2, 2, &wq, &ws, 2, 32, &mut y2, 1).unwrap();
        for &v in &y2 {
            assert!((v - 32.0).abs() < 1e-3, "v={v}");
        }

        // Simple T2 GEMM test: m=1, n=2, k=128, all codes = 2 (weight = +1), scale = 1.0
        let xt = vec![1.0f32; 128];
        let wp = vec![0xAAu8; 2 * 32]; // 0b10_10_10_10 -> all +1
        let wst = vec![0x3c00u16; 2];
        let mut yt = vec![0.0f32; 2];
        gemm.t2_gemm(&xt, 1, &wp, &wst, 2, 128, &mut yt, 1).unwrap();
        assert!((yt[0] - 128.0).abs() < 1e-2, "yt[0]={}", yt[0]);
        assert!((yt[1] - 128.0).abs() < 1e-2, "yt[1]={}", yt[1]);

        // Simple F32 pack + GEMM test: m=2, n=3, k=4
        let xf = vec![1.0f32, 2.0, 3.0, 4.0, 0.5, -1.0, 2.0, 1.0];
        let wf = vec![
            1.0f32, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            1.0, 1.0, 1.0, 1.0,
        ];
        let mut wpf = vec![0.0f32; gemm.f32_packed_floats(3, 4)];
        gemm.f32_pack_mt(&wf, 3, 4, &mut wpf, 1);
        let mut yf = vec![0.0f32; 6];
        gemm.f32_gemm(&xf, 2, &wpf, 3, 4, &mut yf, 1).unwrap();
        assert!((yf[0] - 1.0).abs() < 1e-4);
        assert!((yf[1] - 2.0).abs() < 1e-4);
        assert!((yf[2] - 10.0).abs() < 1e-4);
        assert!((yf[3] - 0.5).abs() < 1e-4);
        assert!((yf[4] - (-1.0)).abs() < 1e-4);
        assert!((yf[5] - 2.5).abs() < 1e-4);
    }

    #[test]
    fn vkhost_graceful_probe() {
        // Must not panic whether liblittle_vk.dll / Vulkan GPU is present or not.
        if let Some(vk) = VkHost::global() {
            if let Some(ctx) = vk.create_context(-1, 0, 1) {
                if let Ok(info) = ctx.info() {
                    assert!(!info.device_name().is_empty());
                }
            }
        }
    }
}

/* ---- Optional Vulkan compute host (little-infer/vulkan/vkhost.h) -------- */

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkhInfo {
    pub name: [c_char; 256],
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_shared_mem: u32,
    pub max_wg_invocations: u32,
    pub min_storage_offset_align: u32,
    pub timestamp_valid_bits: u32,
    pub queue_family: u32,
    pub queue_family_count: u32,
    pub has_int_dot: u32,
    pub dot4_accelerated: u32,
    pub has_fp16: u32,
    pub has_int8: u32,
    pub has_coopmat: u32,
    pub coopmat_count: u32,
    pub shader_engines: u32,
    pub shader_arrays_per_engine: u32,
    pub cu_per_array: u32,
    pub simd_per_cu: u32,
    pub wave_per_simd: u32,
    pub active_cu: u32,
    pub heap_device_local: u64,
    pub heap_host: u64,
    pub max_alloc: u64,
    pub timestamp_period_ns: f64,
}

impl Default for VkhInfo {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

impl VkhInfo {
    pub fn device_name(&self) -> String {
        unsafe { CStr::from_ptr(self.name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

type VkhLastErrorFn = unsafe extern "C" fn() -> *const c_char;
type VkhCreateFn = unsafe extern "C" fn(c_int, c_int, c_int) -> *mut c_void;
type VkhDestroyFn = unsafe extern "C" fn(*mut c_void);
type VkhGetInfoFn = unsafe extern "C" fn(*mut c_void, *mut VkhInfo) -> c_int;

pub struct VkHost {
    _lib: Library,
    path: PathBuf,
    last_error: VkhLastErrorFn,
    create: VkhCreateFn,
    destroy: VkhDestroyFn,
    get_info: VkhGetInfoFn,
}

unsafe impl Send for VkHost {}
unsafe impl Sync for VkHost {}

fn vk_lib_filenames() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["liblittle_vk.dll", "vkhost.dll"]
    }
    #[cfg(target_os = "macos")]
    {
        &["liblittle_vk.dylib", "libvkhost.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        &["liblittle_vk.so", "libvkhost.so"]
    }
}

fn vk_candidate_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let names = vk_lib_filenames();

    if let Ok(env_path) = std::env::var("LITTLE_VK_PATH") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_dir() {
                for name in names {
                    paths.push(p.join(name));
                }
            } else {
                paths.push(p);
            }
            return paths;
        }
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|p| p.to_path_buf()));

    for name in names {
        let rel_suffixes = [
            format!("../../../little-infer/vulkan/build/{name}"),
            format!("../../../../little-infer/vulkan/build/{name}"),
            format!("../../little-infer/vulkan/build/{name}"),
            format!("../little-infer/vulkan/build/{name}"),
            format!("little-infer/vulkan/build/{name}"),
        ];
        for rel in &rel_suffixes {
            paths.push(manifest_dir.join(rel));
        }
        if let Some(ref d) = cwd {
            for rel in &rel_suffixes {
                paths.push(d.join(rel));
            }
        }
        if let Some(ref d) = exe_dir {
            paths.push(d.join(name));
            for rel in &rel_suffixes {
                paths.push(d.join(rel));
            }
        }
        paths.push(PathBuf::from(name));
    }
    paths
}

impl VkHost {
    pub fn load_from_path(path: impl AsRef<Path>) -> Option<Self> {
        let path = path.as_ref();
        unsafe {
            let lib = Library::new(path).ok()?;
            let last_error: VkhLastErrorFn = *lib.get(b"vkh_last_error\0").ok()?;
            let create: VkhCreateFn = *lib.get(b"vkh_create\0").ok()?;
            let destroy: VkhDestroyFn = *lib.get(b"vkh_destroy\0").ok()?;
            let get_info: VkhGetInfoFn = *lib.get(b"vkh_get_info\0").ok()?;
            Some(Self {
                _lib: lib,
                path: path.to_path_buf(),
                last_error,
                create,
                destroy,
                get_info,
            })
        }
    }

    pub fn load() -> Option<Self> {
        for candidate in vk_candidate_paths() {
            if let Some(vk) = Self::load_from_path(&candidate) {
                return Some(vk);
            }
        }
        None
    }

    pub fn global() -> Option<&'static Self> {
        static INSTANCE: OnceLock<Option<VkHost>> = OnceLock::new();
        INSTANCE.get_or_init(Self::load).as_ref()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn last_error(&self) -> String {
        let ptr = unsafe { (self.last_error)() };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    pub fn create_context(
        &'static self,
        device_index: i32,
        queue_mode: i32,
        layers_off: i32,
    ) -> Option<VkContext> {
        let ptr = unsafe {
            (self.create)(
                device_index as c_int,
                queue_mode as c_int,
                layers_off as c_int,
            )
        };
        if ptr.is_null() {
            None
        } else {
            Some(VkContext { host: self, ptr })
        }
    }
}

pub struct VkContext {
    host: &'static VkHost,
    ptr: *mut c_void,
}

unsafe impl Send for VkContext {}

impl VkContext {
    pub fn info(&self) -> Result<VkhInfo, i32> {
        let mut info = VkhInfo::default();
        let rc = unsafe { (self.host.get_info)(self.ptr, &mut info as *mut VkhInfo) };
        if rc == 0 {
            Ok(info)
        } else {
            Err(rc as i32)
        }
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.host.destroy)(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
