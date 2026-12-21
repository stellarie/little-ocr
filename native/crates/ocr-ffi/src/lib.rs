use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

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

    #[test]
    fn vkgemm_matches_cpu_reference() {
        let Some(vk) = VkGemm::global() else {
            eprintln!("[ocr-ffi] VkGemm unavailable; skipping GPU GEMM parity test");
            return;
        };
        eprintln!(
            "[ocr-ffi] VkGemm active on: {} (VRAM={} MB)",
            vk.device_info().device_name(),
            vk.device_info().heap_device_local / (1024 * 1024)
        );
        let (m, n, k) = (20, 28, 32);
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 17) % 23) as f32 * 0.1 - 1.0).collect();
        let b_nt: Vec<f32> = (0..n * k).map(|i| ((i * 13) % 19) as f32 * 0.1 - 0.9).collect();
        let mut out_nt = vec![0.0f32; m * n];
        vk.matmul_nt(&a, &b_nt, &mut out_nt, m, n, k).unwrap();
        for i in 0..m {
            for j in 0..n {
                let mut ref_v = 0.0f32;
                for p in 0..k {
                    ref_v += a[i * k + p] * b_nt[j * k + p];
                }
                assert!(
                    (out_nt[i * n + j] - ref_v).abs() < 1e-3,
                    "nt mismatch ({i},{j}): got {} vs {ref_v}",
                    out_nt[i * n + j]
                );
            }
        }

        let b_nn: Vec<f32> = (0..k * n).map(|i| ((i * 11) % 17) as f32 * 0.1 - 0.8).collect();
        let mut out_nn = vec![0.0f32; m * n];
        vk.matmul_nn(&a, &b_nn, &mut out_nn, m, n, k).unwrap();
        for i in 0..m {
            for j in 0..n {
                let mut ref_v = 0.0f32;
                for p in 0..k {
                    ref_v += a[i * k + p] * b_nn[p * n + j];
                }
                assert!(
                    (out_nn[i * n + j] - ref_v).abs() < 1e-3,
                    "nn mismatch ({i},{j}): got {} vs {ref_v}",
                    out_nn[i * n + j]
                );
            }
        }

        let a_tn: Vec<f32> = (0..k * m).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
        let mut out_tn = vec![0.0f32; m * n];
        vk.matmul_tn(&a_tn, &b_nn, &mut out_tn, m, n, k).unwrap();
        for i in 0..m {
            for j in 0..n {
                let mut ref_v = 0.0f32;
                for p in 0..k {
                    ref_v += a_tn[p * m + i] * b_nn[p * n + j];
                }
                assert!(
                    (out_tn[i * n + j] - ref_v).abs() < 1e-3,
                    "tn mismatch ({i},{j}): got {} vs {ref_v}",
                    out_tn[i * n + j]
                );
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
type VkhBufCreateFn = unsafe extern "C" fn(*mut c_void, u64, c_int) -> *mut c_void;
type VkhBufDestroyFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
type VkhBufMapFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type VkhPipeCreateFn =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, c_int, c_int) -> *mut c_void;
type VkhPipeDestroyFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
type VkhCmdCreateFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type VkhCmdDestroyFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
type VkhCmdBeginFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type VkhCmdDispatchFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const *mut c_void,
    *const u64,
    *const c_void,
    u32,
    u32,
    u32,
) -> c_int;
type VkhCmdEndFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type VkhCmdSubmitFn = unsafe extern "C" fn(*mut c_void, *mut c_void, c_int) -> c_int;

pub struct VkHost {
    _lib: Library,
    path: PathBuf,
    last_error: VkhLastErrorFn,
    create: VkhCreateFn,
    destroy: VkhDestroyFn,
    get_info: VkhGetInfoFn,
    buf_create: VkhBufCreateFn,
    buf_destroy: VkhBufDestroyFn,
    buf_map: VkhBufMapFn,
    pipe_create: VkhPipeCreateFn,
    pipe_destroy: VkhPipeDestroyFn,
    cmd_create: VkhCmdCreateFn,
    cmd_destroy: VkhCmdDestroyFn,
    cmd_begin: VkhCmdBeginFn,
    cmd_dispatch: VkhCmdDispatchFn,
    cmd_end: VkhCmdEndFn,
    cmd_submit: VkhCmdSubmitFn,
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
            let buf_create: VkhBufCreateFn = *lib.get(b"vkh_buf_create\0").ok()?;
            let buf_destroy: VkhBufDestroyFn = *lib.get(b"vkh_buf_destroy\0").ok()?;
            let buf_map: VkhBufMapFn = *lib.get(b"vkh_buf_map\0").ok()?;
            let pipe_create: VkhPipeCreateFn = *lib.get(b"vkh_pipe_create\0").ok()?;
            let pipe_destroy: VkhPipeDestroyFn = *lib.get(b"vkh_pipe_destroy\0").ok()?;
            let cmd_create: VkhCmdCreateFn = *lib.get(b"vkh_cmd_create\0").ok()?;
            let cmd_destroy: VkhCmdDestroyFn = *lib.get(b"vkh_cmd_destroy\0").ok()?;
            let cmd_begin: VkhCmdBeginFn = *lib.get(b"vkh_cmd_begin\0").ok()?;
            let cmd_dispatch: VkhCmdDispatchFn = *lib.get(b"vkh_cmd_dispatch\0").ok()?;
            let cmd_end: VkhCmdEndFn = *lib.get(b"vkh_cmd_end\0").ok()?;
            let cmd_submit: VkhCmdSubmitFn = *lib.get(b"vkh_cmd_submit\0").ok()?;
            Some(Self {
                _lib: lib,
                path: path.to_path_buf(),
                last_error,
                create,
                destroy,
                get_info,
                buf_create,
                buf_destroy,
                buf_map,
                pipe_create,
                pipe_destroy,
                cmd_create,
                cmd_destroy,
                cmd_begin,
                cmd_dispatch,
                cmd_end,
                cmd_submit,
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

/* ---- Persistent Vulkan FP32 GEMM runner (gemm_fp / gemm_bw shaders) ---- */

struct VkHostBuf {
    ptr: *mut c_void,
    mapped: *mut f32,
    cap_bytes: u64,
}

impl VkHostBuf {
    fn empty() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            mapped: std::ptr::null_mut(),
            cap_bytes: 0,
        }
    }

    fn ensure(&mut self, host: &VkHost, ctx: *mut c_void, need_bytes: u64) -> Result<(), i32> {
        let need = need_bytes.max(256);
        if self.cap_bytes >= need && !self.ptr.is_null() {
            return Ok(());
        }
        self.destroy(host, ctx);
        let alloc = need.next_power_of_two().max(65_536);
        let ptr = unsafe { (host.buf_create)(ctx, alloc, 1) };
        if ptr.is_null() {
            return Err(-1);
        }
        let mapped = unsafe { (host.buf_map)(ptr) } as *mut f32;
        if mapped.is_null() {
            unsafe { (host.buf_destroy)(ctx, ptr) };
            return Err(-2);
        }
        self.ptr = ptr;
        self.mapped = mapped;
        self.cap_bytes = alloc;
        Ok(())
    }

    fn destroy(&mut self, host: &VkHost, ctx: *mut c_void) {
        if !self.ptr.is_null() {
            unsafe { (host.buf_destroy)(ctx, self.ptr) };
            self.ptr = std::ptr::null_mut();
            self.mapped = std::ptr::null_mut();
            self.cap_bytes = 0;
        }
    }
}

struct VkGemmState {
    host: &'static VkHost,
    ctx: *mut c_void,
    pipe_nt: *mut c_void,
    pipe_nn: *mut c_void,
    pipe_tn: *mut c_void,
    cmd: *mut c_void,
    buf0: VkHostBuf,
    buf1: VkHostBuf,
    buf2: VkHostBuf,
    buf3: VkHostBuf,
    cached_bufs: Vec<VkHostBuf>,
}

unsafe impl Send for VkGemmState {}

impl Drop for VkGemmState {
    fn drop(&mut self) {
        self.buf0.destroy(self.host, self.ctx);
        self.buf1.destroy(self.host, self.ctx);
        self.buf2.destroy(self.host, self.ctx);
        self.buf3.destroy(self.host, self.ctx);
        for b in &mut self.cached_bufs {
            b.destroy(self.host, self.ctx);
        }
        if !self.cmd.is_null() {
            unsafe { (self.host.cmd_destroy)(self.ctx, self.cmd) };
        }
        if !self.pipe_nt.is_null() {
            unsafe { (self.host.pipe_destroy)(self.ctx, self.pipe_nt) };
        }
        if !self.pipe_nn.is_null() {
            unsafe { (self.host.pipe_destroy)(self.ctx, self.pipe_nn) };
        }
        if !self.pipe_tn.is_null() {
            unsafe { (self.host.pipe_destroy)(self.ctx, self.pipe_tn) };
        }
        if !self.ctx.is_null() {
            unsafe { (self.host.destroy)(self.ctx) };
        }
    }
}

#[repr(C)]
struct GemmPush {
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    p7: u32,
}

pub struct VkGemm {
    info: VkhInfo,
    state: Mutex<VkGemmState>,
}

unsafe impl Send for VkGemm {}
unsafe impl Sync for VkGemm {}

fn load_spv_pipe(host: &VkHost, ctx: *mut c_void, spv_path: &Path) -> Option<*mut c_void> {
    let bytes = std::fs::read(spv_path).ok()?;
    if bytes.is_empty() {
        return None;
    }
    let ptr = unsafe {
        (host.pipe_create)(
            ctx,
            bytes.as_ptr() as *const c_void,
            bytes.len(),
            3,
            std::mem::size_of::<GemmPush>() as c_int,
            0,
        )
    };
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

impl VkGemm {
    fn init() -> Option<Self> {
        let host = VkHost::global()?;
        let shader_dir = host.path().parent()?.join("shaders");
        let nt_path = shader_dir.join("gemm_f32_b64x64_t8.spv");
        let nn_path = shader_dir.join("gemm_bw_dx_b64x64_t8.spv");
        let tn_path = shader_dir.join("gemm_bw_dw_b64x64_t8.spv");
        if !nt_path.exists() || !nn_path.exists() || !tn_path.exists() {
            return None;
        }
        let ctx = unsafe { (host.create)(-1, 0, 1) };
        if ctx.is_null() {
            return None;
        }
        let mut info = VkhInfo::default();
        if unsafe { (host.get_info)(ctx, &mut info as *mut VkhInfo) } != 0 {
            unsafe { (host.destroy)(ctx) };
            return None;
        }
        let pipe_nt = match load_spv_pipe(host, ctx, &nt_path) {
            Some(p) => p,
            None => {
                unsafe { (host.destroy)(ctx) };
                return None;
            }
        };
        let pipe_nn = match load_spv_pipe(host, ctx, &nn_path) {
            Some(p) => p,
            None => {
                unsafe {
                    (host.pipe_destroy)(ctx, pipe_nt);
                    (host.destroy)(ctx);
                }
                return None;
            }
        };
        let pipe_tn = match load_spv_pipe(host, ctx, &tn_path) {
            Some(p) => p,
            None => {
                unsafe {
                    (host.pipe_destroy)(ctx, pipe_nn);
                    (host.pipe_destroy)(ctx, pipe_nt);
                    (host.destroy)(ctx);
                }
                return None;
            }
        };
        let cmd = unsafe { (host.cmd_create)(ctx) };
        if cmd.is_null() {
            unsafe {
                (host.pipe_destroy)(ctx, pipe_tn);
                (host.pipe_destroy)(ctx, pipe_nn);
                (host.pipe_destroy)(ctx, pipe_nt);
                (host.destroy)(ctx);
            }
            return None;
        }
        Some(Self {
            info,
            state: Mutex::new(VkGemmState {
                host,
                ctx,
                pipe_nt,
                pipe_nn,
                pipe_tn,
                cmd,
                buf0: VkHostBuf::empty(),
                buf1: VkHostBuf::empty(),
                buf2: VkHostBuf::empty(),
                buf3: VkHostBuf::empty(),
                cached_bufs: Vec::new(),
            }),
        })
    }

    pub fn global() -> Option<&'static Self> {
        static INSTANCE: OnceLock<Option<VkGemm>> = OnceLock::new();
        INSTANCE.get_or_init(Self::init).as_ref()
    }

    pub fn device_info(&self) -> &VkhInfo {
        &self.info
    }

    fn run_dispatch(
        st: &mut VkGemmState,
        pipe: *mut c_void,
        in0: &[f32],
        in1: &[f32],
        out: &mut [f32],
        push: &GemmPush,
        gx: u32,
        gy: u32,
    ) -> Result<(), i32> {
        let b0_bytes = (in0.len() * 4) as u64;
        let b1_bytes = (in1.len() * 4) as u64;
        let b2_bytes = (out.len() * 4) as u64;
        st.buf0.ensure(st.host, st.ctx, b0_bytes)?;
        st.buf1.ensure(st.host, st.ctx, b1_bytes)?;
        st.buf2.ensure(st.host, st.ctx, b2_bytes)?;

        unsafe {
            std::ptr::copy_nonoverlapping(in0.as_ptr(), st.buf0.mapped, in0.len());
            std::ptr::copy_nonoverlapping(in1.as_ptr(), st.buf1.mapped, in1.len());
            let rc = (st.host.cmd_begin)(st.cmd, 0);
            if rc != 0 {
                return Err(rc);
            }
            let bufs = [st.buf0.ptr, st.buf1.ptr, st.buf2.ptr];
            let rc = (st.host.cmd_dispatch)(
                st.cmd,
                pipe,
                bufs.as_ptr(),
                std::ptr::null(),
                push as *const GemmPush as *const c_void,
                gx,
                gy,
                1,
            );
            if rc != 0 {
                return Err(rc);
            }
            let rc = (st.host.cmd_end)(st.cmd);
            if rc != 0 {
                return Err(rc);
            }
            let rc = (st.host.cmd_submit)(st.ctx, st.cmd, 1);
            if rc != 0 {
                return Err(rc);
            }
            std::ptr::copy_nonoverlapping(st.buf2.mapped, out.as_mut_ptr(), out.len());
        }
        Ok(())
    }

    /// `C[m, n] = A[m, k] @ B[n, k]^T`. Requires `k % 4 == 0`.
    pub fn matmul_nt(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), i32> {
        if m == 0 || n == 0 || k == 0 || k % 4 != 0 {
            return Err(-10);
        }
        let push = GemmPush {
            p0: n as u32,
            p1: m as u32,
            p2: k.div_ceil(16) as u32,
            p3: (k / 4) as u32,
            p4: (k / 4) as u32,
            p5: n as u32,
            p6: 0,
            p7: 0,
        };
        let gx = n.div_ceil(64) as u32;
        let gy = m.div_ceil(64) as u32;
        let mut st = self.state.lock().map_err(|_| -11)?;
        let pipe = st.pipe_nt;
        Self::run_dispatch(&mut st, pipe, b, a, out, &push, gx, gy)
    }

    /// `C[m, n] = A[m, k] @ B[k, n]`. Requires `k % 4 == 0 && n % 4 == 0`.
    pub fn matmul_nn(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), i32> {
        if m == 0 || n == 0 || k == 0 || k % 4 != 0 || n % 4 != 0 {
            return Err(-10);
        }
        let push = GemmPush {
            p0: m as u32,
            p1: n as u32,
            p2: k as u32,
            p3: k.div_ceil(16) as u32,
            p4: (k / 4) as u32,
            p5: (n / 4) as u32,
            p6: n as u32,
            p7: 0,
        };
        let gx = n.div_ceil(64) as u32;
        let gy = m.div_ceil(64) as u32;
        let mut st = self.state.lock().map_err(|_| -11)?;
        let pipe = st.pipe_nn;
        Self::run_dispatch(&mut st, pipe, a, b, out, &push, gx, gy)
    }

    /// `C[m, n] = A[k, m]^T @ B[k, n]`. Requires `m % 4 == 0 && n % 4 == 0`.
    pub fn matmul_tn(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), i32> {
        if m == 0 || n == 0 || k == 0 || m % 4 != 0 || n % 4 != 0 {
            return Err(-10);
        }
        let push = GemmPush {
            p0: m as u32,
            p1: n as u32,
            p2: k as u32,
            p3: k.div_ceil(16) as u32,
            p4: (m / 4) as u32,
            p5: (n / 4) as u32,
            p6: n as u32,
            p7: 0,
        };
        let gx = n.div_ceil(64) as u32;
        let gy = m.div_ceil(64) as u32;
        let mut st = self.state.lock().map_err(|_| -11)?;
        let pipe = st.pipe_tn;
        Self::run_dispatch(&mut st, pipe, a, b, out, &push, gx, gy)
    }

    /// Upload a weight matrix into a persistent mapped Vulkan buffer slot.
    /// Pass `Some(slot)` to overwrite an existing slot in place without reallocating.
    pub fn upload_cached(&self, slot: Option<usize>, data: &[f32]) -> Result<usize, i32> {
        let bytes = (data.len() * 4) as u64;
        let mut st = self.state.lock().map_err(|_| -11)?;
        let host = st.host;
        let ctx = st.ctx;
        let id = match slot {
            Some(id) if id < st.cached_bufs.len() => id,
            _ => {
                st.cached_bufs.push(VkHostBuf::empty());
                st.cached_bufs.len() - 1
            }
        };
        st.cached_bufs[id].ensure(host, ctx, bytes)?;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), st.cached_bufs[id].mapped, data.len());
        }
        Ok(id)
    }

    /// `C[m, n] = A[m, k] @ B_cached[n, k]^T`. Requires `k % 4 == 0`.
    pub fn matmul_nt_cached_b(
        &self,
        a: &[f32],
        b_slot: usize,
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), i32> {
        if m == 0 || n == 0 || k == 0 || k % 4 != 0 {
            return Err(-10);
        }
        let push = GemmPush {
            p0: n as u32,
            p1: m as u32,
            p2: k.div_ceil(16) as u32,
            p3: (k / 4) as u32,
            p4: (k / 4) as u32,
            p5: n as u32,
            p6: 0,
            p7: 0,
        };
        let gx = n.div_ceil(64) as u32;
        let gy = m.div_ceil(64) as u32;
        let mut st = self.state.lock().map_err(|_| -11)?;
        if b_slot >= st.cached_bufs.len() || st.cached_bufs[b_slot].ptr.is_null() {
            return Err(-12);
        }
        let host = st.host;
        let ctx = st.ctx;
        st.buf1.ensure(host, ctx, (a.len() * 4) as u64)?;
        st.buf2.ensure(host, ctx, (out.len() * 4) as u64)?;
        let b_ptr = st.cached_bufs[b_slot].ptr;
        unsafe {
            std::ptr::copy_nonoverlapping(a.as_ptr(), st.buf1.mapped, a.len());
            let rc = (host.cmd_begin)(st.cmd, 0);
            if rc != 0 {
                return Err(rc);
            }
            let bufs = [b_ptr, st.buf1.ptr, st.buf2.ptr];
            let rc = (host.cmd_dispatch)(
                st.cmd,
                st.pipe_nt,
                bufs.as_ptr(),
                std::ptr::null(),
                &push as *const GemmPush as *const c_void,
                gx,
                gy,
                1,
            );
            if rc != 0 {
                return Err(rc);
            }
            let rc = (host.cmd_end)(st.cmd);
            if rc != 0 {
                return Err(rc);
            }
            let rc = (host.cmd_submit)(ctx, st.cmd, 1);
            if rc != 0 {
                return Err(rc);
            }
            std::ptr::copy_nonoverlapping(st.buf2.mapped, out.as_mut_ptr(), out.len());
        }
        Ok(())
    }

    /// `C[m, n] = A[m, k] @ B_cached[k, n]`. Requires `k % 4 == 0 && n % 4 == 0`.
    pub fn matmul_nn_cached_b(
        &self,
        a: &[f32],
        b_slot: usize,
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), i32> {
        if m == 0 || n == 0 || k == 0 || k % 4 != 0 || n % 4 != 0 {
            return Err(-10);
        }
        let push = GemmPush {
            p0: m as u32,
            p1: n as u32,
            p2: k as u32,
            p3: k.div_ceil(16) as u32,
            p4: (k / 4) as u32,
            p5: (n / 4) as u32,
            p6: n as u32,
            p7: 0,
        };
        let gx = n.div_ceil(64) as u32;
        let gy = m.div_ceil(64) as u32;
        let mut st = self.state.lock().map_err(|_| -11)?;
        if b_slot >= st.cached_bufs.len() || st.cached_bufs[b_slot].ptr.is_null() {
            return Err(-12);
        }
        let host = st.host;
        let ctx = st.ctx;
        st.buf0.ensure(host, ctx, (a.len() * 4) as u64)?;
        st.buf2.ensure(host, ctx, (out.len() * 4) as u64)?;
        let b_ptr = st.cached_bufs[b_slot].ptr;
        unsafe {
            std::ptr::copy_nonoverlapping(a.as_ptr(), st.buf0.mapped, a.len());
            let rc = (host.cmd_begin)(st.cmd, 0);
            if rc != 0 {
                return Err(rc);
            }
            let bufs = [st.buf0.ptr, b_ptr, st.buf2.ptr];
            let rc = (host.cmd_dispatch)(
                st.cmd,
                st.pipe_nn,
                bufs.as_ptr(),
                std::ptr::null(),
                &push as *const GemmPush as *const c_void,
                gx,
                gy,
                1,
            );
            if rc != 0 {
                return Err(rc);
            }
            let rc = (host.cmd_end)(st.cmd);
            if rc != 0 {
                return Err(rc);
            }
            let rc = (host.cmd_submit)(ctx, st.cmd, 1);
            if rc != 0 {
                return Err(rc);
            }
            std::ptr::copy_nonoverlapping(st.buf2.mapped, out.as_mut_ptr(), out.len());
        }
        Ok(())
    }

    /// Fused linear backward in ONE command buffer submit:
    ///   `dx_out[m, n_in]   = dy[m, n_out] @ W_cached[n_out, n_in]`
    ///   `dw_out[n_out, n_in] = dy[m, n_out]^T @ x[m, n_in]`
    /// Requires `n_out % 4 == 0 && n_in % 4 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_nn_and_tn_cached_b(
        &self,
        dy: &[f32],
        w_slot: usize,
        x: &[f32],
        dx_out: &mut [f32],
        dw_out: &mut [f32],
        m: usize,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), i32> {
        if m == 0 || n_in == 0 || n_out == 0 || n_in % 4 != 0 || n_out % 4 != 0 {
            return Err(-10);
        }
        let push_nn = GemmPush {
            p0: m as u32,
            p1: n_in as u32,
            p2: n_out as u32,
            p3: n_out.div_ceil(16) as u32,
            p4: (n_out / 4) as u32,
            p5: (n_in / 4) as u32,
            p6: n_in as u32,
            p7: 0,
        };
        let push_tn = GemmPush {
            p0: n_out as u32,
            p1: n_in as u32,
            p2: m as u32,
            p3: m.div_ceil(16) as u32,
            p4: (n_out / 4) as u32,
            p5: (n_in / 4) as u32,
            p6: n_in as u32,
            p7: 0,
        };
        let gx_nn = n_in.div_ceil(64) as u32;
        let gy_nn = m.div_ceil(64) as u32;
        let gx_tn = n_in.div_ceil(64) as u32;
        let gy_tn = n_out.div_ceil(64) as u32;

        let mut st = self.state.lock().map_err(|_| -11)?;
        if w_slot >= st.cached_bufs.len() || st.cached_bufs[w_slot].ptr.is_null() {
            return Err(-12);
        }
        let host = st.host;
        let ctx = st.ctx;
        st.buf0.ensure(host, ctx, (dy.len() * 4) as u64)?;
        st.buf1.ensure(host, ctx, (x.len() * 4) as u64)?;
        st.buf2.ensure(host, ctx, (dx_out.len() * 4) as u64)?;
        st.buf3.ensure(host, ctx, (dw_out.len() * 4) as u64)?;
        let w_ptr = st.cached_bufs[w_slot].ptr;

        unsafe {
            std::ptr::copy_nonoverlapping(dy.as_ptr(), st.buf0.mapped, dy.len());
            std::ptr::copy_nonoverlapping(x.as_ptr(), st.buf1.mapped, x.len());
            let rc = (host.cmd_begin)(st.cmd, 0);
            if rc != 0 {
                return Err(rc);
            }
            let bufs_nn = [st.buf0.ptr, w_ptr, st.buf2.ptr];
            let rc = (host.cmd_dispatch)(
                st.cmd,
                st.pipe_nn,
                bufs_nn.as_ptr(),
                std::ptr::null(),
                &push_nn as *const GemmPush as *const c_void,
                gx_nn,
                gy_nn,
                1,
            );
            if rc != 0 {
                return Err(rc);
            }
            let bufs_tn = [st.buf0.ptr, st.buf1.ptr, st.buf3.ptr];
            let rc = (host.cmd_dispatch)(
                st.cmd,
                st.pipe_tn,
                bufs_tn.as_ptr(),
                std::ptr::null(),
                &push_tn as *const GemmPush as *const c_void,
                gx_tn,
                gy_tn,
                1,
            );
            if rc != 0 {
                return Err(rc);
            }
            let rc = (host.cmd_end)(st.cmd);
            if rc != 0 {
                return Err(rc);
            }
            let rc = (host.cmd_submit)(ctx, st.cmd, 1);
            if rc != 0 {
                return Err(rc);
            }
            std::ptr::copy_nonoverlapping(st.buf2.mapped, dx_out.as_mut_ptr(), dx_out.len());
            std::ptr::copy_nonoverlapping(st.buf3.mapped, dw_out.as_mut_ptr(), dw_out.len());
        }
        Ok(())
    }
}
