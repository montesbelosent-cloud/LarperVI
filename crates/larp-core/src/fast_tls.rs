//! Low-overhead thread-local storage for `x86_64-pc-windows-gnu`.
//!
//! On `x86_64-pc-windows-gnu`, Rust's `std::thread_local!` falls back to OS TLS
//! and invokes `std::sys::thread_local::guard::windows::enable()` on every
//! access. That guard increments and decrements a single process-wide atomic
//! counter (`ACTIVE_ENABLE_CALLS`) with a `SeqCst` fence (`lock or [rsp], 0`)
//! and calls `FlsSetValue`, causing severe cross-core cache-line contention
//! across the title's parallel command-recording threads (~50% of `larp` CPU
//! time on 8+ worker threads).
//!
//! On `all(windows, target_env = "gnu")`, [`FastLocalKey`] allocates a single
//! process-wide Win32 TLS slot and a single FLS cleanup callback. Steady-state
//! reads load the per-thread table pointer directly from the x64 TEB
//! (`TEB.TlsSlots` / `TEB.TlsExpansionSlots`, fixed Windows/Wine ABI) with no
//! atomics, no memory fences, no DLL calls, and no `LastError` clobber. Thread
//! exit runs registered destructors through the single FLS callback.
//!
//! On other targets (including `windows-msvc`, which already uses native
//! `gs:[0x58]` hardware TLS, and Linux), [`fast_tls!`] expands directly to
//! `std::thread_local!`.

#[cfg(all(windows, target_env = "gnu"))]
mod imp {
    use std::cell::{Cell, RefCell};
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, Ordering};

    const UNASSIGNED: u32 = u32::MAX;
    const TLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;
    const INLINE_SLOTS: usize = 128;
    const DESTROYING_SENTINEL: *mut c_void = 1usize as *mut c_void;

    unsafe extern "system" {
        fn TlsAlloc() -> u32;
        fn TlsGetValue(dwTlsIndex: u32) -> *mut c_void;
        fn TlsSetValue(dwTlsIndex: u32, lpTlsValue: *mut c_void) -> i32;
        fn FlsAlloc(lpCallback: Option<unsafe extern "system" fn(*mut c_void)>) -> u32;
        fn FlsSetValue(dwFlsIndex: u32, lpFlsData: *mut c_void) -> i32;
    }

    static TLS_SLOT: AtomicU32 = AtomicU32::new(UNASSIGNED);
    static FLS_SLOT: AtomicU32 = AtomicU32::new(UNASSIGNED);
    static INIT_LOCK: Mutex<()> = Mutex::new(());
    static NEXT_KEY_ID: AtomicU32 = AtomicU32::new(0);

    struct ThreadTable {
        ptrs: [*mut u8; INLINE_SLOTS],
        dtors: [Option<unsafe fn(*mut u8)>; INLINE_SLOTS],
        overflow: Vec<(*mut u8, Option<unsafe fn(*mut u8)>)>,
    }

    impl ThreadTable {
        fn new() -> Self {
            Self {
                ptrs: [null_mut(); INLINE_SLOTS],
                dtors: [None; INLINE_SLOTS],
                overflow: Vec::new(),
            }
        }
    }

    unsafe extern "system" fn thread_exit_cb(raw: *mut c_void) {
        if raw.is_null() {
            return;
        }
        // Mark this thread as tearing down BEFORE reclaiming `Box<ThreadTable>`
        // so any destructor touching `fast_tls` sees `DESTROYING_SENTINEL` and
        // never aliases the table being dropped.
        let slot = TLS_SLOT.load(Ordering::Acquire);
        if slot != UNASSIGNED {
            unsafe {
                TlsSetValue(slot, DESTROYING_SENTINEL);
            }
        }
        // SAFETY: `raw` was created by `Box::into_raw(Box::new(ThreadTable::new()))`
        // for this thread and is no longer reachable through TLS.
        let mut table = unsafe { Box::from_raw(raw.cast::<ThreadTable>()) };
        for i in (0..table.overflow.len()).rev() {
            let (p, d) = (table.overflow[i].0, table.overflow[i].1.take());
            table.overflow[i].0 = null_mut();
            if !p.is_null()
                && let Some(dtor) = d
            {
                unsafe { dtor(p) };
            }
        }
        for i in (0..INLINE_SLOTS).rev() {
            let p = table.ptrs[i];
            let d = table.dtors[i].take();
            table.ptrs[i] = null_mut();
            if !p.is_null()
                && let Some(dtor) = d
            {
                unsafe { dtor(p) };
            }
        }
        drop(table);
    }

    #[cold]
    #[inline(never)]
    fn ensure_global_slots() -> (u32, u32) {
        let _guard = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tls = TLS_SLOT.load(Ordering::Acquire);
        if tls != UNASSIGNED {
            return (tls, FLS_SLOT.load(Ordering::Acquire));
        }
        // SAFETY: standard Win32 TLS/FLS allocation, performed once per process.
        let tls = unsafe { TlsAlloc() };
        assert_ne!(tls, TLS_OUT_OF_INDEXES, "fast_tls: TlsAlloc failed");
        let fls = unsafe { FlsAlloc(Some(thread_exit_cb)) };
        assert_ne!(fls, TLS_OUT_OF_INDEXES, "fast_tls: FlsAlloc failed");
        FLS_SLOT.store(fls, Ordering::Release);
        TLS_SLOT.store(tls, Ordering::Release);
        (tls, fls)
    }

    #[inline(always)]
    unsafe fn read_teb_tls(slot: u32) -> *mut c_void {
        #[cfg(target_arch = "x86_64")]
        {
            if slot < 64 {
                let teb: *const u8;
                // SAFETY: Windows x64 ABI fixes TEB self-pointer at gs:[0x30] and
                // `TEB.TlsSlots[0..64]` at offset 0x1480.
                unsafe {
                    core::arch::asm!(
                        "mov {}, gs:[0x30]",
                        out(reg) teb,
                        options(nostack, readonly, preserves_flags),
                    );
                    return *(teb.add(0x1480 + (slot as usize) * 8) as *const *mut c_void);
                }
            }
            if slot < 1088 {
                let teb: *const u8;
                // SAFETY: `TEB.TlsExpansionSlots` is fixed at offset 0x1780 on x64 Windows/Wine.
                unsafe {
                    core::arch::asm!(
                        "mov {}, gs:[0x30]",
                        out(reg) teb,
                        options(nostack, readonly, preserves_flags),
                    );
                    let exp = *(teb.add(0x1780) as *const *const *mut c_void);
                    if exp.is_null() {
                        return null_mut();
                    }
                    return *exp.add((slot - 64) as usize);
                }
            }
        }
        unsafe { TlsGetValue(slot) }
    }

    unsafe fn drop_boxed<T>(p: *mut u8) {
        unsafe { drop(Box::from_raw(p.cast::<T>())) };
    }

    /// Error returned by [`FastLocalKey::try_with`] during thread teardown.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct AccessError;

    /// Drop-in fast TLS handle for `x86_64-pc-windows-gnu`.
    pub struct FastLocalKey<T: 'static> {
        id: AtomicU32,
        init: fn() -> T,
    }

    // SAFETY: Each thread accesses only its own heap-allocated `T` via its
    // per-thread `ThreadTable` stored in Win32 TLS.
    unsafe impl<T: 'static> Sync for FastLocalKey<T> {}

    impl<T: 'static> FastLocalKey<T> {
        pub const fn new(init: fn() -> T) -> Self {
            Self {
                id: AtomicU32::new(UNASSIGNED),
                init,
            }
        }

        #[cold]
        #[inline(never)]
        fn get_or_init_slow(&'static self) -> Option<*const T> {
            let mut id = self.id.load(Ordering::Acquire);
            if id == UNASSIGNED {
                let fresh = NEXT_KEY_ID.fetch_add(1, Ordering::Relaxed);
                match self
                    .id
                    .compare_exchange(UNASSIGNED, fresh, Ordering::AcqRel, Ordering::Acquire)
                {
                    Ok(_) => id = fresh,
                    Err(existing) => id = existing,
                }
            }
            let tls = TLS_SLOT.load(Ordering::Acquire);
            let (tls, fls) = if tls == UNASSIGNED {
                ensure_global_slots()
            } else {
                (tls, FLS_SLOT.load(Ordering::Acquire))
            };
            let mut raw = unsafe { read_teb_tls(tls) };
            if raw == DESTROYING_SENTINEL {
                return None;
            }
            if raw.is_null() {
                let table = Box::into_raw(Box::new(ThreadTable::new())).cast::<c_void>();
                unsafe {
                    TlsSetValue(tls, table);
                    FlsSetValue(fls, table);
                }
                raw = table;
            }
            let idx = id as usize;
            let existing = unsafe {
                let table = &*raw.cast::<ThreadTable>();
                if idx < INLINE_SLOTS {
                    table.ptrs[idx]
                } else {
                    table.overflow.get(idx - INLINE_SLOTS).map_or(null_mut(), |e| e.0)
                }
            };
            if !existing.is_null() {
                return Some(existing.cast::<T>());
            }
            let val = Box::into_raw(Box::new((self.init)())).cast::<u8>();
            // SAFETY: No alias to `ThreadTable` is held across `(self.init)()`.
            let table = unsafe { &mut *raw.cast::<ThreadTable>() };
            if idx < INLINE_SLOTS {
                if !table.ptrs[idx].is_null() {
                    unsafe { drop_boxed::<T>(val) };
                    return Some(table.ptrs[idx].cast::<T>());
                }
                table.ptrs[idx] = val;
                table.dtors[idx] = Some(drop_boxed::<T>);
                Some(val.cast::<T>())
            } else {
                let oidx = idx - INLINE_SLOTS;
                if table.overflow.len() <= oidx {
                    table.overflow.resize(oidx + 1, (null_mut(), None));
                }
                if !table.overflow[oidx].0.is_null() {
                    unsafe { drop_boxed::<T>(val) };
                    return Some(table.overflow[oidx].0.cast::<T>());
                }
                table.overflow[oidx] = (val, Some(drop_boxed::<T>));
                Some(val.cast::<T>())
            }
        }

        #[inline(always)]
        fn get_ptr(&'static self) -> Option<*const T> {
            let id = self.id.load(Ordering::Relaxed);
            let tls = TLS_SLOT.load(Ordering::Relaxed);
            if (id as usize) < INLINE_SLOTS && tls != UNASSIGNED {
                let raw = unsafe { read_teb_tls(tls) };
                if !raw.is_null() && raw != DESTROYING_SENTINEL {
                    let table = unsafe { &*raw.cast::<ThreadTable>() };
                    let p = table.ptrs[id as usize];
                    if !p.is_null() {
                        return Some(p.cast::<T>());
                    }
                }
            }
            self.get_or_init_slow()
        }

        #[inline(always)]
        pub fn with<R>(&'static self, f: impl FnOnce(&T) -> R) -> R {
            let p = self.get_ptr().expect("fast_tls: accessed during thread teardown");
            // SAFETY: `p` points to this thread's live `T` for the duration of `f`.
            f(unsafe { &*p })
        }

        #[inline(always)]
        pub fn try_with<R>(&'static self, f: impl FnOnce(&T) -> R) -> Result<R, AccessError> {
            let Some(p) = self.get_ptr() else {
                return Err(AccessError);
            };
            Ok(f(unsafe { &*p }))
        }
    }

    impl<T: 'static> FastLocalKey<Cell<T>> {
        #[inline(always)]
        pub fn get(&'static self) -> T
        where
            T: Copy,
        {
            self.with(Cell::get)
        }

        #[inline(always)]
        pub fn set(&'static self, value: T) {
            self.with(|c| c.set(value));
        }

        #[inline(always)]
        pub fn replace(&'static self, value: T) -> T {
            self.with(|c| c.replace(value))
        }

        #[inline(always)]
        pub fn take(&'static self) -> T
        where
            T: Default,
        {
            self.with(Cell::take)
        }
    }

    impl<T: 'static> FastLocalKey<RefCell<T>> {
        #[inline(always)]
        pub fn with_borrow<R>(&'static self, f: impl FnOnce(&T) -> R) -> R {
            self.with(|c| f(&*c.borrow()))
        }

        #[inline(always)]
        pub fn with_borrow_mut<R>(&'static self, f: impl FnOnce(&mut T) -> R) -> R {
            self.with(|c| f(&mut *c.borrow_mut()))
        }

        #[inline(always)]
        pub fn set(&'static self, value: T) {
            self.with(|c| *c.borrow_mut() = value);
        }

        #[inline(always)]
        pub fn replace(&'static self, value: T) -> T {
            self.with(|c| c.replace(value))
        }

        #[inline(always)]
        pub fn take(&'static self) -> T
        where
            T: Default,
        {
            self.with(RefCell::take)
        }
    }
}

#[cfg(all(windows, target_env = "gnu"))]
pub use imp::{AccessError, FastLocalKey};

/// Declares fast thread-local storage that bypasses `x86_64-pc-windows-gnu`'s
/// `guard::windows::enable()` global atomic contention while preserving
/// `std::thread_local!` semantics and thread-exit cleanup.
#[cfg(all(windows, target_env = "gnu"))]
#[macro_export]
macro_rules! fast_tls {
    () => {};
    ($(#[$attr:meta])* $vis:vis static $name:ident : $ty:ty = const $init:block; $($rest:tt)*) => {
        $(#[$attr])*
        $vis static $name: $crate::fast_tls::FastLocalKey<$ty> =
            $crate::fast_tls::FastLocalKey::new(|| $init);
        $crate::fast_tls!($($rest)*);
    };
    ($(#[$attr:meta])* $vis:vis static $name:ident : $ty:ty = $init:expr; $($rest:tt)*) => {
        $(#[$attr])*
        $vis static $name: $crate::fast_tls::FastLocalKey<$ty> =
            $crate::fast_tls::FastLocalKey::new(|| $init);
        $crate::fast_tls!($($rest)*);
    };
    ($(#[$attr:meta])* $vis:vis static $name:ident : $ty:ty = const $init:block) => {
        $(#[$attr])*
        $vis static $name: $crate::fast_tls::FastLocalKey<$ty> =
            $crate::fast_tls::FastLocalKey::new(|| $init);
    };
    ($(#[$attr:meta])* $vis:vis static $name:ident : $ty:ty = $init:expr) => {
        $(#[$attr])*
        $vis static $name: $crate::fast_tls::FastLocalKey<$ty> =
            $crate::fast_tls::FastLocalKey::new(|| $init);
    };
}

/// On non-`windows-gnu` targets, `std::thread_local!` already uses native TLS.
#[cfg(not(all(windows, target_env = "gnu")))]
#[macro_export]
macro_rules! fast_tls {
    ($($tt:tt)*) => {
        std::thread_local! { $($tt)* }
    };
}
