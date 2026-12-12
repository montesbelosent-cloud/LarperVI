//! Threads asleep on an address, as `WaitOnAddress` has them, for
//! [`super::semaphores`].
//!
//! Wine's `RtlWaitOnAddress` (10.19) keeps a sleeper's entry on the
//! sleeper's stack, and its wakes mark the entry as woken before they have
//! taken it out of the list. A sleeper whose time ends in between sees the
//! mark without the list's lock and returns, its stack is used again, and
//! the wake writes what is there now into the list: the next walk of the
//! list reads a bad address. A wait here ends by its time every few
//! milliseconds, beside wakes at any moment, so this was met in play.
//!
//! Here the entries are in the list's own memory, and a sleeper leaves with
//! the lock held: either its entry is still there and it takes it out, or a
//! wake has taken it and the alert that follows is waited for, so that none
//! is left over for the thread's next sleep.

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Threading::{GetCurrentThreadId, INFINITE};

/// `NtWaitForAlertByThreadId(address, timeout)`: until this thread is
/// alerted, or `timeout` (in 100 ns, negative: from now; null: no end).
type WaitForAlert = unsafe extern "system" fn(*const c_void, *const i64) -> i32;
/// `NtAlertThreadByThreadId(thread)`: an alert given before the wait ends it
/// at once.
type Alert = unsafe extern "system" fn(*const c_void) -> i32;

const STATUS_ALERTED: i32 = 0x101;

/// The host's two calls, which have been in `ntdll.dll` since Windows 8.
fn host() -> Option<(WaitForAlert, Alert)> {
    static HOST: OnceLock<Option<(WaitForAlert, Alert)>> = OnceLock::new();
    *HOST.get_or_init(|| {
        // SAFETY: ntdll is loaded in every process and never unloaded; the
        // two functions have these signatures.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            if ntdll.is_null() {
                return None;
            }
            let wait = GetProcAddress(ntdll, c"NtWaitForAlertByThreadId".as_ptr().cast())?;
            let alert = GetProcAddress(ntdll, c"NtAlertThreadByThreadId".as_ptr().cast())?;
            Some((std::mem::transmute::<_, WaitForAlert>(wait), std::mem::transmute::<_, Alert>(alert)))
        }
    })
}

/// Whether the host has what this needs.
pub(super) fn available() -> bool {
    host().is_some()
}

/// The sleepers of some addresses, in the order they came.
struct Bucket {
    locked: AtomicBool,
    sleepers: UnsafeCell<Vec<(usize, u32)>>,
}

// SAFETY: the list is reached with `locked` held alone.
unsafe impl Sync for Bucket {}

static BUCKETS: [Bucket; 256] =
    [const { Bucket { locked: AtomicBool::new(false), sleepers: UnsafeCell::new(Vec::new()) } }; 256];

impl Bucket {
    fn of(address: usize) -> &'static Bucket {
        // (The slots are 64 bytes apart.)
        &BUCKETS[(address >> 6 ^ address >> 14) & 255]
    }

    fn with<R>(&self, f: impl FnOnce(&mut Vec<(usize, u32)>) -> R) -> R {
        let mut tries = 0u32;
        while self.locked.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            tries += 1;
            if tries.is_multiple_of(64) {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        // SAFETY: the lock is held, and `f` has no way back in here.
        let r = f(unsafe { &mut *self.sleepers.get() });
        self.locked.store(false, Ordering::Release);
        r
    }
}

/// Sleeps on `address` until a wake, or for `timeout_ms` at most, unless
/// `asleep` says that there is no reason to any more: it is asked once the
/// thread is in the list's lock, which every wake after a change takes. May
/// return early.
pub(super) fn sleep(address: usize, asleep: impl FnOnce() -> bool, timeout_ms: u32) {
    let Some((wait, _)) = host() else {
        std::thread::yield_now();
        return;
    };
    let bucket = Bucket::of(address);
    // SAFETY: a plain query.
    let me = unsafe { GetCurrentThreadId() };
    let entered = bucket.with(|sleepers| {
        let sleeps = asleep();
        if sleeps {
            sleepers.push((address, me));
        }
        sleeps
    });
    if !entered {
        return;
    }
    let until = -i64::from(timeout_ms) * 10_000;
    let until = if timeout_ms == INFINITE { std::ptr::null() } else { std::ptr::from_ref(&until) };
    // SAFETY: the host's call; the address is only noted by it.
    let alerted = unsafe { wait(address as *const c_void, until) } == STATUS_ALERTED;
    let taken = bucket.with(|sleepers| {
        // (A thread sleeps on one address at a time.)
        let at = sleepers.iter().position(|s| s.1 == me);
        at.map(|at| sleepers.remove(at)).is_none()
    });
    if taken && !alerted {
        // A wake took the entry as the time ended: its alert is on the way.
        // SAFETY: as above.
        unsafe { wait(address as *const c_void, std::ptr::null()) };
    }
}

/// Wakes the first sleeper on `address`, or all of them.
pub(super) fn wake(address: usize, all: bool) {
    let Some((_, alert)) = host() else { return };
    loop {
        let first = Bucket::of(address).with(|sleepers| {
            let at = sleepers.iter().position(|s| s.0 == address);
            at.map(|at| sleepers.remove(at).1)
        });
        let Some(thread) = first else { return };
        // SAFETY: the host's call; a thread that is gone is refused.
        let woken = unsafe { alert(thread as usize as *const c_void) } >= 0;
        if woken && !all {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;
    use std::time::{Duration, Instant};

    use super::*;

    /// Sleepers whose time ends beside wakes, for `time`: each wake is
    /// given with the count it is for, and every count is taken.
    fn storm(time: Duration, sleep: fn(&AtomicU32), wake: fn(&AtomicU32, bool)) {
        let words: Arc<[AtomicU32; 4]> = Arc::new([const { AtomicU32::new(0) }; 4]);
        let until = Instant::now() + time;
        let given: Vec<_> = (0..6)
            .map(|n| {
                let words = words.clone();
                std::thread::spawn(move || {
                    let mut given = 0u64;
                    while Instant::now() < until {
                        let word = &words[(n + given as usize) % 4];
                        word.fetch_add(1, Ordering::SeqCst);
                        wake(word, given.is_multiple_of(7));
                        given += 1;
                        for _ in 0..given * 37 % 400 {
                            std::hint::spin_loop();
                        }
                    }
                    given
                })
            })
            .collect();
        let taken: Vec<_> = (0..16)
            .map(|n| {
                let words = words.clone();
                std::thread::spawn(move || {
                    let mut taken = 0u64;
                    let word = &words[n % 4];
                    while Instant::now() < until + Duration::from_millis(50) {
                        if word.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |w| w.checked_sub(1)).is_ok() {
                            taken += 1;
                        } else {
                            sleep(word);
                        }
                    }
                    taken
                })
            })
            .collect();
        let given: u64 = given.into_iter().map(|t| t.join().unwrap()).sum();
        let taken: u64 = taken.into_iter().map(|t| t.join().unwrap()).sum();
        let left: u64 = words.iter().map(|w| u64::from(w.load(Ordering::SeqCst))).sum();
        assert_eq!(given, taken + left);
    }

    #[test]
    fn sleepers_whose_time_ends_beside_a_wake_leave_the_list_whole() {
        storm(
            Duration::from_secs(4),
            |word| sleep(word.as_ptr() as usize, || word.load(Ordering::SeqCst) == 0, 1),
            |word, all| wake(word.as_ptr() as usize, all),
        );
        for bucket in &BUCKETS {
            bucket.with(|sleepers| assert!(sleepers.is_empty() || sleepers.iter().all(|s| s.0 != 0)));
        }
    }

    /// The host's own calls in the same storm: Wine 10.19 crashes here.
    #[test]
    #[ignore = "shows the host's fault"]
    fn the_hosts_wait_on_address_in_the_same_storm() {
        use windows_sys::Win32::System::Threading::{WaitOnAddress, WakeByAddressAll, WakeByAddressSingle};
        storm(
            Duration::from_secs(20),
            // SAFETY: the words live through the storm.
            |word| unsafe {
                WaitOnAddress(word.as_ptr().cast_const().cast(), std::ptr::from_ref(&0u32).cast(), 4, 1);
            },
            // SAFETY: as above.
            |word, all| unsafe {
                let at = word.as_ptr().cast_const().cast();
                if all { WakeByAddressAll(at) } else { WakeByAddressSingle(at) }
            },
        );
    }

    #[test]
    fn a_wake_before_the_sleep_is_not_waited_for_and_none_is_left_over() {
        let word = AtomicU32::new(0);
        let at = word.as_ptr() as usize;
        wake(at, true);
        // Nobody slept: this sleep lasts its time.
        let began = Instant::now();
        sleep(at, || true, 20);
        assert!(began.elapsed() >= Duration::from_millis(15), "{:?}", began.elapsed());
        sleep(at, || false, INFINITE);
    }
}
