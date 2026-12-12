//! The title's semaphores and auto-reset events, kept in its own memory
//! instead of the host's kernel (`LARP_USER_EVENTS=1`; off by default).
//!
//! The title's threads sleep on events and semaphores and are woken about a
//! thousand times a frame. Each of those calls enters the kernel on Windows. Under a
//! Wine with neither ntsync nor fsync it is a request to the wine server,
//! which answers all threads one after the other from a single thread, so
//! the workers of a frame stand in line there.
//!
//! A semaphore here is a word that holds its count. A wait takes one from
//! it, or sleeps on the word's address; a post adds to it and wakes as many
//! sleepers as it has posted for. The title still gets a handle of the
//! host's: its value finds the slot, and the host's semaphore behind it
//! takes the count over ([`Slot::hand_over`]) at the first call that only
//! the host can answer, a wait for several objects or an alertable one.
//!
//! An event that resets itself is not a semaphore whose count is 1 at most:
//! a set lets a sleeper go at once, so two sets in a row let two waits end
//! even if the first sleeper has not run in between. [`Gate`] keeps that.
//!
//! Events go to code that is not the
//! title's too (a fence sets one when the card is done, the frame's clock
//! another), and that code sets the host's object. So a wait for an event
//! looks at the host's object as well, after a sleep of [`LOOK_FIRST_MS`]
//! that doubles up to [`LOOK_MOST_MS`]; an event found set there is the
//! host's from then on. Only waits for an event's first few signals from
//! outside are late, and by no more than that.
//!
//! One thing differs from the host's: a thread that comes by while a woken
//! one is still on its way may take the count first, and the woken one
//! sleeps on. Every post is still taken by exactly one wait.
#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{
    CloseHandle as host_close_handle, ERROR_INVALID_PARAMETER, ERROR_TOO_MANY_POSTS, GetLastError, HANDLE,
    SetLastError, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::System::Threading::{
    CreateEventA as host_create_event_a, CreateEventW as host_create_event, CreateSemaphoreExW as host_create_semaphore_ex,
    INFINITE, ReleaseSemaphore as host_release_semaphore, ResetEvent as host_reset_event, SetEvent as host_set_event,
    WaitForMultipleObjects as host_wait_for_multiple_objects, WaitForSingleObject as host_wait_for_single_object,
    WaitOnAddress, WakeByAddressAll, WakeByAddressSingle,
};

use crate::{HleExport, hle_export};

/// Whether the title's semaphores and events are kept here.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_USER_EVENTS"))
}

/// Set in a slot's word while the semaphore is kept here; the other bits are
/// its count then. A word of 0 is a handle that is the host's alone.
const OURS: u32 = 1 << 31;

/// How long a wait for an event sleeps before it looks at the host's object
/// the first time, and at most between two looks.
const LOOK_FIRST_MS: u32 = 2;
const LOOK_MOST_MS: u32 = 64;

/// What a semaphore made by `CreateSemaphoreW` lets its handle do.
const SEMAPHORE_ALL_ACCESS: u32 = 0x001F_0003;

/// One semaphore, on a cache line of its own: the handles of two that are
/// made together are neighbours.
#[repr(align(64))]
struct Slot {
    /// [`OURS`] and the count. All of a semaphore's state that decides
    /// anything is in this word, so each change is one exchange of it.
    word: AtomicU32,
    /// Threads asleep on the word, or about to be.
    sleeping: AtomicU32,
    /// The count's maximum.
    most: AtomicU32,
    /// It is an event: the host's object behind it is one, and its state is
    /// in `gate`; `word` only says that it is kept here.
    event: AtomicBool,
    gate: Gate,
}

/// The state of an event that resets itself, in one word, so that each
/// change is one exchange: whether it is kept here ([`LIVE`]), whether it is
/// set, how many threads wait for it, and how many of those a set has let go
/// that have not left yet. A set lets a waiting thread go if there is one
/// that was not let go before, else the event stays set; a wait that begins
/// takes only an event that is set, never what let another thread go.
struct Gate(AtomicU64);

const LIVE: u64 = 1 << 63;
const SET: u64 = 1 << 62;
const LET_GO: u64 = 1 << 32;
const WAITING: u64 = 1;

/// The threads waiting in a gate's word, and those let go.
fn threads(gate: u64) -> (u64, u64) {
    (gate & 0xFFFF_FFFF, (gate & !(LIVE | SET)) >> 32)
}

impl Gate {
    /// One exchange of the word, by `to` of what it holds; what it held, or
    /// the first value `to` gives nothing for.
    fn change(&self, to: impl Fn(u64) -> Option<u64>) -> Result<u64, u64> {
        self.0.fetch_update(Ordering::SeqCst, Ordering::SeqCst, to)
    }

    fn wake(&self, all: bool) {
        let address = self.0.as_ptr().cast_const().cast();
        // SAFETY: the address is only a key.
        unsafe { if all { WakeByAddressAll(address) } else { WakeByAddressSingle(address) } };
    }

    /// Waits for the event, at most `timeout_ms`. `look` asks the host's
    /// object, and takes its signal if it is set; it is called after a sleep
    /// of [`LOOK_FIRST_MS`] that doubles up to [`LOOK_MOST_MS`], and before
    /// the wait ends without a signal.
    ///
    /// The thread counts as waiting from its first look at the word until it
    /// leaves, also while it looks at the host's object: two sets in that
    /// time are one that lets it go and one for the next wait, as they are
    /// for a thread that waits for the host's event.
    fn wait(&self, timeout_ms: u32, mut look: impl FnMut() -> bool) -> Came {
        let came = self.change(|g| match g {
            g if g & LIVE == 0 => None,
            g if g & SET != 0 => Some(g & !SET),
            g if timeout_ms != 0 => Some(g + WAITING),
            _ => None,
        });
        match came {
            Err(g) if g & LIVE == 0 => return Came::ToTheHost,
            Err(_) if look() => return Came::FromTheHost { spare: false },
            Err(_) => return Came::Not,
            Ok(g) if g & SET != 0 => return Came::Here,
            Ok(_) => {}
        }
        let now = Instant::now();
        let until = (timeout_ms != INFINITE).then(|| now + Duration::from_millis(timeout_ms.into()));
        let mut pause = Duration::from_millis(LOOK_FIRST_MS.into());
        let mut next_look = now + pause;
        let mut over = false;
        loop {
            let left_with = self.change(|g| match threads(g).1 {
                // Let go: both counts go down.
                1.. => Some(g - LET_GO - WAITING),
                _ if g & LIVE == 0 || over => Some(g - WAITING),
                _ => None,
            });
            let g = match left_with {
                Ok(g) if threads(g).1 != 0 => return Came::Here,
                Ok(g) if g & LIVE == 0 => return Came::ToTheHost,
                Ok(_) => return Came::Not,
                Err(g) => g,
            };
            let now = Instant::now();
            let ends = until.is_some_and(|until| until <= now);
            if ends || next_look <= now {
                if look() {
                    return Came::FromTheHost { spare: self.leave_with_the_hosts() };
                }
                // One more look at the word, then the wait is over.
                over = ends;
                pause = (pause * 2).min(Duration::from_millis(LOOK_MOST_MS.into()));
                next_look = Instant::now() + pause;
                continue;
            }
            let sleep = until.map_or(next_look, |until| until.min(next_look)) - now;
            // SAFETY: the slots are static. Sleeps only while the word is
            // what was just found to let this thread wait on.
            unsafe {
                WaitOnAddress(
                    self.0.as_ptr().cast_const().cast(),
                    ptr::from_ref(&g).cast(),
                    size_of::<u64>(),
                    sleep.as_micros().div_ceil(1000) as u32,
                );
            }
        }
    }

    /// A waiting thread leaves with a signal of the host's object. Whether a
    /// set here had let it go as well, with no other thread to take that: it
    /// is a signal for the next wait then.
    fn leave_with_the_hosts(&self) -> bool {
        let spare = |g| {
            let (waiting, let_go) = threads(g);
            let_go == waiting
        };
        self.change(|g| Some(if spare(g) { g - LET_GO - WAITING } else { g - WAITING })).is_ok_and(spare)
    }

    /// Sets the event; `false` if it is the host's.
    fn set(&self) -> bool {
        // (Where it is set already the exchange still orders what the title
        // wrote before this call with the wait that takes it.)
        let was = self.change(|g| match threads(g) {
            _ if g & LIVE == 0 => None,
            (waiting, let_go) if waiting > let_go => Some(g + LET_GO),
            _ => Some(g | SET),
        });
        if let Ok((waiting, let_go)) = was.map(threads)
            && waiting > let_go
        {
            self.wake(false);
        }
        was.is_ok()
    }

    /// Resets the event. Threads that were let go stay so.
    fn reset(&self) {
        let _ = self.change(|g| (g & SET != 0).then_some(g & !SET));
    }

    /// The event is the host's from now on; whether it was set. Threads let
    /// go before still leave with their signal, the others go to the host's
    /// object.
    fn hand_over(&self) -> bool {
        let was = self.change(|g| (g & LIVE != 0).then_some(g & !(LIVE | SET)));
        self.wake(true);
        was.is_ok_and(|g| g & SET != 0)
    }
}

/// How a wait in a [`Gate`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Came {
    /// With a signal given here.
    Here,
    /// With one of the host's object; `spare` if one given here is left over
    /// besides, for the next wait.
    FromTheHost { spare: bool },
    /// The time is over.
    Not,
    /// The event is the host's: the wait is to go on there.
    ToTheHost,
}

/// What [`Slot::post`] refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refused {
    /// A count that is not positive.
    Count,
    /// The post would take the count past its maximum.
    Full,
}

impl Slot {
    const fn new() -> Self {
        Slot { word: AtomicU32::new(0), sleeping: AtomicU32::new(0), most: AtomicU32::new(0), event: AtomicBool::new(false), gate: Gate(AtomicU64::new(0)) }
    }

    fn address(&self) -> *const c_void {
        self.word.as_ptr().cast_const().cast()
    }

    fn ours(&self) -> bool {
        self.word.load(Ordering::Acquire) & OURS != 0
    }

    /// The semaphore is kept here from now on. Its handle is new: no thread
    /// uses it yet.
    fn adopt(&self, count: u32, most: u32, event: bool) {
        self.event.store(event, Ordering::Relaxed);
        self.gate.0.store(if event { LIVE } else { 0 }, Ordering::Relaxed);
        self.most.store(most, Ordering::Relaxed);
        self.word.store(OURS | count, Ordering::Release);
    }

    /// Takes one from the count: `Some(false)` if there is none, `None` if
    /// the semaphore is the host's.
    fn take(&self) -> Option<bool> {
        let mut word = self.word.load(Ordering::Acquire);
        loop {
            if word & OURS == 0 {
                return None;
            }
            if word == OURS {
                return Some(false);
            }
            // Sequentially consistent, as the post's: see `post`.
            match self.word.compare_exchange_weak(word, word - 1, Ordering::SeqCst, Ordering::Acquire) {
                Ok(_) => return Some(true),
                Err(now) => word = now,
            }
        }
    }

    /// Takes one from the count, sleeping until there is one or `timeout_ms`
    /// is over (`Some(false)`); `None` if the semaphore is the host's, or
    /// becomes the host's meanwhile.
    fn wait(&self, timeout_ms: u32) -> Option<bool> {
        match self.take()? {
            true => return Some(true),
            false if timeout_ms == 0 => return Some(false),
            false => {}
        }
        let until = (timeout_ms != INFINITE).then(|| Instant::now() + Duration::from_millis(timeout_ms.into()));
        // Said before the count is looked at again: either that look sees a
        // post, or the post sees this sleeper (`post` does both the other
        // way around, and all four are in one order).
        self.sleeping.fetch_add(1, Ordering::SeqCst);
        let got = loop {
            match self.take() {
                Some(false) => {}
                got => break got,
            }
            let left = match until.map(|until| until.saturating_duration_since(Instant::now())) {
                None => INFINITE,
                Some(Duration::ZERO) => break Some(false),
                // Rounded up: a sleep of 0 ms would be a spin.
                Some(left) => left.as_micros().div_ceil(1000) as u32,
            };
            // SAFETY: the slots are static. Sleeps only while the word is
            // exactly a count of 0 kept here.
            unsafe { WaitOnAddress(self.address(), ptr::from_ref(&OURS).cast(), size_of::<u32>(), left) };
        };
        self.sleeping.fetch_sub(1, Ordering::SeqCst);
        got
    }

    /// Adds `count` and wakes the sleepers it is enough for; the count
    /// before. `None` if the semaphore is the host's.
    fn post(&self, count: i32) -> Option<Result<i32, Refused>> {
        let mut word = self.word.load(Ordering::Acquire);
        let before = loop {
            if word & OURS == 0 {
                return None;
            }
            let before = word & !OURS;
            let Some(more) = u32::try_from(count).ok().filter(|&more| more != 0) else {
                return Some(Err(Refused::Count));
            };
            if more > self.most.load(Ordering::Relaxed).saturating_sub(before) {
                return Some(Err(Refused::Full));
            }
            match self.word.compare_exchange_weak(word, word + more, Ordering::SeqCst, Ordering::Acquire) {
                Ok(_) => break before,
                Err(now) => word = now,
            }
        };
        let sleeping = self.sleeping.load(Ordering::SeqCst);
        if sleeping != 0 && sleeping <= count as u32 {
            // SAFETY: the address is only a key.
            unsafe { WakeByAddressAll(self.address()) };
        } else if sleeping != 0 {
            for _ in 0..count {
                // SAFETY: as above.
                unsafe { WakeByAddressSingle(self.address()) };
            }
        }
        Some(Ok(before as i32))
    }

    /// The semaphore is the host's from now on: its threads go to the host's
    /// object. The count it had, for that object, if it was kept here.
    fn hand_over(&self) -> Option<u32> {
        if !self.ours() {
            return None;
        }
        let word = self.word.swap(0, Ordering::SeqCst);
        if self.event.load(Ordering::Relaxed) {
            return (word & OURS != 0).then(|| self.gate.hand_over().into());
        }
        // SAFETY: the address is only a key.
        unsafe { WakeByAddressAll(self.address()) };
        (word & OURS != 0).then_some(word & !OURS)
    }
}

/// How many handles have a slot: the host counts them up from 4 in steps of
/// 4 and reuses closed ones. One past the last is the host's alone, as if
/// the option were off.
const SLOTS: usize = 1 << 15;

/// The slots by handle. Zeroed memory: a page is committed at its first use.
static TABLE: [Slot; SLOTS] = [const { Slot::new() }; SLOTS];

/// The slot of `handle`, if a handle of its value has one.
fn slot(handle: HANDLE) -> Option<&'static Slot> {
    let value = handle as usize;
    if value & 3 != 0 {
        return None;
    }
    TABLE.get(value >> 2)
}

/// The slot of `handle`, if it is a semaphore kept here.
fn kept(handle: HANDLE) -> Option<&'static Slot> {
    slot(handle).filter(|slot| slot.ours())
}

/// `WaitForSingleObject` for a semaphore kept here; `None` for any other
/// handle, which is the host's to wait for.
pub(super) fn wait(handle: HANDLE, timeout_ms: u32) -> Option<u32> {
    let slot = kept(handle)?;
    // The sleep may change the thread's last error; the host's wait does not
    // unless it fails.
    // SAFETY: plain reads and writes of this thread's last error.
    let error = unsafe { GetLastError() };
    let got = if slot.event.load(Ordering::Relaxed) { wait_event(slot, handle, timeout_ms) } else { slot.wait(timeout_ms) };
    unsafe { SetLastError(error) };
    got.map(|got| if got { WAIT_OBJECT_0 } else { WAIT_TIMEOUT })
}

/// [`Slot::wait`] for the event `handle`, which code that is not the title's
/// may set too (the module docs).
fn wait_event(slot: &Slot, handle: HANDLE, timeout_ms: u32) -> Option<bool> {
    // SAFETY: the title's handle.
    let look = || unsafe { host_wait_for_single_object(handle, 0) } == WAIT_OBJECT_0;
    match slot.gate.wait(timeout_ms, look) {
        Came::Here => Some(true),
        Came::Not => Some(false),
        Came::ToTheHost => None,
        Came::FromTheHost { spare } => {
            hand_over(handle);
            if spare {
                // SAFETY: the title's handle.
                unsafe { host_set_event(handle) };
            }
            Some(true)
        }
    }
}

/// Gives the semaphore or event `handle` to the host, if it was kept here:
/// the call that follows is one only the host can answer, or the host's
/// object was set by code that is not the title's.
pub(super) fn hand_over(handle: HANDLE) {
    let Some(slot) = kept(handle) else { return };
    let event = slot.event.load(Ordering::Relaxed);
    let Some(count) = slot.hand_over() else { return };
    tracing::debug!(?handle, count, event, "semaphores and events: the host's from here on");
    if count != 0 && event {
        // SAFETY: the title's handle.
        unsafe { host_set_event(handle) };
    } else if count != 0 {
        // SAFETY: the title's handle, with the count its semaphore has.
        unsafe { host_release_semaphore(handle, count as i32, ptr::null_mut()) };
    }
}

extern "system" fn CreateSemaphoreExW(
    attributes: *const SECURITY_ATTRIBUTES,
    initial: i32,
    most: i32,
    name: *const u16,
    flags: u32,
    access: u32,
) -> HANDLE {
    // A name may be another process's, or opened again under another handle.
    let keep = name.is_null() && most > 0 && (0..=most).contains(&initial);
    // The host's object holds no count while the semaphore is kept here.
    let count = if keep { 0 } else { initial };
    // SAFETY: the title's arguments but for the count.
    let handle = unsafe { host_create_semaphore_ex(attributes, count, most, name, flags, access) };
    if !keep || handle.is_null() {
        return handle;
    }
    match slot(handle) {
        Some(slot) => slot.adopt(initial as u32, most as u32, false),
        None if initial != 0 => {
            // SAFETY: the semaphore made above, which nobody else has yet.
            unsafe { host_release_semaphore(handle, initial, ptr::null_mut()) };
        }
        None => {}
    }
    handle
}

extern "system" fn CreateSemaphoreW(
    attributes: *const SECURITY_ATTRIBUTES,
    initial: i32,
    most: i32,
    name: *const u16,
) -> HANDLE {
    CreateSemaphoreExW(attributes, initial, most, name, 0, SEMAPHORE_ALL_ACCESS)
}

extern "system" fn ReleaseSemaphore(handle: HANDLE, count: i32, previous: *mut i32) -> i32 {
    let error = match kept(handle).and_then(|slot| slot.post(count)) {
        Some(Ok(before)) => {
            if !previous.is_null() {
                // SAFETY: checked non-null; the title's place for the count.
                unsafe { previous.write(before) };
            }
            return 1;
        }
        Some(Err(Refused::Count)) => ERROR_INVALID_PARAMETER,
        Some(Err(Refused::Full)) => ERROR_TOO_MANY_POSTS,
        // SAFETY: the title's arguments, for an object of the host's.
        None => return unsafe { host_release_semaphore(handle, count, previous) },
    };
    // SAFETY: plain write of this thread's last error.
    unsafe { SetLastError(error) };
    0
}

/// Keeps the event `handle`, just made by the host with `manual` and
/// `initial`, if it resets itself and has no name.
fn keep_event(handle: HANDLE, manual: i32, initial: i32, named: bool) -> HANDLE {
    if manual == 0 && initial == 0 && !named && !handle.is_null() {
        if let Some(slot) = slot(handle) {
            slot.adopt(0, 1, true);
        }
    }
    handle
}

extern "system" fn CreateEventW(attributes: *const SECURITY_ATTRIBUTES, manual: i32, initial: i32, name: *const u16) -> HANDLE {
    // SAFETY: the title's arguments.
    let handle = unsafe { host_create_event(attributes, manual, initial, name) };
    keep_event(handle, manual, initial, !name.is_null())
}

extern "system" fn CreateEventA(attributes: *const SECURITY_ATTRIBUTES, manual: i32, initial: i32, name: *const u8) -> HANDLE {
    // SAFETY: the title's arguments.
    let handle = unsafe { host_create_event_a(attributes, manual, initial, name) };
    keep_event(handle, manual, initial, !name.is_null())
}

/// The slot of `handle`, if it is an event kept here.
fn kept_event(handle: HANDLE) -> Option<&'static Slot> {
    kept(handle).filter(|slot| slot.event.load(Ordering::Relaxed))
}

extern "system" fn SetEvent(handle: HANDLE) -> i32 {
    if kept_event(handle).is_some_and(|slot| slot.gate.set()) {
        return 1;
    }
    // SAFETY: the title's argument, for an object of the host's.
    unsafe { host_set_event(handle) }
}

extern "system" fn ResetEvent(handle: HANDLE) -> i32 {
    if let Some(slot) = kept_event(handle) {
        slot.gate.reset();
        // (Also the host's object: code that is not the title's may have set it.)
    }
    // SAFETY: the title's argument.
    unsafe { host_reset_event(handle) }
}

extern "system" fn WaitForMultipleObjects(count: u32, handles: *const HANDLE, all: i32, timeout_ms: u32) -> u32 {
    if !handles.is_null() {
        for at in 0..(count as usize).min(64) {
            // SAFETY: the title passes `count` handles, 64 at most.
            hand_over(unsafe { handles.add(at).read() });
        }
    }
    // SAFETY: the title's arguments.
    unsafe { host_wait_for_multiple_objects(count, handles, all, timeout_ms) }
}

extern "system" fn CloseHandle(handle: HANDLE) -> i32 {
    // Before the close: the host may give the value to another object at
    // once, whose semaphore this would undo.
    if let Some(slot) = kept(handle) {
        slot.hand_over();
    }
    // SAFETY: the title's argument.
    unsafe { host_close_handle(handle) }
}

/// The calls this takes over, besides the waits for one object, which
/// [`super::waits`] has already.
pub(super) fn exports() -> Vec<HleExport> {
    vec![
        hle_export!(CreateSemaphoreExW),
        hle_export!(CreateSemaphoreW),
        hle_export!(ReleaseSemaphore),
        hle_export!(CreateEventW),
        hle_export!(CreateEventA),
        hle_export!(SetEvent),
        hle_export!(ResetEvent),
        hle_export!(WaitForMultipleObjects),
        hle_export!(CloseHandle),
    ]
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::thread;

    use windows_sys::Win32::System::Threading::WaitForSingleObject as host_wait;

    use super::*;

    /// A semaphore as the title makes its own.
    fn made(initial: i32, most: i32) -> HANDLE {
        let handle = CreateSemaphoreExW(ptr::null(), initial, most, ptr::null(), 0, 0x10_0002);
        assert!(!handle.is_null());
        assert!(kept(handle).is_some(), "{handle:?} is not kept here");
        handle
    }

    #[test]
    fn counts_posts_and_waits_as_the_host_does() {
        let handle = made(2, 3);
        assert_eq!(wait(handle, 0), Some(WAIT_OBJECT_0));
        assert_eq!(wait(handle, INFINITE), Some(WAIT_OBJECT_0));
        assert_eq!(wait(handle, 0), Some(WAIT_TIMEOUT));
        let mut before = -1;
        assert_eq!(ReleaseSemaphore(handle, 2, &mut before), 1);
        assert_eq!(before, 0);
        assert_eq!(ReleaseSemaphore(handle, 1, &mut before), 1);
        assert_eq!(before, 2);
        assert_eq!(CloseHandle(handle), 1);
    }

    #[test]
    fn refuses_what_the_host_refuses() {
        let handle = made(1, 2);
        // SAFETY: reads of this thread's last error.
        assert_eq!((ReleaseSemaphore(handle, 2, ptr::null_mut()), unsafe { GetLastError() }), (0, ERROR_TOO_MANY_POSTS));
        assert_eq!((ReleaseSemaphore(handle, 0, ptr::null_mut()), unsafe { GetLastError() }), (0, ERROR_INVALID_PARAMETER));
        // Neither changed the count.
        assert_eq!(wait(handle, 0), Some(WAIT_OBJECT_0));
        assert_eq!(wait(handle, 0), Some(WAIT_TIMEOUT));
        CloseHandle(handle);
    }

    #[test]
    fn a_wait_ends_at_its_time_and_keeps_the_last_error() {
        let handle = made(0, 1);
        let began = Instant::now();
        // SAFETY: this thread's last error.
        unsafe { SetLastError(1234) };
        assert_eq!(wait(handle, 20), Some(WAIT_TIMEOUT));
        assert_eq!(unsafe { GetLastError() }, 1234);
        assert!(began.elapsed() >= Duration::from_millis(19), "{:?}", began.elapsed());
        assert_eq!(kept(handle).unwrap().sleeping.load(Ordering::SeqCst), 0);
        CloseHandle(handle);
    }

    #[test]
    fn every_post_is_taken_once_and_every_sleeper_comes_back() {
        const WORKERS: usize = 8;
        const POSTS: usize = 20_000;
        let jobs = made(0, 0x7fff) as usize;
        let done = made(0, 0x7fff) as usize;
        let taken = Arc::new(AtomicUsize::new(0));
        let workers: Vec<_> = (0..WORKERS)
            .map(|_| {
                let taken = taken.clone();
                thread::spawn(move || {
                    loop {
                        assert_eq!(wait(jobs as HANDLE, INFINITE), Some(WAIT_OBJECT_0));
                        // The last posts tell the workers to stop.
                        if taken.fetch_add(1, Ordering::SeqCst) >= POSTS {
                            break;
                        }
                        assert_eq!(ReleaseSemaphore(done as HANDLE, 1, ptr::null_mut()), 1);
                    }
                })
            })
            .collect();
        let mut posted = 0;
        while posted < POSTS {
            // Posts for one, for some and for all of the workers; each batch
            // is waited for, so that the workers sleep in between.
            let batch = [1, 3, WORKERS, 2 * WORKERS][posted % 4].min(POSTS - posted);
            assert_eq!(ReleaseSemaphore(jobs as HANDLE, batch as i32, ptr::null_mut()), 1);
            for _ in 0..batch {
                assert_eq!(wait(done as HANDLE, 20_000), Some(WAIT_OBJECT_0), "a post was lost after {posted}");
            }
            posted += batch;
        }
        assert_eq!(ReleaseSemaphore(jobs as HANDLE, WORKERS as i32, ptr::null_mut()), 1);
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(taken.load(Ordering::SeqCst), POSTS + WORKERS);
        for handle in [jobs, done] {
            assert_eq!(wait(handle as HANDLE, 0), Some(WAIT_TIMEOUT));
            CloseHandle(handle as HANDLE);
        }
    }

    #[test]
    fn the_host_takes_over_the_count_and_the_sleepers() {
        let handle = made(2, 0x7fff);
        let two = [handle, handle];
        // The host refuses the same handle twice, but asks for the count first.
        WaitForMultipleObjects(1, two.as_ptr(), 1, 0);
        assert!(kept(handle).is_none());
        // One was taken by the wait above, one is left, with the host.
        // SAFETY: waits for and closes this test's handles.
        assert_eq!(wait(handle, 0), None);
        assert_eq!(unsafe { host_wait(handle, 0) }, WAIT_OBJECT_0);
        assert_eq!(unsafe { host_wait(handle, 0) }, WAIT_TIMEOUT);
        assert_eq!(ReleaseSemaphore(handle, 1, ptr::null_mut()), 1);
        assert_eq!(unsafe { host_wait(handle, 0) }, WAIT_OBJECT_0);
        CloseHandle(handle);

        // A thread that slept here goes to the host with its wait.
        let handle = made(0, 1) as usize;
        let sleeper = thread::spawn(move || wait(handle as HANDLE, INFINITE));
        while slot(handle as HANDLE).unwrap().sleeping.load(Ordering::SeqCst) == 0 {
            thread::yield_now();
        }
        hand_over(handle as HANDLE);
        assert_eq!(sleeper.join().unwrap(), None);
        CloseHandle(handle as HANDLE);
    }

    /// An event as the title makes its own.
    fn event() -> HANDLE {
        let handle = CreateEventA(ptr::null(), 0, 0, ptr::null());
        assert!(kept_event(handle).is_some(), "{handle:?} is not kept here");
        handle
    }

    /// The threads waiting for the event `handle`.
    fn waiting(handle: usize) -> u64 {
        threads(slot(handle as HANDLE).unwrap().gate.0.load(Ordering::SeqCst)).0
    }

    #[test]
    fn two_sets_in_a_row_end_two_waits() {
        // As the host's event: the first set lets the sleeper go at once, so
        // the second is for the next wait, however late the sleeper runs.
        for round in 0..2_000 {
            let handle = event() as usize;
            let sleeper = thread::spawn(move || [(); 2].map(|()| wait(handle as HANDLE, 2_000)));
            while waiting(handle) == 0 {
                thread::yield_now();
            }
            assert_eq!((SetEvent(handle as HANDLE), SetEvent(handle as HANDLE)), (1, 1));
            assert_eq!(sleeper.join().unwrap(), [Some(WAIT_OBJECT_0); 2], "round {round}");
            assert_eq!(wait(handle as HANDLE, 0), Some(WAIT_TIMEOUT));
            CloseHandle(handle as HANDLE);
        }
    }

    /// An event's gate, kept here and not set.
    fn gate() -> Gate {
        Gate(AtomicU64::new(LIVE))
    }

    #[test]
    fn two_sets_while_a_wait_looks_at_the_host_end_two_waits() {
        let gate = gate();
        let mut looks = 0;
        let came = gate.wait(INFINITE, || {
            looks += 1;
            assert!(gate.set() && gate.set());
            false
        });
        assert_eq!((came, looks), (Came::Here, 1));
        assert_eq!(gate.wait(0, || false), Came::Here);
        assert_eq!(gate.wait(0, || false), Came::Not);
        // Also in the look a wait ends with.
        let came = gate.wait(1, || gate.set() && gate.set() && false);
        assert_eq!((came, gate.wait(0, || false)), (Came::Here, Came::Here));
        assert_eq!(gate.0.load(Ordering::SeqCst), LIVE);
    }

    #[test]
    fn a_set_beside_one_of_the_hosts_is_for_the_next_wait() {
        let gate = gate();
        assert_eq!(gate.wait(INFINITE, || true), Came::FromTheHost { spare: false });
        assert_eq!(gate.wait(INFINITE, || gate.set()), Came::FromTheHost { spare: true });
        assert_eq!(gate.0.load(Ordering::SeqCst), LIVE);
        // Another thread waits: the set lets that one go.
        gate.0.fetch_add(WAITING, Ordering::SeqCst);
        assert_eq!(gate.wait(INFINITE, || gate.set()), Came::FromTheHost { spare: false });
        assert_eq!(gate.0.load(Ordering::SeqCst), LIVE + LET_GO + WAITING);
    }

    #[test]
    fn two_sleepers_are_let_go_by_two_sets_also_when_the_host_takes_over() {
        for over in [false, true] {
            let handle = event() as usize;
            let sleepers = [(); 2].map(|()| thread::spawn(move || wait(handle as HANDLE, INFINITE)));
            while waiting(handle) != 2 {
                thread::yield_now();
            }
            assert_eq!((SetEvent(handle as HANDLE), SetEvent(handle as HANDLE)), (1, 1));
            if over {
                hand_over(handle as HANDLE);
            }
            assert_eq!(sleepers.map(|s| s.join().unwrap()), [Some(WAIT_OBJECT_0); 2]);
            // SAFETY: this test's event, which nothing is left in.
            assert_eq!(unsafe { host_wait(handle as HANDLE, 0) }, WAIT_TIMEOUT);
            CloseHandle(handle as HANDLE);
        }
    }

    #[test]
    fn an_event_is_set_once_however_often_and_taken_by_one_wait() {
        let handle = event();
        assert_eq!(wait(handle, 0), Some(WAIT_TIMEOUT));
        assert_eq!((SetEvent(handle), SetEvent(handle)), (1, 1));
        assert_eq!(wait(handle, INFINITE), Some(WAIT_OBJECT_0));
        assert_eq!(wait(handle, 5), Some(WAIT_TIMEOUT));
        assert_eq!((SetEvent(handle), ResetEvent(handle)), (1, 1));
        assert_eq!(wait(handle, 0), Some(WAIT_TIMEOUT));
        CloseHandle(handle);
    }

    #[test]
    fn two_threads_wake_each_other_by_events() {
        const TIMES: usize = 20_000;
        let (there, back) = (event() as usize, event() as usize);
        let other = thread::spawn(move || {
            for _ in 0..TIMES {
                assert_eq!(wait(there as HANDLE, 20_000), Some(WAIT_OBJECT_0));
                assert_eq!(SetEvent(back as HANDLE), 1);
            }
        });
        for n in 0..TIMES {
            assert_eq!(SetEvent(there as HANDLE), 1);
            assert_eq!(wait(back as HANDLE, 20_000), Some(WAIT_OBJECT_0), "a signal was lost after {n}");
        }
        other.join().unwrap();
        for handle in [there, back] {
            assert!(kept_event(handle as HANDLE).is_some());
            CloseHandle(handle as HANDLE);
        }
    }

    #[test]
    fn an_event_set_from_outside_wakes_its_wait_and_is_the_hosts_then() {
        let handle = event() as usize;
        let sleeper = thread::spawn(move || wait(handle as HANDLE, INFINITE));
        while waiting(handle) == 0 {
            thread::yield_now();
        }
        // As a fence does, past the title's imports.
        // SAFETY: this test's event.
        unsafe { host_set_event(handle as HANDLE) };
        assert_eq!(sleeper.join().unwrap(), Some(WAIT_OBJECT_0));
        assert!(kept(handle as HANDLE).is_none());
        // One signal, taken by that wait; the next ones are the host's.
        assert_eq!(unsafe { host_wait(handle as HANDLE, 0) }, WAIT_TIMEOUT);
        assert_eq!(SetEvent(handle as HANDLE), 1);
        assert_eq!(unsafe { host_wait(handle as HANDLE, 0) }, WAIT_OBJECT_0);
        CloseHandle(handle as HANDLE);
    }

    #[test]
    fn events_that_stay_set_and_named_ones_are_the_hosts() {
        let manual = CreateEventW(ptr::null(), 1, 0, ptr::null());
        assert!(kept(manual).is_none());
        assert_eq!(SetEvent(manual), 1);
        // SAFETY: this test's event.
        assert_eq!(unsafe { (host_wait(manual, 0), host_wait(manual, 0)) }, (WAIT_OBJECT_0, WAIT_OBJECT_0));
        CloseHandle(manual);
        let named = CreateEventA(ptr::null(), 0, 0, c"larp-test-event".as_ptr().cast());
        assert!(kept(named).is_none());
        CloseHandle(named);
    }

    #[test]
    fn other_handles_and_named_semaphores_are_the_hosts() {
        let name: Vec<u16> = "larp-test-semaphore\0".encode_utf16().collect();
        let handle = CreateSemaphoreExW(ptr::null(), 1, 1, name.as_ptr(), 0, SEMAPHORE_ALL_ACCESS);
        assert!(!handle.is_null());
        assert_eq!(wait(handle, 0), None);
        // SAFETY: a wait for this test's semaphore, which has its count.
        assert_eq!(unsafe { host_wait(handle, 0) }, WAIT_OBJECT_0);
        assert_eq!(ReleaseSemaphore(handle, 1, ptr::null_mut()), 1);
        CloseHandle(handle);
        // This process and this thread, and no handle.
        for value in [-1isize, -2, 0, 5] {
            assert_eq!(wait(value as HANDLE, 0), None);
        }
    }
}
