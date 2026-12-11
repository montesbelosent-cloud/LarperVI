//! `clzero` zeroing loops done natively: where a `ZeroLoop` (`clzero; add rax,
//! 0x40; cmp rax, <limit>; jb`) first faults, the loop becomes a call to a
//! thunk of native AVX/SSE2 zeroing code, eliminating per-call `#UD` kernel
//! exceptions.
//!
//! A `ZeroLoop` is 11–16 bytes (typically 12 bytes, 16-byte aligned), so a
//! 5-byte `call rel32` followed by multi-byte NOPs fits inside its own bytes
//! and is spliced atomically via a single aligned 8- or 16-byte
//! compare-exchange (`lock cmpxchg16b`). Another thread running the code sees
//! either the original loop or the call; one that faulted mid-patch resumes at
//! the same address ([`resumes`]).
//!
//! Each thunk is registered with Windows SEH unwind metadata (`RUNTIME_FUNCTION`)
//! so stack walks and page faults inside the thunk behave identically to native
//! `clzero`. `LARP_PATCH_CLZERO=0` leaves loops emulated.

/// The switch that turns the patch off.
const SWITCH: &str = "LARP_PATCH_CLZERO";

/// Bytes of a thunk page one thunk and its unwind data take.
const SLOT: usize = 128;

/// Sites remembered (patched or refused); past this, sites stay emulated.
const SITES: usize = 64;

/// Where a thunk's parts sit in its slot, from the slot's start.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Layout {
    /// The slot's bytes: code + unwind data.
    bytes: Vec<u8>,
    /// Offset of `ret`, the last byte of code.
    ret: usize,
    /// Offset of `UNWIND_INFO` for `[0, ret)`.
    unwind: usize,
    /// Offset of `UNWIND_INFO` for `[ret, ret + 1)`.
    unwind_ret: usize,
    /// Offset of the two 12-byte `RUNTIME_FUNCTION` entries.
    functions: usize,
}

/// Builds the thunk for `clzero; add rax, 0x40; cmp rax, <limit>; jb back`.
///
/// Matches the original loop's exact register and flag contract:
/// - Executes at least one 64-byte cache-line zeroing iteration at `rax & !63`.
/// - Advances `rax` by 64 per iteration (wrapping modulo 2^64).
/// - Repeats while `rax < limit` (unsigned `jb`).
/// - Preserves every register other than `rax` (including `ymm0`/`xmm0` and the
///   scratch GPR) and leaves `RFLAGS` set by the final `cmp rax, <limit>`.
///
/// Refuses `limit == 0` (`rax`, nonsensical) or `limit == 4` (`rsp`, shifted by
/// the thunk's own prologue).
fn layout(limit: usize, use_avx: bool) -> Option<Layout> {
    if limit == 0 || limit == 4 || limit > 15 {
        return None;
    }
    // Scratch GPR S: RCX (1) unless limit is RCX, in which case RDX (2).
    let s: u8 = if limit == 1 { 2 } else { 1 };
    let l = limit as u8;
    let mut code = Vec::with_capacity(SLOT);

    let (stack_alloc, alloc_code): (u8, u8) = if use_avx {
        // 32 bytes for ymm0 + 8 bytes for scratch GPR = 40 bytes.
        // UWOP_ALLOC_SMALL: (40 - 8) / 8 = 4 -> op_info = 4, code = 2 -> 0x42.
        (40, 0x42)
    } else {
        // 16 bytes for xmm0 + 8 bytes for scratch GPR = 24 bytes.
        // UWOP_ALLOC_SMALL: (24 - 8) / 8 = 2 -> op_info = 2, code = 2 -> 0x22.
        (24, 0x22)
    };
    let s_off = stack_alloc - 8;

    // Prolog (5 bytes): `lea rsp, [rsp - stack_alloc]` (preserves RFLAGS).
    code.extend_from_slice(&[0x48, 0x8D, 0x64, 0x24, (-(stack_alloc as i8)) as u8]);
    // `mov [rsp + s_off], S` (5 bytes).
    code.extend_from_slice(&[0x48, 0x89, 0x44 | (s << 3), 0x24, s_off]);

    if use_avx {
        // `vmovdqu [rsp], ymm0` (5 bytes).
        code.extend_from_slice(&[0xC5, 0xFE, 0x7F, 0x04, 0x24]);
        // `vpxor xmm0, xmm0, xmm0` (4 bytes; zeroes full ymm0).
        code.extend_from_slice(&[0xC5, 0xF9, 0xEF, 0xC0]);
    } else {
        // `movdqu [rsp], xmm0` (5 bytes).
        code.extend_from_slice(&[0xF3, 0x0F, 0x7F, 0x04, 0x24]);
        // `pxor xmm0, xmm0` (4 bytes).
        code.extend_from_slice(&[0x66, 0x0F, 0xEF, 0xC0]);
    }

    // `mov S, rax` (3 bytes).
    code.extend_from_slice(&[0x48, 0x89, 0xC0 | s]);
    // `and S, -64` (4 bytes): align base line down to 64 bytes; `(rax+64)&!63 == (rax&!63)+64`.
    code.extend_from_slice(&[0x48, 0x83, 0xE0 | s, 0xC0]);

    let loop_start = code.len();
    if use_avx {
        // `vmovdqa [S], ymm0` (4 bytes).
        code.extend_from_slice(&[0xC5, 0xFD, 0x7F, s]);
        // `vmovdqa [S + 32], ymm0` (5 bytes).
        code.extend_from_slice(&[0xC5, 0xFD, 0x7F, 0x40 | s, 0x20]);
    } else {
        // 4 x `movdqa [S + 0/16/32/48], xmm0`.
        code.extend_from_slice(&[0x66, 0x0F, 0x7F, s]);
        code.extend_from_slice(&[0x66, 0x0F, 0x7F, 0x40 | s, 0x10]);
        code.extend_from_slice(&[0x66, 0x0F, 0x7F, 0x40 | s, 0x20]);
        code.extend_from_slice(&[0x66, 0x0F, 0x7F, 0x40 | s, 0x30]);
    }
    // `add S, 64` (4 bytes).
    code.extend_from_slice(&[0x48, 0x83, 0xC0 | s, 0x40]);
    // `add rax, 64` (4 bytes).
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x40]);
    // `cmp rax, <limit>` (3 bytes): REX.W (+ REX.R if limit >= 8), 0x39, ModRM(11, limit&7, 0).
    let cmp_rex = 0x48 | ((l >> 3) << 2);
    let cmp_modrm = 0xC0 | ((l & 7) << 3);
    code.extend_from_slice(&[cmp_rex, 0x39, cmp_modrm]);
    // `jb loop_start` (2 bytes).
    let jb_rel = i8::try_from(loop_start as isize - (code.len() as isize + 2)).ok()?;
    code.extend_from_slice(&[0x72, jb_rel as u8]);

    // Epilog: none of these instructions alter RFLAGS, so the final `cmp`'s flags survive `ret`.
    if use_avx {
        // `vmovdqu ymm0, [rsp]` (5 bytes).
        code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x04, 0x24]);
    } else {
        // `movdqu xmm0, [rsp]` (5 bytes).
        code.extend_from_slice(&[0xF3, 0x0F, 0x6F, 0x04, 0x24]);
    }
    // `mov S, [rsp + s_off]` (5 bytes).
    code.extend_from_slice(&[0x48, 0x8B, 0x44 | (s << 3), 0x24, s_off]);
    // `lea rsp, [rsp + stack_alloc]` (5 bytes).
    code.extend_from_slice(&[0x48, 0x8D, 0x64, 0x24, stack_alloc]);
    let ret = code.len();
    code.push(0xC3);

    // Align unwind info to 4 bytes.
    code.resize(code.len().next_multiple_of(4), 0xCC);
    let unwind = code.len();
    // UNWIND_INFO v1: prolog length 5, 1 unwind code (padded to 2), UWOP_ALLOC_SMALL at offset 5.
    code.extend_from_slice(&[0x01, 5, 1, 0, 5, alloc_code, 0, 0]);
    let unwind_ret = code.len();
    code.extend_from_slice(&[0x01, 0, 0, 0]);
    let functions = code.len();
    (functions + 2 * 12 <= SLOT).then_some(Layout {
        bytes: code,
        ret,
        unwind,
        unwind_ret,
        functions,
    })
}

/// Appends standard multi-byte NOPs totaling `rem` bytes (`0..=11`).
fn push_nops(out: &mut [u8], mut offset: usize, mut rem: usize) {
    const NOPS: [&[u8]; 10] = [
        &[],
        &[0x90],
        &[0x66, 0x90],
        &[0x0F, 0x1F, 0x00],
        &[0x0F, 0x1F, 0x40, 0x00],
        &[0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
        &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    ];
    while rem > 0 {
        let take = rem.min(9);
        out[offset..offset + take].copy_from_slice(NOPS[take]);
        offset += take;
        rem -= take;
    }
}

/// The replacement bytes for a `ZeroLoop` of `n` bytes (`5..=16`):
/// `call rel32` to the thunk followed by multi-byte NOPs covering the rest.
fn site_bytes(rel: i32, n: usize) -> Option<[u8; 16]> {
    if !(5..=16).contains(&n) {
        return None;
    }
    let mut new = [0u8; 16];
    new[0] = 0xE8;
    new[1..5].copy_from_slice(&rel.to_le_bytes());
    push_nops(&mut new, 5, n - 5);
    Some(new)
}

/// The naturally aligned 8 or 16 bytes holding `n` bytes at `at`: `(start, width)`.
fn span(at: u64, n: usize) -> Option<(u64, usize)> {
    [8usize, 16].into_iter().find_map(|width| {
        let start = at & !(width as u64 - 1);
        (at + n as u64 <= start + width as u64).then_some((start, width))
    })
}

#[cfg(windows)]
pub(super) use host::{configure, patch, resumes};

#[cfg(windows)]
mod host {
    use super::{Layout, SITES, SLOT, SWITCH, layout, site_bytes, span};
    use std::sync::atomic::{
        AtomicBool, AtomicU64,
        Ordering::{Acquire, Relaxed, Release},
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        FlushInstructionCache, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0,
        RtlAddFunctionTable,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_IMAGE, MEM_RELEASE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, VirtualFree, VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    struct Pool {
        page: AtomicU64,
        used: AtomicU64,
    }

    impl Pool {
        const fn new() -> Self {
            Self {
                page: AtomicU64::new(0),
                used: AtomicU64::new(0),
            }
        }

        unsafe fn place(&self, at: u64, slot: &Layout) -> Result<u64, &'static str> {
            let reach = |page: u64| page.abs_diff(at) < (1u64 << 31) - 4096;
            let mut page = self.page.load(Relaxed);
            let mut used = self.used.load(Relaxed) as usize;
            let fresh_page = page == 0 || !reach(page) || used + SLOT > 4096;
            if fresh_page {
                let fresh = crate::tls::near_block(at as usize & !0xFFFF, 0x1_0000, 4096)
                    .map_err(|_| "no free page near it")?;
                page = fresh as u64;
                used = 0;
            }
            let thunk = page + used as u64;
            let rva = |offset: usize| (thunk - page) as u32 + offset as u32;
            let entry = |begin: usize, end: usize, unwind: usize| IMAGE_RUNTIME_FUNCTION_ENTRY {
                BeginAddress: rva(begin),
                EndAddress: rva(end),
                Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                    UnwindInfoAddress: rva(unwind),
                },
            };
            let table = [
                entry(0, slot.ret, slot.unwind),
                entry(slot.ret, slot.ret + 1, slot.unwind_ret),
            ];
            let functions = (thunk + slot.functions as u64) as *mut IMAGE_RUNTIME_FUNCTION_ENTRY;
            let mut was = 0;
            unsafe {
                if !fresh_page
                    && VirtualProtect(page as _, 4096, PAGE_EXECUTE_READWRITE, &mut was) == 0
                {
                    return Err("its thunk page cannot be written");
                }
                std::ptr::copy_nonoverlapping(
                    slot.bytes.as_ptr(),
                    thunk as *mut u8,
                    slot.bytes.len(),
                );
                std::ptr::copy_nonoverlapping(table.as_ptr(), functions, 2);
                if VirtualProtect(page as _, 4096, PAGE_EXECUTE_READ, &mut was) == 0 && fresh_page {
                    VirtualFree(page as _, 0, MEM_RELEASE);
                    return Err("its thunk page cannot be made executable");
                }
                FlushInstructionCache(GetCurrentProcess(), thunk as _, SLOT);
            }
            if fresh_page {
                self.page.store(page, Relaxed);
            }
            self.used.store((used + SLOT) as u64, Relaxed);
            if !unsafe { RtlAddFunctionTable(functions, 2, page) } {
                return Err("its unwind data was refused");
            }
            Ok(thunk)
        }
    }

    static ON: AtomicBool = AtomicBool::new(false);
    static TRIED: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
    static POOL: Pool = Pool::new();
    static PATCHED_COUNT: AtomicU64 = AtomicU64::new(0);

    pub(in super::super) fn configure() {
        use std::arch::x86_64::__cpuid;
        // CPUID 8000_0008h EBX bit 0: CLZERO.
        let has_clzero =
            __cpuid(0x8000_0000).eax >= 0x8000_0008 && __cpuid(0x8000_0008).ebx & 1 != 0;
        if has_clzero {
            return;
        }
        let on = std::env::var_os(SWITCH).is_none() || larp_core::switch::on(SWITCH);
        ON.store(on, Relaxed);
        if on {
            let mode = if std::arch::is_x86_feature_detected!("avx") {
                "AVX"
            } else {
                "SSE2"
            };
            tracing::info!(
                "console instructions: clzero loops patched to native {mode} thunks where they fault ({SWITCH}=0 emulates them each time)"
            );
        }
    }

    fn tried(at: u64) -> Option<bool> {
        if at == 0 {
            return None;
        }
        TRIED
            .iter()
            .map(|s| s.load(Acquire))
            .find(|&v| v != 0 && v >> 1 == at)
            .map(|v| v & 1 == 1)
    }

    fn has_free_slot() -> bool {
        TRIED.iter().any(|s| s.load(Acquire) == 0)
    }

    fn remember(at: u64, patched: bool) -> bool {
        if at == 0 {
            return false;
        }
        let value = at << 1 | u64::from(patched);
        let mut free: Option<&AtomicU64> = None;
        for slot in &TRIED {
            let cur = slot.load(Acquire);
            if cur == 0 {
                if free.is_none() {
                    free = Some(slot);
                }
            } else if cur >> 1 == at {
                slot.store(value, Release);
                return true;
            }
        }
        let Some(slot) = free else {
            return false;
        };
        slot.store(value, Release);
        true
    }

    fn forget_patch(at: u64) {
        if at == 0 {
            return;
        }
        for s in &TRIED {
            let _ = s.compare_exchange(at << 1 | 1, at << 1, Release, Relaxed);
        }
    }

    pub(in super::super) fn resumes(at: u64) -> bool {
        ON.load(Relaxed) && tried(at) == Some(true)
    }

    pub(in super::super) unsafe fn patch(at: u64, next: u64, limit: usize) {
        if !ON.load(Relaxed) || tried(at).is_some() || !has_free_slot() {
            return;
        }
        if super::super::REPLACING.swap(true, Acquire) {
            return;
        }
        if tried(at).is_none() && has_free_slot() {
            match unsafe { replace(at, next, limit) } {
                Ok(()) => {
                    let total = PATCHED_COUNT.fetch_add(1, Relaxed) + 1;
                    tracing::info!(
                        at = format_args!("{at:#x}"),
                        len = next.wrapping_sub(at),
                        limit,
                        total,
                        "console instruction: clzero loop patched to native thunk"
                    );
                }
                Err(why) => {
                    remember(at, false);
                    tracing::debug!(
                        at = format_args!("{at:#x}"),
                        "console instruction: clzero loop left to emulation: {why}"
                    );
                }
            }
        }
        super::super::REPLACING.store(false, Release);
    }

    unsafe fn replace(at: u64, next: u64, limit: usize) -> Result<(), &'static str> {
        let n = next.wrapping_sub(at) as usize;
        if !(5..=16).contains(&n) {
            return Err("loop length not 5..=16 bytes");
        }
        let (start, width) = span(at, n).ok_or("loop crosses a 16-byte boundary")?;
        if width == 16 && !std::arch::is_x86_feature_detected!("cmpxchg16b") {
            return Err("no 16-byte compare-exchange");
        }
        if !in_image_code(at) {
            return Err("not code of a mapped image");
        }
        let use_avx = std::arch::is_x86_feature_detected!("avx");
        let slot = layout(limit, use_avx).ok_or("unsupported limit register")?;
        if !has_free_slot() {
            return Err("no slot left to remember it");
        }
        let thunk = unsafe { POOL.place(at, &slot) }?;
        let rel =
            i32::try_from(thunk as i64 - (at as i64 + 5)).map_err(|_| "its thunk out of reach")?;
        let new = site_bytes(rel, n).ok_or("unsupported loop length")?;
        let mut old = [0u8; 16];
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, old.as_mut_ptr(), n) };
        if !remember(at, true) {
            return Err("no slot left to remember it");
        }
        let written =
            unsafe { exchange(start, width, (at - start) as usize, &old[..n], &new[..n]) };
        if written.is_err() {
            forget_patch(at);
        }
        written
    }

    fn in_image_code(at: u64) -> bool {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQuery(
                at as *const _,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        got != 0
            && info.Type == MEM_IMAGE
            && matches!(
                info.Protect & 0xFF,
                PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
            )
    }

    unsafe fn exchange(
        start: u64,
        width: usize,
        offset: usize,
        old: &[u8],
        new: &[u8],
    ) -> Result<(), &'static str> {
        use std::sync::atomic::Ordering::SeqCst;
        let word = start as *mut u8;
        let mut was = 0;
        if unsafe { VirtualProtect(word.cast(), width, PAGE_EXECUTE_READWRITE, &mut was) } == 0 {
            return Err("its protection cannot be changed");
        }
        let swap = |now: u128, next: u128| -> u128 {
            if width == 8 {
                let cell = unsafe { AtomicU64::from_ptr(word.cast()) };
                u128::from(
                    cell.compare_exchange(now as u64, next as u64, SeqCst, SeqCst)
                        .unwrap_or_else(|v| v),
                )
            } else {
                unsafe { std::arch::x86_64::cmpxchg16b(word.cast(), now, next, SeqCst, SeqCst) }
            }
        };
        let now = swap(0, 0);
        let mut bytes = now.to_le_bytes();
        let result = if bytes[offset..offset + old.len()] != *old {
            Err("its bytes are not the loop's")
        } else {
            bytes[offset..offset + new.len()].copy_from_slice(new);
            if swap(now, u128::from_le_bytes(bytes)) == now {
                Ok(())
            } else {
                Err("its bytes changed meanwhile")
            }
        };
        unsafe {
            VirtualProtect(word.cast(), width, was, &mut was);
            FlushInstructionCache(GetCurrentProcess(), word.cast(), width);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::{SLOT, layout, site_bytes, span};
    use iced_x86::{Code, Decoder, DecoderError, DecoderOptions, Register};

    const GPRS: [Register; 16] = [
        Register::RAX,
        Register::RCX,
        Register::RDX,
        Register::RBX,
        Register::RSP,
        Register::RBP,
        Register::RSI,
        Register::RDI,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
        Register::R12,
        Register::R13,
        Register::R14,
        Register::R15,
    ];

    #[test]
    fn generated_thunks_decode_cleanly_for_all_valid_limit_regs() {
        assert!(layout(0, true).is_none());
        assert!(layout(4, true).is_none());
        assert!(layout(16, true).is_none());
        for use_avx in [false, true] {
            for limit in 1..16 {
                if limit == 4 {
                    continue;
                }
                let slot = layout(limit, use_avx).expect("valid thunk");
                assert!(slot.functions + 24 <= SLOT);
                let code = &slot.bytes[..=slot.ret];
                let mut dec = Decoder::with_ip(64, code, 0x1000, DecoderOptions::NONE);
                let mut insns = Vec::new();
                while dec.can_decode() {
                    let ins = dec.decode();
                    assert_eq!(dec.last_error(), DecoderError::None, "limit={limit} avx={use_avx}");
                    insns.push(ins);
                }
                assert_eq!(insns.last().unwrap().code(), Code::Retnq);
                // Verify cmp rax, <limit> and jb loop target.
                let cmp = insns
                    .iter()
                    .find(|i| i.code() == Code::Cmp_rm64_r64)
                    .expect("cmp instruction");
                assert_eq!(cmp.op0_register(), Register::RAX);
                assert_eq!(cmp.op1_register(), GPRS[limit]);
                let jb = insns
                    .iter()
                    .find(|i| i.code() == Code::Jb_rel8_64)
                    .expect("jb instruction");
                let target = jb.near_branch_target();
                let loop_ins = insns.iter().find(|i| i.ip() == target).expect("jb target");
                assert!(
                    matches!(
                        loop_ins.code(),
                        Code::VEX_Vmovdqa_ymmm256_ymm | Code::Movdqa_xmmm128_xmm
                    ),
                    "unexpected loop start {:?} for limit={limit} avx={use_avx}",
                    loop_ins.code()
                );
            }
        }
    }

    #[test]
    fn site_bytes_decodes_to_call_plus_nops() {
        for n in 5..=16 {
            let bytes = site_bytes(0x1234, n).expect("valid site length");
            let mut dec = Decoder::with_ip(64, &bytes[..n], 0x1000, DecoderOptions::NONE);
            let call = dec.decode();
            assert_eq!(call.code(), Code::Call_rel32_64);
            assert_eq!(call.len(), 5);
            while dec.can_decode() {
                let nop = dec.decode();
                assert_eq!(dec.last_error(), DecoderError::None);
                assert!(matches!(
                    nop.code(),
                    Code::Nopd | Code::Nopw | Code::Nop_rm16 | Code::Nop_rm32 | Code::Nop_rm64
                ));
            }
            assert_eq!(dec.ip(), 0x1000 + n as u64);
        }
        assert_eq!(span(0x144e8aa70, 12), Some((0x144e8aa70, 16)));
        assert_eq!(span(0x144e8aa90, 12), Some((0x144e8aa90, 16)));
    }
}
