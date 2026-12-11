//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub mod opt;
mod pairs;

/// Fast, deterministic non-cryptographic hasher (FxHash) for internal lookup
/// tables that are never iterated (so output ordering never depends on hashes).
#[derive(Default)]
pub(super) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    pub(super) fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().expect("8 bytes"));
            self.add(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().expect("4 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().expect("2 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
}

pub(super) type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    Float,
    Half,
    Double,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Func(Ty, Vec<Ty>),
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory or internal state).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
    /// With `init`: a mutable, invocation-private variable rather than a constant table.
    mutable: bool,
    /// A single scalar state shared by the two console lanes in a lane-paired host thread.
    lane_pair_shared: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
    Int(i64),
    Half(u16),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    FpTrunc = 7,
    FpExt = 8,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    // FALSE and TRUE are not emitted: WARP removes its device on them (and
    // DXC folds them away), so constant compares lower as constants.
    #[allow(dead_code)]
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    // Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
    // lowers as OLT | OGT instead.
    #[allow(dead_code)]
    pub const ONE: u8 = 6;
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    #[allow(dead_code)]
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

#[derive(Debug, Clone)]
enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
struct Inst {
    ty: Ty,
    op: Op,
    /// When true, this float binary op must stay flagless/precise (no fast-math
    /// flags in bitcode) even under `LARP_FAST_MATH=1` (e.g. `f16_bits_rne`).
    precise: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: FxHashMap<TypeDef, u32>,
    /// Cached primitive type ids, populated on first insertion so `types` order
    /// is unchanged while hot queries (`i32`, `bool`, `void`, `f32`) avoid hashing.
    ty_void: Option<Ty>,
    ty_i1: Option<Ty>,
    ty_i8: Option<Ty>,
    ty_i32: Option<Ty>,
    ty_f32: Option<Ty>,
    consts: Vec<(Ty, Const)>,
    const_ids: FxHashMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: FxHashMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    /// Block created by `Lower::abort_block` (`LOOP_LIMIT` / `LARP_SHADER_LOOP_BUDGET`),
    /// which aborts a runaway loop rather than completing a normal invocation pass.
    pub(crate) loop_abort_block: Option<usize>,
}

impl Module {
    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = Ty(self.types.len() as u32);
        match def {
            TypeDef::Void => self.ty_void = Some(t),
            TypeDef::Int(1) => self.ty_i1 = Some(t),
            TypeDef::Int(8) => self.ty_i8 = Some(t),
            TypeDef::Int(32) => self.ty_i32 = Some(t),
            TypeDef::Float => self.ty_f32 = Some(t),
            _ => {}
        }
        self.types.push(def.clone());
        self.type_ids.insert(def, t.0);
        t
    }

    pub fn void(&mut self) -> Ty {
        if let Some(t) = self.ty_void {
            return t;
        }
        self.ty(TypeDef::Void)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        match bits {
            1 => {
                if let Some(t) = self.ty_i1 {
                    return t;
                }
            }
            8 => {
                if let Some(t) = self.ty_i8 {
                    return t;
                }
            }
            32 => {
                if let Some(t) = self.ty_i32 {
                    return t;
                }
            }
            _ => {}
        }
        self.ty(TypeDef::Int(bits))
    }
    pub fn half(&mut self) -> Ty {
        self.ty(TypeDef::Half)
    }

    pub fn float(&mut self) -> Ty {
        if let Some(t) = self.ty_f32 {
            return t;
        }
        self.ty(TypeDef::Float)
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        let key = (ty, c);
        if let Some(&i) = self.const_ids.get(&key) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push(key.clone());
        self.const_ids.insert(key, i);
        V::Const(i)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f16(&mut self, bits: u16) -> V {
        let t = self.half();
        self.constant(t, Const::Half(bits))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// Extracts the `u32` value of a 32-bit integer constant `v`.
    pub(crate) fn i32_k(&self, v: V) -> Option<u32> {
        match v {
            V::Const(i) => {
                let (ty, c) = &self.consts[i as usize];
                match (&self.types[ty.0 as usize], c) {
                    (TypeDef::Int(32), Const::Int(x)) => Some(*x as u32),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Evaluates a small tree of constant 32-bit integer arithmetic (e.g. `1 & 31`
    /// emitted by un-folded shift masks prior to `opt.rs` constant folding).
    fn eval_i32_k(&self, v: V, depth: u8) -> Option<u32> {
        if let Some(k) = self.i32_k(v) {
            return Some(k);
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(id) = v else { return None };
        match self.insts[id as usize].op {
            Op::Bin(op, a, b) => {
                let (ka, kb) = (self.eval_i32_k(a, depth - 1)?, self.eval_i32_k(b, depth - 1)?);
                match op {
                    Bin::Add => Some(ka.wrapping_add(kb)),
                    Bin::Sub => Some(ka.wrapping_sub(kb)),
                    Bin::Mul => Some(ka.wrapping_mul(kb)),
                    Bin::And => Some(ka & kb),
                    Bin::Or => Some(ka | kb),
                    Bin::Xor => Some(ka ^ kb),
                    Bin::Shl if kb < 32 => Some(ka.wrapping_shl(kb)),
                    Bin::LShr if kb < 32 => Some(ka.wrapping_shr(kb)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Conservative 4-bit residue mask of `v % 4`: bit `r` (`0..=3`) is set when
    /// `v % 4 == r` is possible. Values in `zero_mod4` are known multiples of 4
    /// (such as raw-buffer `SLOT_SHIFTS` dwords, always `0 | 4 | 8 | 12`).
    pub(crate) fn mod4_mask(&self, v: V, zero_mod4: &std::collections::HashSet<V>) -> u8 {
        self.mod4_mask_depth(v, zero_mod4, 10)
    }

    fn mod4_mask_depth(&self, v: V, zero_mod4: &std::collections::HashSet<V>, depth: u8) -> u8 {
        if let Some(k) = self.i32_k(v) {
            return 1u8 << (k & 3);
        }
        if zero_mod4.contains(&v) {
            return 0b0001;
        }
        if depth == 0 {
            return 0b1111;
        }
        let V::Inst(id) = v else {
            return 0b1111;
        };
        let convolve = |ma: u8, mb: u8, f: fn(u8, u8) -> u8| -> u8 {
            let mut out = 0u8;
            for ra in 0..4u8 {
                if ma & (1 << ra) == 0 {
                    continue;
                }
                for rb in 0..4u8 {
                    if mb & (1 << rb) == 0 {
                        continue;
                    }
                    out |= 1 << (f(ra, rb) & 3);
                }
            }
            out
        };
        match &self.insts[id as usize].op {
            Op::Bin(op, a, b) => match op {
                Bin::Add => {
                    let (ma, mb) = (
                        self.mod4_mask_depth(*a, zero_mod4, depth - 1),
                        self.mod4_mask_depth(*b, zero_mod4, depth - 1),
                    );
                    convolve(ma, mb, |x, y| x.wrapping_add(y))
                }
                Bin::Sub => {
                    let (ma, mb) = (
                        self.mod4_mask_depth(*a, zero_mod4, depth - 1),
                        self.mod4_mask_depth(*b, zero_mod4, depth - 1),
                    );
                    convolve(ma, mb, |x, y| x.wrapping_add(4 - y))
                }
                Bin::Mul => {
                    let (ma, mb) = (
                        self.mod4_mask_depth(*a, zero_mod4, depth - 1),
                        self.mod4_mask_depth(*b, zero_mod4, depth - 1),
                    );
                    convolve(ma, mb, |x, y| x * y)
                }
                Bin::And => {
                    let (ma, mb) = (
                        self.mod4_mask_depth(*a, zero_mod4, depth - 1),
                        self.mod4_mask_depth(*b, zero_mod4, depth - 1),
                    );
                    convolve(ma, mb, |x, y| x & y)
                }
                Bin::Or => {
                    let (ma, mb) = (
                        self.mod4_mask_depth(*a, zero_mod4, depth - 1),
                        self.mod4_mask_depth(*b, zero_mod4, depth - 1),
                    );
                    convolve(ma, mb, |x, y| x | y)
                }
                Bin::Xor => {
                    let (ma, mb) = (
                        self.mod4_mask_depth(*a, zero_mod4, depth - 1),
                        self.mod4_mask_depth(*b, zero_mod4, depth - 1),
                    );
                    convolve(ma, mb, |x, y| x ^ y)
                }
                Bin::Shl => match self.eval_i32_k(*b, 4) {
                    Some(0) => self.mod4_mask_depth(*a, zero_mod4, depth - 1),
                    Some(1) => {
                        let ma = self.mod4_mask_depth(*a, zero_mod4, depth - 1);
                        let mut out = 0u8;
                        if ma & 0b0101 != 0 {
                            out |= 0b0001;
                        }
                        if ma & 0b1010 != 0 {
                            out |= 0b0100;
                        }
                        out
                    }
                    Some(sh) if sh < 32 => 0b0001,
                    _ => 0b1111,
                },
                _ => 0b1111,
            },
            Op::Select(_, t, f) => {
                self.mod4_mask_depth(*t, zero_mod4, depth - 1)
                    | self.mod4_mask_depth(*f, zero_mod4, depth - 1)
            }
            Op::Call(fid, args) => {
                if self.funcs[*fid as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && matches!(self.i32_k(args[0]), Some(37..=40))
                {
                    self.mod4_mask_depth(args[1], zero_mod4, depth - 1)
                        | self.mod4_mask_depth(args[2], zero_mod4, depth - 1)
                } else {
                    0b1111
                }
            }
            _ => 0b1111,
        }
    }

    /// The value of an f32 constant (unwrapping `bitcast` from `i32`); `None` for anything else.
    pub fn float_k(&self, mut v: V) -> Option<f32> {
        loop {
            match v {
                V::Const(i) => {
                    return match self.consts[i as usize].1 {
                        Const::Float(bits) => Some(f32::from_bits(bits)),
                        Const::Int(bits)
                            if matches!(self.types[self.consts[i as usize].0.0 as usize], TypeDef::Int(32)) =>
                        {
                            Some(f32::from_bits(bits as u32))
                        }
                        _ => None,
                    };
                }
                V::Inst(i) => match self.insts[i as usize].op {
                    Op::Cast(Cast::Bitcast, inner) => v = inner,
                    _ => return None,
                },
                _ => return None,
            }
        }
    }

    /// Sound upper bound on the unsigned 32-bit value of `v` (never
    /// underestimates; returns `u32::MAX` when unknown or `depth == 0`).
    pub fn known_u32_max(&self, v: V, depth: u32) -> u32 {
        let mut visiting = Vec::new();
        self.known_u32_max_inner(v, depth, &mut visiting)
    }

    fn known_u32_max_inner(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> u32 {
        if let Some((bits, k)) = self.int_k(v) {
            return if bits <= 32 { k as u32 } else { u32::MAX };
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(idx) = v else {
            return u32::MAX;
        };
        let TypeDef::Int(bits) = self.types[self.insts[idx as usize].ty.0 as usize] else {
            return u32::MAX;
        };
        if bits > 32 {
            return u32::MAX;
        }
        let type_max = if bits < 32 { (1u32 << bits) - 1 } else { u32::MAX };
        let next = depth - 1;
        let bound = match &self.insts[idx as usize].op {
            Op::Cast(Cast::ZExt, x) => match self.types[self.type_of(*x).0 as usize] {
                TypeDef::Int(b) if b < 32 => {
                    let bits_max = (1u32 << b) - 1;
                    self.known_u32_max_inner(*x, next, visiting).min(bits_max)
                }
                TypeDef::Int(32) => self.known_u32_max_inner(*x, next, visiting),
                _ => type_max,
            },
            Op::Cast(Cast::Trunc, x) => self.known_u32_max_inner(*x, next, visiting),
            Op::Bin(Bin::And, x, y) => self
                .known_u32_max_inner(*x, next, visiting)
                .min(self.known_u32_max_inner(*y, next, visiting)),
            Op::Bin(Bin::LShr, x, y) => match self.int_k(*y) {
                Some((_, s)) if s < u64::from(bits) => {
                    self.known_u32_max_inner(*x, next, visiting).min(type_max) >> (s as u32)
                }
                Some(_) => type_max,
                None => self.known_u32_max_inner(*x, next, visiting),
            },
            Op::Bin(Bin::Shl, x, y) => match self.int_k(*y) {
                Some((_, s)) if s < u64::from(bits) => {
                    let shifted = u64::from(self.known_u32_max_inner(*x, next, visiting)) << s;
                    if shifted <= u64::from(type_max) {
                        shifted as u32
                    } else {
                        type_max & !((1u32 << (s as u32)) - 1)
                    }
                }
                _ => type_max,
            },
            Op::Bin(Bin::Add, x, y) => {
                let sum = u64::from(self.known_u32_max_inner(*x, next, visiting))
                    + u64::from(self.known_u32_max_inner(*y, next, visiting));
                if sum <= u64::from(type_max) {
                    sum as u32
                } else {
                    type_max
                }
            }
            Op::Bin(Bin::Sub, x, y) => {
                if self.int_k(*y).is_some_and(|(_, k)| k == 0) {
                    self.known_u32_max_inner(*x, next, visiting)
                } else if self.int_k(*y).is_some_and(|(_, k)| k == 1)
                    && let V::Inst(sx) = *x
                    && let Op::Bin(Bin::Shl, one, w) = self.insts[sx as usize].op
                    && self.int_k(one).is_some_and(|(_, k)| k == 1)
                {
                    let mw = self.known_u32_max_inner(w, next, visiting);
                    if mw < bits {
                        (1u32 << mw) - 1
                    } else {
                        type_max
                    }
                } else {
                    type_max
                }
            }
            Op::Bin(Bin::Mul, x, y) => {
                let prod = u64::from(self.known_u32_max_inner(*x, next, visiting))
                    * u64::from(self.known_u32_max_inner(*y, next, visiting));
                if prod <= u64::from(type_max) {
                    prod as u32
                } else {
                    type_max
                }
            }
            Op::Bin(Bin::Or, x, y) => {
                let ma = self.known_u32_max_inner(*x, next, visiting);
                let mb = self.known_u32_max_inner(*y, next, visiting);
                if ma == 0 {
                    mb
                } else if mb == 0 {
                    ma
                } else {
                    u32::MAX >> (ma | mb).leading_zeros()
                }
            }
            Op::Bin(Bin::UDiv, x, y) => match self.int_k(*y) {
                Some((_, d)) if d > 0 && d <= u64::from(type_max) => {
                    self.known_u32_max_inner(*x, next, visiting) / (d as u32)
                }
                _ => type_max,
            },
            Op::Bin(Bin::URem, _, y) => match self.int_k(*y) {
                Some((_, d)) if d > 0 && d <= u64::from(type_max) => (d as u32) - 1,
                _ => type_max,
            },
            Op::Select(cond, x, y) => {
                if let Some((1, k)) = self.int_k(*cond) {
                    if k != 0 {
                        self.known_u32_max_inner(*x, next, visiting)
                    } else {
                        self.known_u32_max_inner(*y, next, visiting)
                    }
                } else if let V::Inst(ci) = *cond
                    && let Op::Cmp(p, ca, cb) = self.insts[ci as usize].op
                    && let Some((cb_bits, k)) = self.int_k(cb)
                    && cb_bits <= 32
                    && matches!(self.types[self.type_of(ca).0 as usize], TypeDef::Int(ab) if ab <= 32)
                    && self.known_u32_max_inner(ca, next, visiting) < k as u32
                {
                    match p {
                        pred::IUGE => self.known_u32_max_inner(*y, next, visiting),
                        pred::IULT => self.known_u32_max_inner(*x, next, visiting),
                        _ => self
                            .known_u32_max_inner(*x, next, visiting)
                            .max(self.known_u32_max_inner(*y, next, visiting)),
                    }
                } else {
                    self.known_u32_max_inner(*x, next, visiting)
                        .max(self.known_u32_max_inner(*y, next, visiting))
                }
            }
            Op::Phi(inc) => {
                if inc.is_empty() || visiting.contains(&idx) {
                    return type_max;
                }
                visiting.push(idx);
                let mut best = 0u32;
                for &(val, _) in inc {
                    best = best.max(self.known_u32_max_inner(val, next, visiting));
                    if best >= type_max {
                        break;
                    }
                }
                visiting.pop();
                best
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.binary.i32" && args.len() == 3 {
                    match self.int_value(args[0]) {
                        // UMin (40): min of both bounds.
                        Some(40) => self
                            .known_u32_max_inner(args[1], next, visiting)
                            .min(self.known_u32_max_inner(args[2], next, visiting)),
                        // UMax (39): max of both bounds.
                        Some(39) => self
                            .known_u32_max_inner(args[1], next, visiting)
                            .max(self.known_u32_max_inner(args[2], next, visiting)),
                        _ => type_max,
                    }
                } else if name == "dx.op.tertiary.i32"
                    && args.len() == 4
                    && self.int_value(args[0]) == Some(51)
                {
                    // Ubfe (51): unsigned bitfield extract of `width` bits.
                    match self.int_k(args[1]) {
                        Some((_, 0)) => 0,
                        Some((_, w)) if w < 32 => (1u32 << (w as u32)) - 1,
                        _ => type_max,
                    }
                } else if (name == "dx.op.flattenedThreadIdInGroup.i32"
                    || name == "dx.op.flattenedThreadIdInGroup")
                    && args.first().and_then(|&a| self.int_value(a)) == Some(96)
                {
                    1023
                } else if (name == "dx.op.threadIdInGroup.i32" || name == "dx.op.threadIdInGroup")
                    && args.first().and_then(|&a| self.int_value(a)) == Some(95)
                {
                    1023
                } else if name == "dx.op.waveGetLaneIndex"
                    && args.first().and_then(|&a| self.int_value(a)) == Some(111)
                {
                    127
                } else if name == "dx.op.unaryBits.i32"
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(31)
                {
                    // Countbits (31): popcount of a 32-bit integer is in 0..=32.
                    32
                } else {
                    type_max
                }
            }
            _ => type_max,
        };
        bound.min(type_max)
    }

    /// Provable power-of-2 byte alignment of an integer value `v`, capped at 16
    /// (returns one of `1, 2, 4, 8, 16`).
    pub(crate) fn known_align(&self, v: V, depth: u32) -> u32 {
        let mut visiting = Vec::new();
        self.known_align_inner(v, depth, &mut visiting)
    }

    fn known_align_inner(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> u32 {
        if let Some((_, k)) = self.int_k(v) {
            return if k == 0 {
                16
            } else {
                1u32 << k.trailing_zeros().min(4)
            };
        }
        if depth == 0 {
            return 1;
        }
        let V::Inst(idx) = v else {
            return 1;
        };
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Bin(Bin::Shl, x, y) => match self.int_k(*y) {
                Some((_, s)) => {
                    let s = (s.min(4)) as u32;
                    let base = self.known_align_inner(*x, next, visiting);
                    (base << s).min(16)
                }
                None => self.known_align_inner(*x, next, visiting),
            },
            Op::Bin(Bin::And, x, y) => self
                .known_align_inner(*x, next, visiting)
                .max(self.known_align_inner(*y, next, visiting)),
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, x, y) => self
                .known_align_inner(*x, next, visiting)
                .min(self.known_align_inner(*y, next, visiting)),
            Op::Bin(Bin::Mul, x, y) => {
                let a = self.known_align_inner(*x, next, visiting);
                let b = self.known_align_inner(*y, next, visiting);
                a.saturating_mul(b).min(16)
            }
            Op::Select(_, x, y) => self
                .known_align_inner(*x, next, visiting)
                .min(self.known_align_inner(*y, next, visiting)),
            Op::Phi(inc) => {
                if inc.is_empty() || visiting.contains(&idx) {
                    return 1;
                }
                visiting.push(idx);
                let mut best = 16u32;
                for &(val, _) in inc {
                    best = best.min(self.known_align_inner(val, next, visiting));
                    if best <= 1 {
                        break;
                    }
                }
                visiting.pop();
                best
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && matches!(self.int_value(args[0]), Some(39 | 40)) =>
            {
                self.known_align_inner(args[1], next, visiting)
                    .min(self.known_align_inner(args[2], next, visiting))
            }
            _ => 1,
        }
    }

    /// Whether `v` is a provably finite, non-zero, normal `f32` value (never 0,
    /// subnormal, Inf, or NaN).
    pub fn is_provably_nonzero_finite_f32(&self, v: V) -> bool {
        if self.is_provably_nonzero_finite_f32_rec(v, 4) {
            return true;
        }
        let mut min_vis = Vec::new();
        if self
            .min_val_f32(v, 6, &mut min_vis)
            .is_some_and(|lo| lo >= 1e-30)
        {
            let mut max_vis = Vec::new();
            if self.max_abs_f32(v, 6, &mut max_vis).is_some() {
                return true;
            }
        }
        false
    }

    fn is_provably_nonzero_finite_f32_rec(&self, v: V, depth: u32) -> bool {
        if self.float_k(v).is_some_and(|k| k.is_normal()) {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let V::Inst(idx) = v else {
            return false;
        };
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::Bitcast, inner) => {
                if self.types[self.type_of(*inner).0 as usize] == TypeDef::Float {
                    return self.is_provably_nonzero_finite_f32_rec(*inner, next);
                }
                if let V::Inst(j) = *inner
                    && let Op::Cast(Cast::Bitcast, f) = self.insts[j as usize].op
                    && self.types[self.type_of(f).0 as usize] == TypeDef::Float
                {
                    return self.is_provably_nonzero_finite_f32_rec(f, next);
                }
                false
            }
            Op::Select(_, x, y) => {
                self.is_provably_nonzero_finite_f32_rec(*x, next)
                    && self.is_provably_nonzero_finite_f32_rec(*y, next)
            }
            Op::Bin(Bin::Sub, a, b)
                if self.types[self.insts[idx as usize].ty.0 as usize] == TypeDef::Float =>
            {
                self.float_k(*a).is_some_and(|k| k == 0.0)
                    && self.is_provably_nonzero_finite_f32_rec(*b, next)
            }
            Op::Call(f, args) => {
                self.funcs[*f as usize].name == "dx.op.unary.f32"
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(6)
                    && self.is_provably_nonzero_finite_f32_rec(args[1], next)
            }
            _ => false,
        }
    }

    /// Whether `agg` is a `dx.op.sampleCmp.f32` (64) or `dx.op.sampleCmpLevelZero.f32` (65) call.
    fn is_sample_cmp_call(&self, agg: V) -> bool {
        let V::Inst(j) = agg else { return false };
        let Op::Call(f, args) = &self.insts[j as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        (name == "dx.op.sampleCmp.f32" && args.first().and_then(|&a| self.int_value(a)) == Some(64))
            || (name == "dx.op.sampleCmpLevelZero.f32"
                && args.first().and_then(|&a| self.int_value(a)) == Some(65))
    }

    /// Sound finite `f64` lower bound `lo` on `v` (`v >= lo` for all runtime
    /// bit patterns; `v` is provably NEVER `NaN` and NEVER `-Inf`, though `+Inf`
    /// is permitted).
    pub fn min_val_f32(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> Option<f64> {
        const MAX_ARITH_BOUND: f64 = 1e35;
        const ROUND_DOWN: f64 = 1.0 - 1e-6;
        const ROUND_UP: f64 = 1.0 + 1e-6;

        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| f64::from(k));
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else {
            return None;
        };
        let is_f32 = self.types[self.insts[idx as usize].ty.0 as usize] == TypeDef::Float;
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::UiToFp, _) if is_f32 => Some(0.0),
            Op::Cast(Cast::Bitcast, inner) => {
                if self.types[self.type_of(*inner).0 as usize] == TypeDef::Float {
                    return self.min_val_f32(*inner, next, visiting);
                }
                if let V::Inst(j) = *inner
                    && let Op::Cast(Cast::Bitcast, f) = self.insts[j as usize].op
                    && self.types[self.type_of(f).0 as usize] == TypeDef::Float
                {
                    return self.min_val_f32(f, next, visiting);
                }
                None
            }
            Op::Extract(agg, lane) if is_f32 && *lane < 4 && self.is_sample_cmp_call(*agg) => {
                Some(0.0)
            }
            Op::Select(_, x, y) if is_f32 => {
                let lx = self.min_val_f32(*x, next, visiting)?;
                let ly = self.min_val_f32(*y, next, visiting)?;
                Some(lx.min(ly))
            }
            Op::Phi(inc) if is_f32 => {
                if inc.is_empty() || visiting.contains(&idx) {
                    return None;
                }
                visiting.push(idx);
                let mut best = f64::INFINITY;
                let mut ok = true;
                for &(val, _) in inc {
                    if let Some(lo) = self.min_val_f32(val, next, visiting) {
                        best = best.min(lo);
                    } else {
                        ok = false;
                        break;
                    }
                }
                visiting.pop();
                (ok && best.is_finite()).then_some(best)
            }
            Op::Bin(Bin::Add, a, b) if is_f32 => {
                let la = self.min_val_f32(*a, next, visiting)?;
                let lb = self.min_val_f32(*b, next, visiting)?;
                let raw = la + lb;
                let lo = if la >= 0.0 && lb >= 0.0 {
                    (raw * ROUND_DOWN).max(la.max(lb))
                } else if raw >= 0.0 {
                    raw * ROUND_DOWN
                } else {
                    raw * ROUND_UP
                };
                (lo.is_finite() && lo >= -MAX_ARITH_BOUND).then_some(lo)
            }
            Op::Bin(Bin::Sub, a, b) if is_f32 => {
                let la = self.min_val_f32(*a, next, visiting)?;
                let mut max_vis = Vec::new();
                let mb = self.max_abs_f32(*b, next, &mut max_vis)?;
                let raw = la - mb;
                let lo = if raw >= 0.0 {
                    raw * ROUND_DOWN
                } else {
                    raw * ROUND_UP
                };
                (lo.is_finite() && lo >= -MAX_ARITH_BOUND).then_some(lo)
            }
            Op::Bin(Bin::Mul, a, b) if is_f32 => {
                if a == b {
                    let mut max_vis = Vec::new();
                    if self.max_abs_f32(*a, next, &mut max_vis).is_some() {
                        return Some(0.0);
                    }
                }
                let la = self.min_val_f32(*a, next, visiting)?;
                let lb = self.min_val_f32(*b, next, visiting)?;
                if la >= 0.0 && lb >= 0.0 {
                    let both_pos = la >= 1e-30 && lb >= 1e-30;
                    let both_finite = if both_pos {
                        true
                    } else {
                        let mut va = Vec::new();
                        let mut vb = Vec::new();
                        self.max_abs_f32(*a, next, &mut va).is_some()
                            && self.max_abs_f32(*b, next, &mut vb).is_some()
                    };
                    if both_finite {
                        let prod = la * lb;
                        let lo = if prod < 1e-35 { 0.0 } else { prod * ROUND_DOWN };
                        return (lo.is_finite()).then_some(lo);
                    }
                }
                None
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.unary.f32" && args.len() == 2 {
                    match self.int_value(args[0]) {
                        // Saturate: always in [0, 1].
                        Some(7) => Some(0.0),
                        // FAbs of finite: always >= 0.
                        Some(6) => {
                            let mut max_vis = Vec::new();
                            self.max_abs_f32(args[1], next, &mut max_vis).map(|_| 0.0)
                        }
                        // Sqrt of non-negative: >= 0 (and >= sqrt(lo) when lo >= 1e-30).
                        Some(24) => {
                            let lo = self.min_val_f32(args[1], next, visiting)?;
                            if lo >= 1e-30 {
                                Some(lo.sqrt() * ROUND_DOWN)
                            } else if lo >= 0.0 {
                                Some(0.0)
                            } else {
                                None
                            }
                        }
                        // Rsqrt of positive: >= 0 (and >= 1/sqrt(ma) when finite).
                        Some(25) => {
                            let lo = self.min_val_f32(args[1], next, visiting)?;
                            if lo >= 1e-30 {
                                let mut max_vis = Vec::new();
                                if let Some(ma) = self.max_abs_f32(args[1], next, &mut max_vis) {
                                    let lb = (1.0 / ma.max(lo).sqrt()) * ROUND_DOWN;
                                    Some(if lb < 1e-35 { 0.0 } else { lb })
                                } else {
                                    Some(0.0)
                                }
                            } else {
                                None
                            }
                        }
                        // Exp (exp2) of non-NaN / finite: >= 0 (or >= 2^lo when bounded below).
                        Some(21) => {
                            if let Some(lo) = self.min_val_f32(args[1], next, visiting) {
                                if lo >= -100.0 {
                                    Some(2.0f64.powf(lo.min(100.0)) * ROUND_DOWN)
                                } else {
                                    Some(0.0)
                                }
                            } else {
                                let mut max_vis = Vec::new();
                                let ma = self.max_abs_f32(args[1], next, &mut max_vis)?;
                                if ma <= 100.0 {
                                    Some(2.0f64.powf(-ma) * ROUND_DOWN)
                                } else {
                                    Some(0.0)
                                }
                            }
                        }
                        // Cos, Sin of finite: always >= -1.0.
                        Some(12 | 13) => {
                            let mut max_vis = Vec::new();
                            self.max_abs_f32(args[1], next, &mut max_vis).map(|_| -1.0)
                        }
                        // Frac of finite: always >= 0.0.
                        Some(22) => {
                            let mut max_vis = Vec::new();
                            self.max_abs_f32(args[1], next, &mut max_vis).map(|_| 0.0)
                        }
                        _ => None,
                    }
                } else if name == "dx.op.binary.f32" && args.len() == 3 {
                    match self.int_value(args[0]) {
                        // FMax (35): DXIL maxNum(NaN, y) == y, so if EITHER arg has a sound
                        // lower bound, the result is never NaN and always >= that bound.
                        Some(35) => {
                            let la = self.min_val_f32(args[1], next, visiting);
                            let lb = self.min_val_f32(args[2], next, visiting);
                            match (la, lb) {
                                (Some(a), Some(b)) => Some(a.max(b)),
                                (Some(a), None) => Some(a),
                                (None, Some(b)) => Some(b),
                                (None, None) => None,
                            }
                        }
                        // FMin (36): both args must have sound lower bounds.
                        Some(36) => {
                            let la = self.min_val_f32(args[1], next, visiting)?;
                            let lb = self.min_val_f32(args[2], next, visiting)?;
                            Some(la.min(lb))
                        }
                        _ => None,
                    }
                } else if is_f32 && self.is_sample_cmp_call(v) {
                    Some(0.0)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Sound finite `f64` upper bound `hi` on `v` (`v <= hi` for all runtime
    /// bit patterns; `v` is provably NEVER `NaN` and NEVER `+Inf`, though `-Inf`
    /// is permitted).
    pub fn max_val_f32(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> Option<f64> {
        const MAX_ARITH_BOUND: f64 = 1e35;
        const ROUND_DOWN: f64 = 1.0 - 1e-6;
        const ROUND_UP: f64 = 1.0 + 1e-6;

        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| f64::from(k));
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else {
            return None;
        };
        let is_f32 = self.types[self.insts[idx as usize].ty.0 as usize] == TypeDef::Float;
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::Bitcast, inner) => {
                if self.types[self.type_of(*inner).0 as usize] == TypeDef::Float {
                    return self.max_val_f32(*inner, next, visiting);
                }
                if let V::Inst(j) = *inner
                    && let Op::Cast(Cast::Bitcast, f) = self.insts[j as usize].op
                    && self.types[self.type_of(f).0 as usize] == TypeDef::Float
                {
                    return self.max_val_f32(f, next, visiting);
                }
                None
            }
            Op::Extract(agg, lane) if is_f32 && *lane < 4 && self.is_sample_cmp_call(*agg) => {
                Some(1.0)
            }
            Op::Select(_, x, y) if is_f32 => {
                let hx = self.max_val_f32(*x, next, visiting)?;
                let hy = self.max_val_f32(*y, next, visiting)?;
                Some(hx.max(hy))
            }
            Op::Phi(inc) if is_f32 => {
                if inc.is_empty() || visiting.contains(&idx) {
                    return None;
                }
                visiting.push(idx);
                let mut best = f64::NEG_INFINITY;
                let mut ok = true;
                for &(val, _) in inc {
                    if let Some(hi) = self.max_val_f32(val, next, visiting) {
                        best = best.max(hi);
                    } else {
                        ok = false;
                        break;
                    }
                }
                visiting.pop();
                (ok && best.is_finite()).then_some(best)
            }
            Op::Bin(Bin::Add, a, b) if is_f32 => {
                let ha = self.max_val_f32(*a, next, visiting)?;
                let hb = self.max_val_f32(*b, next, visiting)?;
                let raw = ha + hb;
                let hi = if raw >= 0.0 {
                    raw * ROUND_UP
                } else {
                    raw * ROUND_DOWN
                };
                (hi.is_finite() && hi <= MAX_ARITH_BOUND).then_some(hi)
            }
            Op::Bin(Bin::Sub, a, b) if is_f32 => {
                if self.float_k(*a).is_some_and(|k| k == 0.0) {
                    let mut min_vis = Vec::new();
                    return self.min_val_f32(*b, next, &mut min_vis).map(|lo| -lo);
                }
                let mut max_vis = Vec::new();
                self.max_abs_f32(v, depth, &mut max_vis)
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.unary.f32" && args.len() == 2 && self.int_value(args[0]) == Some(7)
                {
                    // Saturate: always <= 1.0.
                    Some(1.0)
                } else if name == "dx.op.binary.f32" && args.len() == 3 {
                    match self.int_value(args[0]) {
                        // FMin (36): DXIL minNum(NaN, y) == y, so if EITHER arg has a sound
                        // upper bound, the result is never NaN and always <= that bound.
                        Some(36) => {
                            let ha = self.max_val_f32(args[1], next, visiting);
                            let hb = self.max_val_f32(args[2], next, visiting);
                            match (ha, hb) {
                                (Some(a), Some(b)) => Some(a.min(b)),
                                (Some(a), None) => Some(a),
                                (None, Some(b)) => Some(b),
                                (None, None) => None,
                            }
                        }
                        // FMax (35): both args must have sound upper bounds.
                        Some(35) => {
                            let ha = self.max_val_f32(args[1], next, visiting)?;
                            let hb = self.max_val_f32(args[2], next, visiting)?;
                            Some(ha.max(hb))
                        }
                        _ => None,
                    }
                } else {
                    let mut max_vis = Vec::new();
                    self.max_abs_f32(v, depth, &mut max_vis)
                }
            }
            _ => {
                let mut max_vis = Vec::new();
                self.max_abs_f32(v, depth, &mut max_vis)
            }
        }
    }

    /// Sound `f64` upper bound on `|v|` when `v` is provably a finite `f32`
    /// (never `±Inf` or `NaN`), rejecting cyclic `Phi` nodes via `visiting`.
    pub fn max_abs_f32(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> Option<f64> {
        /// Safety ceiling well below `f32::MAX` (`~3.4e38`) so combined
        /// arithmetic results cannot overflow to `±Inf` under `f32` rounding.
        const MAX_ARITH_BOUND: f64 = 1e35;
        /// Conservative multiplicative slack per `f32` rounding step (`>> 2^-23`).
        const ROUND_SLACK: f64 = 1.0 + 1e-6;

        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| f64::from(k).abs());
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else {
            return None;
        };
        let is_f32 = self.types[self.insts[idx as usize].ty.0 as usize] == TypeDef::Float;
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::UiToFp, x) if is_f32 => {
                match self.types[self.type_of(*x).0 as usize] {
                    TypeDef::Int(b) if b <= 32 => {
                        Some(f64::from(self.known_u32_max(*x, 4) as f32))
                    }
                    TypeDef::Int(b) if b <= 64 => Some(u64::MAX as f64),
                    _ => None,
                }
            }
            Op::Cast(Cast::SiToFp, x) if is_f32 => {
                match self.types[self.type_of(*x).0 as usize] {
                    TypeDef::Int(b) if b <= 32 => Some(f64::from(u32::MAX)),
                    TypeDef::Int(b) if b <= 64 => Some(u64::MAX as f64),
                    _ => None,
                }
            }
            Op::Cast(Cast::Bitcast, inner) => {
                if self.types[self.type_of(*inner).0 as usize] == TypeDef::Float {
                    return self.max_abs_f32(*inner, next, visiting);
                }
                if let V::Inst(j) = *inner
                    && let Op::Cast(Cast::Bitcast, f) = self.insts[j as usize].op
                    && self.types[self.type_of(f).0 as usize] == TypeDef::Float
                {
                    return self.max_abs_f32(f, next, visiting);
                }
                None
            }
            Op::Extract(agg, lane) if is_f32 && *lane < 4 && self.is_sample_cmp_call(*agg) => {
                Some(1.0)
            }
            Op::Select(_, x, y) => {
                let mx = self.max_abs_f32(*x, next, visiting)?;
                let my = self.max_abs_f32(*y, next, visiting)?;
                Some(mx.max(my))
            }
            Op::Bin(op @ (Bin::Add | Bin::Sub), a, b) if is_f32 => {
                if *op == Bin::Sub && self.float_k(*a).is_some_and(|k| k == 0.0) {
                    return self.max_abs_f32(*b, next, visiting);
                }
                let ma = self.max_abs_f32(*a, next, visiting)?;
                let mb = self.max_abs_f32(*b, next, visiting)?;
                let bound = (ma + mb) * ROUND_SLACK;
                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
            }
            Op::Bin(Bin::Mul, a, b) if is_f32 => {
                let ma = self.max_abs_f32(*a, next, visiting)?;
                let mb = self.max_abs_f32(*b, next, visiting)?;
                let bound = (ma * mb) * ROUND_SLACK;
                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
            }
            Op::Bin(Bin::SDiv, num, den) if is_f32 => {
                // LLVM/DXIL FDiv is encoded as Bin::SDiv on Float types.
                let mn = self.max_abs_f32(*num, next, visiting)?;
                let eps = if let Some(k) = self.float_k(*den)
                    && k.is_finite()
                {
                    f64::from(k).abs()
                } else {
                    let mut min_vis = Vec::new();
                    self.min_val_f32(*den, next, &mut min_vis)?
                };
                if eps >= 1e-30 {
                    let bound = (mn / eps) * ROUND_SLACK;
                    (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                } else {
                    None
                }
            }
            Op::Phi(inc) if is_f32 => {
                if inc.is_empty() || visiting.contains(&idx) {
                    return None;
                }
                visiting.push(idx);
                let mut best = 0.0f64;
                let mut ok = true;
                for &(val, _) in inc {
                    if let Some(m) = self.max_abs_f32(val, next, visiting) {
                        best = best.max(m);
                    } else {
                        ok = false;
                        break;
                    }
                }
                visiting.pop();
                ok.then_some(best)
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.unary.f32" && args.len() == 2 {
                    match self.int_value(args[0]) {
                        // Saturate clamps NaN -> 0 and ±Inf -> [0, 1].
                        Some(7) => Some(1.0),
                        // FAbs preserves magnitude and finiteness.
                        Some(6) => self.max_abs_f32(args[1], next, visiting),
                        // Cos, Sin, Frac: bounded in [-1, 1] / [0, 1] iff input finite.
                        Some(12 | 13 | 22) => {
                            self.max_abs_f32(args[1], next, visiting).map(|_| 1.0)
                        }
                        // Exp (exp2): finite if upper-bounded <= 116 (exp2(-Inf) == 0).
                        Some(21) => {
                            let mut max_vis = Vec::new();
                            let hi = self.max_val_f32(args[1], next, &mut max_vis)?;
                            if hi <= 116.0 {
                                let bound = 2.0f64.powf(hi.max(-150.0)) * ROUND_SLACK;
                                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                            } else {
                                None
                            }
                        }
                        // Log (log2): finite iff 0 < eps <= arg <= ma < +Inf.
                        Some(23) => {
                            let ma = self.max_abs_f32(args[1], next, visiting)?;
                            let mut min_vis = Vec::new();
                            let eps = self.min_val_f32(args[1], next, &mut min_vis)?;
                            if eps >= 1e-30 && ma >= eps {
                                let bound =
                                    eps.log2().abs().max(ma.log2().abs()) * ROUND_SLACK;
                                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                            } else {
                                None
                            }
                        }
                        // Sqrt: finite iff 0 <= arg <= ma < +Inf.
                        Some(24) => {
                            let ma = self.max_abs_f32(args[1], next, visiting)?;
                            let mut min_vis = Vec::new();
                            let lo = self.min_val_f32(args[1], next, &mut min_vis)?;
                            if lo >= 0.0 {
                                let bound = ma.sqrt() * ROUND_SLACK;
                                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                            } else {
                                None
                            }
                        }
                        // Rsqrt: finite iff arg >= eps >= 1e-30 (rsqrt(+Inf) == +0.0).
                        Some(25) => {
                            let mut min_vis = Vec::new();
                            let eps = self.min_val_f32(args[1], next, &mut min_vis)?;
                            if eps >= 1e-30 {
                                let bound = (1.0 / eps.sqrt()) * ROUND_SLACK;
                                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                            } else {
                                None
                            }
                        }
                        // Round_{ne,ni,pi,z}: always finite iff input finite; grows by <= 1.
                        Some(26 | 27 | 28 | 29) => self
                            .max_abs_f32(args[1], next, visiting)
                            .map(|m| (m + 1.0).min(f64::from(f32::MAX))),
                        _ => None,
                    }
                } else if name == "dx.op.binary.f32" && args.len() == 3 {
                    match self.int_value(args[0]) {
                        // FMax: finite if both finite, or one finite and the other has a finite upper bound.
                        Some(35) => {
                            let fa = self.max_abs_f32(args[1], next, visiting);
                            let fb = self.max_abs_f32(args[2], next, visiting);
                            match (fa, fb) {
                                (Some(ma), Some(mb)) => Some(ma.max(mb)),
                                (None, Some(mb)) => self
                                    .fmin_operand_max_abs_f32(args[1], next, visiting)
                                    .or_else(|| {
                                        let mut max_vis = Vec::new();
                                        self.max_val_f32(args[1], next, &mut max_vis)
                                            .map(f64::abs)
                                    })
                                    .map(|ua| mb.max(ua)),
                                (Some(ma), None) => self
                                    .fmin_operand_max_abs_f32(args[2], next, visiting)
                                    .or_else(|| {
                                        let mut max_vis = Vec::new();
                                        self.max_val_f32(args[2], next, &mut max_vis)
                                            .map(f64::abs)
                                    })
                                    .map(|ub| ma.max(ub)),
                                (None, None) => None,
                            }
                        }
                        // FMin: finite if both finite, or one finite and the other has a finite lower bound.
                        Some(36) => {
                            let fa = self.max_abs_f32(args[1], next, visiting);
                            let fb = self.max_abs_f32(args[2], next, visiting);
                            match (fa, fb) {
                                (Some(ma), Some(mb)) => Some(ma.max(mb)),
                                (None, Some(mb)) => self
                                    .fmax_operand_max_abs_f32(args[1], next, visiting)
                                    .or_else(|| {
                                        let mut min_vis = Vec::new();
                                        self.min_val_f32(args[1], next, &mut min_vis)
                                            .map(f64::abs)
                                    })
                                    .map(|la| mb.max(la)),
                                (Some(ma), None) => self
                                    .fmax_operand_max_abs_f32(args[2], next, visiting)
                                    .or_else(|| {
                                        let mut min_vis = Vec::new();
                                        self.min_val_f32(args[2], next, &mut min_vis)
                                            .map(f64::abs)
                                    })
                                    .map(|lb| ma.max(lb)),
                                (None, None) => None,
                            }
                        }
                        _ => None,
                    }
                } else if name == "dx.op.tertiary.f32"
                    && args.len() == 4
                    && self.int_value(args[0]) == Some(46)
                {
                    // FMad(a, b, c) = a * b + c.
                    let ma = self.max_abs_f32(args[1], next, visiting)?;
                    let mb = self.max_abs_f32(args[2], next, visiting)?;
                    let mc = self.max_abs_f32(args[3], next, visiting)?;
                    let bound = (ma * mb + mc) * ROUND_SLACK;
                    (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                } else if (name == "dx.op.dot2.f32"
                    && args.len() == 5
                    && self.int_value(args[0]) == Some(54))
                    || (name == "dx.op.dot3.f32"
                        && args.len() == 7
                        && self.int_value(args[0]) == Some(55))
                    || (name == "dx.op.dot4.f32"
                        && args.len() == 9
                        && self.int_value(args[0]) == Some(56))
                {
                    let n = (args.len() - 1) / 2;
                    let mut sum = 0.0f64;
                    for k in 0..n {
                        let ma = self.max_abs_f32(args[1 + k], next, visiting)?;
                        let mb = self.max_abs_f32(args[1 + n + k], next, visiting)?;
                        sum += ma * mb;
                    }
                    let bound = sum * ROUND_SLACK;
                    (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                } else if is_f32 && self.is_sample_cmp_call(v) {
                    Some(1.0)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn fmax_operand_max_abs_f32(
        &self,
        v: V,
        depth: u32,
        visiting: &mut Vec<u32>,
    ) -> Option<f64> {
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else {
            return None;
        };
        if let Op::Call(f, args) = &self.insts[idx as usize].op
            && self.funcs[*f as usize].name == "dx.op.binary.f32"
            && args.len() == 3
            && self.int_value(args[0]) == Some(35)
        {
            return self
                .max_abs_f32(args[1], depth - 1, visiting)
                .or_else(|| self.max_abs_f32(args[2], depth - 1, visiting));
        }
        None
    }

    fn fmin_operand_max_abs_f32(
        &self,
        v: V,
        depth: u32,
        visiting: &mut Vec<u32>,
    ) -> Option<f64> {
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else {
            return None;
        };
        if let Op::Call(f, args) = &self.insts[idx as usize].op
            && self.funcs[*f as usize].name == "dx.op.binary.f32"
            && args.len() == 3
            && self.int_value(args[0]) == Some(36)
        {
            return self
                .max_abs_f32(args[1], depth - 1, visiting)
                .or_else(|| self.max_abs_f32(args[2], depth - 1, visiting));
        }
        None
    }

    /// Whether `v` (an `f32` value) is provably finite (never `±Inf` or `NaN`).
    pub fn is_provably_finite_f32(&self, v: V, depth: u32) -> bool {
        let mut visiting = Vec::new();
        self.max_abs_f32(v, depth, &mut visiting).is_some()
    }

    /// Whether `v` (an `f32` value) is provably non-negative with positive sign bit
    /// (never `-0.0` or negative).
    pub fn is_provably_nonneg_f32(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return !k.is_nan() && k.is_sign_positive();
        }
        if depth == 0 {
            return false;
        }
        let V::Inst(idx) = v else {
            return false;
        };
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::UiToFp, _) => true,
            Op::Select(_, x, y) => {
                self.is_provably_nonneg_f32(*x, next) && self.is_provably_nonneg_f32(*y, next)
            }
            Op::Call(f, args) => {
                self.funcs[*f as usize].name == "dx.op.unary.f32"
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(6) // FAbs clears sign bit
            }
            _ => false,
        }
    }

    #[cfg(all(test, windows))]
    pub(super) fn typed_buffer_accesses(&self) -> impl Iterator<Item = (&str, [i64; 2], Option<i64>)> {
        self.insts.iter().filter_map(move |inst| {
            let Op::Call(func, args) = &inst.op else { return None };
            let name = self.funcs[*func as usize].name.as_str();
            let store = name.starts_with("dx.op.bufferStore.");
            if !store && !name.starts_with("dx.op.bufferLoad.") {
                return None;
            }
            let V::Inst(handle) = *args.get(1)? else { return None };
            let Op::Call(annotate, props) = &self.insts[handle as usize].op else { return None };
            if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *props.get(2)? else { return None };
            let Const::Aggregate(values) = &self.consts[props as usize].1 else { return None };
            let [kind, format] = values.as_slice() else { return None };
            let props = [self.int_value(V::Const(*kind))?, self.int_value(V::Const(*format))?];
            let mask = if store { self.int_value(*args.last()?) } else { None };
            Some((name, props, mask))
        })
    }

    /// Each `cbufferLoadLegacy` on `handle`, before any clean-up: its constant row, and the
    /// value added to that row if the row is `row + value` (`None` for a constant row).
    #[cfg(test)]
    pub(super) fn cbuffer_rows(&self, handle: V) -> Vec<(i64, Option<V>)> {
        self.insts.iter().filter_map(|inst| {
            let Op::Call(func, args) = &inst.op else { return None };
            if !self.funcs[*func as usize].name.starts_with("dx.op.cbufferLoadLegacy.") || args.get(1) != Some(&handle) {
                return None;
            }
            let row = *args.get(2)?;
            if let Some(r) = self.int_value(row) {
                return Some((r, None));
            }
            let V::Inst(i) = row else { return None };
            let Op::Bin(Bin::Add, a, b) = self.insts[i as usize].op else { return None };
            Some((self.int_value(a)?, Some(b)))
        }).collect()
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// Looks up an already-declared `dx.op.<name>` function without allocating
    /// a `String` or parameter `Vec<Ty>` on hit, verifying its stored signature
    /// matches `(ret, [opcode_ty, args...])` so no type-table side effect is
    /// ever bypassed on a mismatch.
    pub(crate) fn existing_dx_op(
        &self,
        name: &str,
        ret: Ty,
        opcode_ty: Ty,
        args: &[V],
    ) -> Option<V> {
        let mut buf = [0u8; 64];
        let id = if 6 + name.len() <= buf.len() {
            buf[..6].copy_from_slice(b"dx.op.");
            buf[6..6 + name.len()].copy_from_slice(name.as_bytes());
            let key = std::str::from_utf8(&buf[..6 + name.len()]).ok()?;
            *self.func_ids.get(key)?
        } else {
            let full = format!("dx.op.{name}");
            *self.func_ids.get(&full)?
        };
        let fty = self.funcs[id as usize].ty;
        let TypeDef::Func(f_ret, ref f_params) = self.types[fty.0 as usize] else {
            return None;
        };
        if f_ret != ret || f_params.len() != 1 + args.len() || f_params[0] != opcode_ty {
            return None;
        }
        for (&p, &a) in f_params[1..].iter().zip(args) {
            if p != self.type_of(a) {
                return None;
            }
        }
        Some(V::Func(id))
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
            mutable: false,
            lane_pair_shared: false,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    /// An internal mutable global initialised with `init`, in address space 0.
    /// DXIL treats this form as per-invocation storage (HLSL's `static`).
    pub fn private_global(&mut self, name: &str, init: V) -> V {
        let g = self.constant_global(name, init);
        if let V::Global(n) = g {
            self.globals[n as usize].mutable = true;
        }
        g
    }

    /// An invocation-private scalar shared by the two console lanes carried by one host
    /// thread in lane-pairing mode. Use only for pair-wide state updated in uniform control
    /// flow; stores from per-lane regions are rejected by the pairing pass.
    pub(super) fn private_lane_pair_global(&mut self, name: &str, init: V) -> V {
        let g = self.private_global(name, init);
        if let V::Global(n) = g {
            self.globals[n as usize].lane_pair_shared = true;
        }
        g
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op, precise: false });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn bin_precise(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let v = self.bin(block, op, a, b);
        if let V::Inst(i) = v {
            self.insts[i as usize].precise = true;
        }
        v
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
            precise: false,
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// How `block` ends, once it does.
    pub fn term(&self, block: usize) -> Option<Term> {
        self.blocks[block].term
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    /// Gives every loop one latch ([`Self::split_shared_latches`],
    /// [`Self::unify_latches`]) and changes nothing else: no value is
    /// rerouted or left undefined. dxil-spirv's structurizer (vkd3d-proton
    /// v3.1-83 and later) converts programs with several returns and loops
    /// of several exits as they are, but never finishes on a header with two
    /// back edges. Its legacy structurizer, in older vkd3d-proton builds, got
    /// loops leaving both to a return and to the code after them wrong, and
    /// the NVIDIA Linux driver crashed compiling what it made of them; the
    /// module is not reshaped for those builds.
    pub fn single_latches(&mut self) {
        let analysis = self.analyze();
        let split = self.split_shared_latches(&analysis.0, &analysis.2);
        if split {
            let analysis = self.analyze();
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        } else {
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        }
    }

    /// A block that branches back to two loop headers (the inner loop's,
    /// and the outer's: "continue the outer loop" from inside the inner one)
    /// gets a latch block of its own for the outer loop, so each loop has
    /// one. dxil-spirv's structurizer never finished on a compute program
    /// with such a block. Returns whether any latch was split.
    fn split_shared_latches(&mut self, rpo: &[usize], idom: &[usize]) -> bool {
        let mut changed = false;
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &u in rpo {
            let Some(Term::CondBr(c, t, f)) = self.blocks[u].term else { continue };
            if t == f || !dominates(t, u) || !dominates(f, u) {
                continue;
            }
            // The outer header dominates the inner one.
            let outer_is_t = dominates(t, f);
            let outer = if outer_is_t { t } else { f };
            let latch = self.new_block();
            self.terminate(latch, Term::Br(outer));
            for p in self.blocks[outer].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut().filter(|x| x.1 == u) {
                        x.1 = latch;
                    }
                }
            }
            self.blocks[u].term = Some(if outer_is_t {
                Term::CondBr(c, latch, f)
            } else {
                Term::CondBr(c, t, latch)
            });
            changed = true;
        }
        changed
    }

    /// A loop header reached by two or more back edges ("continue" from
    /// two places) gets one latch block they all go through, as DXC's loops
    /// have (LLVM's loop-simplify). dxil-spirv's structurizer never finished
    /// on compute programs with such a header (the title's
    /// irradiance cache shading).
    fn unify_latches(&mut self, rpo: &[usize], preds: &[Vec<usize>], idom: &[usize]) {
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &h in rpo {
            let mut back: Vec<usize> = preds[h].iter().copied().filter(|&u| dominates(h, u)).collect();
            back.sort_unstable();
            back.dedup();
            if back.len() < 2 {
                continue;
            }
            let latch = self.new_block();
            self.terminate(latch, Term::Br(h));
            for p in self.blocks[h].phis.clone() {
                let ty = self.insts[p as usize].ty;
                let Op::Phi(incoming) = self.insts[p as usize].op.clone() else { continue };
                let (round, mut kept): (Vec<_>, Vec<_>) = incoming.into_iter().partition(|x| back.contains(&x.1));
                let Some(&(first, _)) = round.first() else { continue };
                let v = if round.iter().all(|x| x.0 == first) {
                    first
                } else {
                    let q = self.phi(latch, ty);
                    self.set_phi(q, round);
                    q
                };
                kept.push((v, latch));
                self.set_phi(V::Inst(p), kept);
            }
            let to = |b: usize| if b == h { latch } else { b };
            for &u in &back {
                self.blocks[u].term = match self.blocks[u].term {
                    Some(Term::Br(t)) => Some(Term::Br(to(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, to(t), to(f))),
                    other => other,
                };
            }
        }
    }

    /// Reverse postorder from the entry, predecessors, immediate dominators
    /// (Cooper, Harvey and Kennedy; `usize::MAX` for unreachable blocks).
    fn analyze(&self) -> (Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let rpo = post;
        let mut order = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            order[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        (rpo, preds, idom)
    }

    /// Waves of 32 (`Shader::try_fold_mesh_wave32`): folds a `32 * passes`-thread mesh shader
    /// (`passes in 2..=4`) into a single 32-lane warp (`[32, 1, 1]`) executing `passes`
    /// iterations (`flat = lane + iter * 32`), hoisting `setMeshOutputCounts`, `lane`, and
    /// loop-invariant pure setup/handles out of the loop into block `0`.
    ///
    /// Safety preconditions verified strictly before mutating anything:
    /// - Zero uninitialized globals (no LDS / TGSM).
    /// - Entry block `0` has no phis and no predecessors.
    /// - Reachable blocks contain zero `Store` / `AtomicRmw` / `CmpXchg`, zero `dx.op.barrier`,
    ///   zero UAV stores or atomics, zero non-mesh-output `Effect::Writes` intrinsics
    ///   (strict whitelist: `setMeshOutputCounts`, `emitIndices`, `storeVertexOutput*`,
    ///   `storePrimitiveOutput*`), zero `quad*` ops, zero cross-lane `wave*` ops other than
    ///   `waveReadLaneFirst` (already per-32-lane-warp on Wave32 hardware), zero `threadId`
    ///   (93), and zero non-x `threadIdInGroup` (95).
    /// - Exactly one `dx.op.setMeshOutputCounts` (168) call, in entry block `0`, with constant
    ///   vertex and primitive counts.
    /// - At least one reachable `Term::Ret`, and only one if the shader reads
    ///   `waveReadLaneFirst` (an early return could start a lane's next pass before the
    ///   others leave this one).
    ///
    /// Returns `true` iff the module was transformed; otherwise leaves `self` untouched.
    pub(crate) fn fold_mesh_wave32(
        &mut self,
        passes: u32,
        i32t: Ty,
        allow_dynamic: bool,
        m1_synthetic_lds: bool,
    ) -> bool {
        use std::collections::{HashMap, HashSet, VecDeque};

        if !(2..=4).contains(&passes) || self.blocks.is_empty() {
            return false;
        }
        if !self.blocks[0].phis.is_empty() {
            return false;
        }
        // Uninitialized globals: zero normally, or exactly one `[2 x i32]` addrspace(3)
        // synthetic broadcast slot when `m1_synthetic_lds` is set.
        let uninit_globals: Vec<u32> = self
            .globals
            .iter()
            .enumerate()
            .filter(|(_, g)| g.init.is_none())
            .map(|(idx, _)| idx as u32)
            .collect();
        let lds_idx: Option<u32> = if m1_synthetic_lds {
            if !allow_dynamic || uninit_globals.len() != 1 {
                return false;
            }
            let idx = uninit_globals[0];
            let g = &self.globals[idx as usize];
            if g.space != 3 || self.types[g.ty.0 as usize] != TypeDef::Array(2, i32t) {
                return false;
            }
            Some(idx)
        } else {
            if !uninit_globals.is_empty() {
                return false;
            }
            None
        };
        let shared_private_globals: HashSet<u32> = self
            .globals
            .iter()
            .enumerate()
            .filter(|(_, g)| g.lane_pair_shared && g.mutable && g.space == 0 && g.init.is_some())
            .map(|(idx, _)| idx as u32)
            .collect();

        let old_n = self.blocks.len();
        let reached = self.reached();
        for b in (0..old_n).filter(|&b| reached[b]) {
            if successors(self.blocks[b].term).contains(&0) {
                return false;
            }
        }

        // Identify GEPs into the synthetic 2-dword M1 broadcast LDS global.
        let mut lds_geps: HashMap<u32, u32> = HashMap::new();
        if let Some(g_lds) = lds_idx {
            for b in (0..old_n).filter(|&b| reached[b]) {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    if let Op::Gep(_, V::Global(g), ref args) = self.insts[i as usize].op
                        && g == g_lds
                    {
                        if args.len() == 2
                            && self.int_value(args[0]) == Some(0)
                            && let Some(slot @ (0 | 1)) = self.int_value(args[1])
                        {
                            lds_geps.insert(i, slot as u32);
                        } else {
                            return false;
                        }
                    } else {
                        let mut bad = false;
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if v == V::Global(g_lds) {
                                bad = true;
                            }
                        });
                        if bad {
                            return false;
                        }
                    }
                }
            }
        }

        let effects = self.effects();
        let mut counts_info: Option<(usize, u32, V, V)> = None;
        let mut tid_insts: HashSet<u32> = HashSet::new();
        let mut wave_first_insts: Vec<(usize, u32)> = Vec::new();
        let mut barriers: Vec<(usize, u32)> = Vec::new();
        let mut lds_stores: Vec<(usize, u32, u32, V)> = Vec::new();
        let mut lds_loads: Vec<(usize, u32, u32)> = Vec::new();
        let mut export_idx_vals: Vec<V> = Vec::new();
        let mut write_blocks: HashSet<usize> = HashSet::new();
        let mut ret_blocks: Vec<usize> = Vec::new();

        for b in (0..old_n).filter(|&b| reached[b]) {
            if matches!(self.blocks[b].term, Some(Term::Ret)) {
                ret_blocks.push(b);
            }
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                match &self.insts[i as usize].op {
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => return false,
                    Op::Store(ptr, val) => {
                        if matches!(ptr, V::Global(g) if shared_private_globals.contains(g)) {
                            // `@loop_budget` invocation-private runaway counter: allowed in dynamic path.
                            if !allow_dynamic {
                                return false;
                            }
                        } else if let V::Inst(gep_id) = *ptr
                            && let Some(&slot) = lds_geps.get(&gep_id)
                        {
                            lds_stores.push((b, i, slot, *val));
                        } else {
                            return false;
                        }
                    }
                    Op::Load(ptr) => {
                        if let V::Inst(gep_id) = *ptr
                            && let Some(&slot) = lds_geps.get(&gep_id)
                        {
                            lds_loads.push((b, i, slot));
                        }
                    }
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        let short = name.strip_prefix("dx.op.").unwrap_or(name);
                        let code = args.first().and_then(|&a| self.int_value(a));
                        if code == Some(80) || short == "barrier" {
                            if m1_synthetic_lds {
                                barriers.push((b, i));
                                continue;
                            } else {
                                return false;
                            }
                        }
                        if short == "discard"
                            || short.starts_with("bufferStore")
                            || short.starts_with("rawBufferStore")
                            || short.starts_with("textureStore")
                            || short.starts_with("atomic")
                        {
                            return false;
                        }
                        if short.starts_with("quad")
                            || (short.starts_with("wave") && code != Some(118))
                        {
                            return false;
                        }
                        if code == Some(118) {
                            wave_first_insts.push((b, i));
                        }
                        if self.class(&effects, i) == opt::Effect::Writes {
                            let allowed_mesh_write = code == Some(168)
                                || code == Some(169)
                                || short.starts_with("storeVertexOutput")
                                || short.starts_with("storePrimitiveOutput");
                            if !allowed_mesh_write {
                                return false;
                            }
                            if code != Some(168) {
                                write_blocks.insert(b);
                            }
                        }
                        if code == Some(169) {
                            if let Some(&idx) = args.get(1) {
                                export_idx_vals.push(idx);
                            }
                        } else if short.starts_with("storeVertexOutput")
                            || short.starts_with("storePrimitiveOutput")
                        {
                            if let Some(&idx) = args.get(5) {
                                export_idx_vals.push(idx);
                            }
                        }
                        if code == Some(93) {
                            return false;
                        }
                        if code == Some(95) {
                            let comp = args.get(1).and_then(|&a| self.int_value(a));
                            if comp != Some(0) {
                                return false;
                            }
                            tid_insts.insert(i);
                        } else if code == Some(96) {
                            tid_insts.insert(i);
                        } else if code == Some(168) {
                            if counts_info.is_some() {
                                return false;
                            }
                            let (Some(&vc), Some(&pc)) = (args.get(1), args.get(2)) else {
                                return false;
                            };
                            counts_info = Some((b, i, vc, pc));
                        }
                    }
                    _ => {
                        if !lds_geps.is_empty() && !lds_geps.contains_key(&i) {
                            let mut bad = false;
                            for_each_operand(&self.insts[i as usize].op, |v| {
                                if let V::Inst(id) = v
                                    && lds_geps.contains_key(&id)
                                {
                                    bad = true;
                                }
                            });
                            if bad {
                                return false;
                            }
                        }
                    }
                }
            }
        }

        let Some((counts_blk, counts_inst, out_v, out_p)) = counts_info else {
            return false;
        };
        if ret_blocks.is_empty() || tid_insts.is_empty() {
            return false;
        }

        let v_const = matches!(out_v, V::Const(_));
        let p_const = matches!(out_p, V::Const(_));

        // --- Fast Path: Original constant-count entry-block fold ---
        if counts_blk == 0 && v_const && p_const && !m1_synthetic_lds {
            let normal_rets = ret_blocks
                .iter()
                .filter(|&&b| Some(b) != self.loop_abort_block)
                .count();
            if normal_rets == 0 {
                return false;
            }
            if !wave_first_insts.is_empty() && normal_rets > 1 {
                return false;
            }
            let old_body = std::mem::take(&mut self.blocks[0].body);
            let old_term = self.blocks[0].term.take();
            let old_entry = self.new_block();

            for b in (1..old_n).filter(|&b| reached[b]) {
                for &pid in &self.blocks[b].phis {
                    if let Op::Phi(inc) = &mut self.insts[pid as usize].op {
                        for (_, from) in inc.iter_mut() {
                            if *from == 0 {
                                *from = old_entry;
                            }
                        }
                    }
                }
            }

            self.blocks[0].body.push(counts_inst);
            let fty = self.func_ty(i32t, vec![i32t]);
            self.ptr(fty);
            let flat_fn = self.function(
                "dx.op.flattenedThreadIdInGroup.i32",
                fty,
                Some(Attr::ReadNone),
                false,
            );
            let op96 = self.i32(96);
            let lane = self.call(0, flat_fn, vec![op96]);

            let mut hoisted: HashSet<u32> = HashSet::new();
            let mut old_entry_body: Vec<u32> = Vec::with_capacity(old_body.len());
            for inst_id in old_body {
                if inst_id == counts_inst || tid_insts.contains(&inst_id) {
                    continue;
                }
                let pure = self.class(&effects, inst_id) == opt::Effect::Pure;
                let mut deps_ok = pure;
                if deps_ok {
                    for_each_operand(&self.insts[inst_id as usize].op, |v| {
                        if let V::Inst(dep) = v
                            && (tid_insts.contains(&dep) || !hoisted.contains(&dep))
                        {
                            deps_ok = false;
                        }
                    });
                }
                if deps_ok {
                    self.blocks[0].body.push(inst_id);
                    hoisted.insert(inst_id);
                } else {
                    old_entry_body.push(inst_id);
                }
            }
            self.blocks[old_entry].body = old_entry_body;
            self.blocks[old_entry].term = old_term;

            let loop_header = self.new_block();
            let loop_latch = self.new_block();
            let exit_block = self.new_block();

            self.terminate(0, Term::Br(loop_header));

            let iter = self.phi(loop_header, i32t);
            let five = self.i32(5);
            let base = self.bin(loop_header, Bin::Shl, iter, five);
            let flat = self.bin(loop_header, Bin::Add, lane, base);
            self.terminate(loop_header, Term::Br(old_entry));

            let one = self.i32(1);
            let next_iter = self.bin(loop_latch, Bin::Add, iter, one);
            let limit = self.i32(passes);
            let cont = self.cmp(loop_latch, pred::IULT, next_iter, limit);
            self.terminate(loop_latch, Term::CondBr(cont, loop_header, exit_block));

            self.terminate(exit_block, Term::Ret);

            let zero = self.i32(0);
            self.set_phi(iter, vec![(zero, 0), (next_iter, loop_latch)]);

            for b in 1..old_n {
                if !reached[b] {
                    self.blocks[b].phis.clear();
                    self.blocks[b].body.clear();
                    self.blocks[b].term = Some(Term::Ret);
                    continue;
                }
                self.blocks[b].body.retain(|id| !tid_insts.contains(id));
            }
            for b in (1..old_n)
                .filter(|&b| reached[b])
                .chain(std::iter::once(old_entry))
            {
                if matches!(self.blocks[b].term, Some(Term::Ret))
                    && Some(b) != self.loop_abort_block
                {
                    self.blocks[b].term = Some(Term::Br(loop_latch));
                }
                if let Some(Term::CondBr(ref mut c, _, _)) = self.blocks[b].term
                    && let V::Inst(id) = *c
                    && tid_insts.contains(&id)
                {
                    *c = flat;
                }
                let ids: Vec<u32> = self.blocks[b]
                    .phis
                    .iter()
                    .chain(&self.blocks[b].body)
                    .copied()
                    .collect();
                for id in ids {
                    map_operands(&mut self.insts[id as usize].op, |v| {
                        if let V::Inst(orig) = *v
                            && tid_insts.contains(&orig)
                        {
                            *v = flat;
                        }
                    });
                }
            }
            return true;
        }

        // --- Dynamic-Count Path (group-uniform or M1 synthetic LDS broadcast) ---
        if !allow_dynamic {
            return false;
        }

        // Build predecessor lists on reachable blocks.
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); old_n];
        for b in (0..old_n).filter(|&b| reached[b]) {
            for &s in successors(self.blocks[b].term).iter() {
                preds[s].push(b);
            }
        }
        let Some(counts_pos) = self.blocks[counts_blk]
            .body
            .iter()
            .position(|&id| id == counts_inst)
        else {
            return false;
        };

        // Verify M1 synthetic LDS broadcast pattern if present.
        let mut barrier_inst: Option<u32> = None;
        let mut store_blk: Option<usize> = None;
        let mut pre_alloc_end_blk: Option<usize> = None;
        let mut pre_counts: (V, V) = (out_v, out_p);
        let mut lds_v_loads: HashSet<u32> = HashSet::new();
        let mut lds_p_loads: HashSet<u32> = HashSet::new();

        if m1_synthetic_lds {
            if barriers.len() != 1 || barriers[0].0 != counts_blk {
                return false;
            }
            let b_inst = barriers[0].1;
            let Some(b_pos) = self.blocks[counts_blk]
                .body
                .iter()
                .position(|&id| id == b_inst)
            else {
                return false;
            };
            if b_pos >= counts_pos || !self.blocks[counts_blk].phis.is_empty() {
                return false;
            }
            barrier_inst = Some(b_inst);

            if lds_stores.len() != 2 {
                return false;
            }
            let sb = lds_stores[0].0;
            if sb == 0 || sb == counts_blk || lds_stores[1].0 != sb || write_blocks.contains(&sb) {
                return false;
            }
            let mut sv = None;
            let mut sp = None;
            for &(_, _, slot, val) in &lds_stores {
                if slot == 0 {
                    sv = Some(val);
                } else {
                    sp = Some(val);
                }
            }
            let (Some(pre_v), Some(pre_p)) = (sv, sp) else {
                return false;
            };
            if !self.blocks[sb].phis.is_empty()
                || preds[sb].len() != 1
                || !matches!(self.blocks[sb].term, Some(Term::Br(t)) if t == counts_blk)
            {
                return false;
            }
            let end_b = preds[sb][0];
            let Some(Term::CondBr(_, t, f)) = self.blocks[end_b].term else {
                return false;
            };
            if !((t == sb && f == counts_blk) || (t == counts_blk && f == sb)) {
                return false;
            }
            if preds[counts_blk].len() != 2
                || !preds[counts_blk].contains(&sb)
                || !preds[counts_blk].contains(&end_b)
            {
                return false;
            }
            // All LDS loads must be in `counts_blk` after `barrier_inst`.
            for &(lb, lid, slot) in &lds_loads {
                if lb != counts_blk {
                    return false;
                }
                let Some(lpos) = self.blocks[counts_blk]
                    .body
                    .iter()
                    .position(|&id| id == lid)
                else {
                    return false;
                };
                if lpos <= b_pos {
                    return false;
                }
                if slot == 0 {
                    lds_v_loads.insert(lid);
                } else {
                    lds_p_loads.insert(lid);
                }
            }
            let (V::Inst(ov_id), V::Inst(op_id)) = (out_v, out_p) else {
                return false;
            };
            if !lds_v_loads.contains(&ov_id) || !lds_p_loads.contains(&op_id) {
                return false;
            }
            // Verify pre_v and pre_p are defined outside `store_blk` (or computed purely inside `store_blk`?
            // In emit_mesh_alloc, `out_v`/`out_p` are computed in `pre_alloc_end_blk` before `begin_guarded`,
            // so store_blk ONLY contains the two GEPs and two Stores!).
            for &id in &self.blocks[sb].body {
                let ok = lds_geps.contains_key(&id)
                    || lds_stores.iter().any(|&(_, sid, _, _)| sid == id);
                if !ok {
                    return false;
                }
            }
            store_blk = Some(sb);
            pre_alloc_end_blk = Some(end_b);
            pre_counts = (pre_v, pre_p);
        }

        // Check if `counts_blk` ends with M1's `if (out_v == 0) return;` empty-meshlet branch.
        let mut empty_ret_blk: Option<usize> = None;
        let mut body_start_existing: Option<usize> = None;
        let counts_tail = &self.blocks[counts_blk].body[counts_pos + 1..];
        if let Some(Term::CondBr(cond, t, f)) = self.blocks[counts_blk].term
            && t != f
            && self.blocks[t].phis.is_empty()
            && self.blocks[t].body.is_empty()
            && matches!(self.blocks[t].term, Some(Term::Ret))
            && preds[t].len() == 1
            && preds[t][0] == counts_blk
            && let V::Inst(cid) = cond
            && counts_tail.len() == 1
            && counts_tail[0] == cid
            && let Op::Cmp(pred::EQ, a, b) = self.insts[cid as usize].op
            && ((a == out_v && self.int_value(b) == Some(0))
                || (b == out_v && self.int_value(a) == Some(0)))
        {
            empty_ret_blk = Some(t);
            body_start_existing = Some(f);
        }
        // Reject if any mesh write appears in `counts_blk` before `counts_inst`
        // (skipping M1's own synthetic `barrier_inst`).
        for &id in &self.blocks[counts_blk].body[..counts_pos] {
            if Some(id) != barrier_inst && self.class(&effects, id) == opt::Effect::Writes {
                return false;
            }
        }

        // Reverse-BFS from `counts_blk`'s predecessors (excluding `store_blk`) to collect `pre_set`.
        let mut pre_set: HashSet<usize> = HashSet::new();
        let mut q: VecDeque<usize> = VecDeque::new();
        for &p in &preds[counts_blk] {
            if Some(p) == store_blk {
                continue;
            }
            if p == counts_blk {
                return false;
            }
            if pre_set.insert(p) {
                q.push_back(p);
            }
        }
        while let Some(cur) = q.pop_front() {
            for &p in &preds[cur] {
                if p == counts_blk || Some(p) == store_blk {
                    return false;
                }
                if pre_set.insert(p) {
                    q.push_back(p);
                }
            }
        }
        if counts_blk != 0 && !pre_set.contains(&0) {
            return false;
        }
        // Verify `pre_set` is a closed, write-free, return-free DAG feeding only `counts_blk` (and `store_blk`).
        for &b in &pre_set {
            if write_blocks.contains(&b) || matches!(self.blocks[b].term, Some(Term::Ret)) {
                return false;
            }
            for &s in successors(self.blocks[b].term).iter() {
                let ok = pre_set.contains(&s)
                    || s == counts_blk
                    || (Some(s) == store_blk && Some(b) == pre_alloc_end_blk);
                if !ok {
                    return false;
                }
            }
        }
        // Verify every phi in `pre_set` and `counts_blk` only references predecessors in `pre_set`
        // (and when `m1_synthetic_lds`, `counts_blk` has no phis as already checked above).
        for &b in pre_set.iter().chain(std::iter::once(&counts_blk)) {
            for &pid in &self.blocks[b].phis {
                let Op::Phi(ref inc) = self.insts[pid as usize].op else {
                    return false;
                };
                if inc.iter().any(|&(_, from)| !pre_set.contains(&from)) {
                    return false;
                }
            }
        }
        // Kahn's topological sort of `pre_set` (proves acyclic + gives clone order).
        let mut indeg: HashMap<usize, usize> = pre_set.iter().map(|&b| (b, 0)).collect();
        for &b in &pre_set {
            for &s in successors(self.blocks[b].term).iter() {
                if let Some(d) = indeg.get_mut(&s) {
                    *d += 1;
                }
            }
        }
        let mut topo_q: VecDeque<usize> = indeg
            .iter()
            .filter(|&(_, &d)| d == 0)
            .map(|(&b, _)| b)
            .collect();
        let mut pre_topo: Vec<usize> = Vec::with_capacity(pre_set.len());
        while let Some(b) = topo_q.pop_front() {
            pre_topo.push(b);
            for &s in successors(self.blocks[b].term).iter() {
                if let Some(d) = indeg.get_mut(&s) {
                    *d -= 1;
                    if *d == 0 {
                        topo_q.push_back(s);
                    }
                }
            }
        }
        if pre_topo.len() != pre_set.len() {
            return false;
        }

        // Partition remaining reachable blocks into `body_set` and verify no back-edge enters prologue.
        let mut body_set: HashSet<usize> = HashSet::new();
        for b in (0..old_n).filter(|&b| reached[b]) {
            if !pre_set.contains(&b)
                && b != counts_blk
                && Some(b) != store_blk
                && Some(b) != empty_ret_blk
            {
                body_set.insert(b);
            }
        }
        for &b in &body_set {
            for &s in successors(self.blocks[b].term).iter() {
                if pre_set.contains(&s) || s == counts_blk || Some(s) == store_blk || Some(s) == empty_ret_blk {
                    return false;
                }
            }
        }
        // Normal returns inside the body (excluding `empty_ret_blk` and `loop_abort_block`).
        let mut body_normal_rets = 0usize;
        for &b in &ret_blocks {
            if Some(b) == empty_ret_blk || Some(b) == self.loop_abort_block {
                continue;
            }
            if body_set.contains(&b) || (b == counts_blk && empty_ret_blk.is_none()) {
                body_normal_rets += 1;
            } else {
                return false;
            }
        }
        if body_normal_rets == 0 {
            return false;
        }
        if !wave_first_insts.is_empty() && body_normal_rets > 1 {
            return false;
        }

        // Check whether every mesh export uses `tid` directly -> unlocks dynamic pass limit `ceil(max(v,p)/32)`.
        let all_exports_use_tid = !export_idx_vals.is_empty()
            && export_idx_vals
                .iter()
                .all(|v| matches!(v, V::Inst(id) if tid_insts.contains(id)));

        // Helper to emit dynamic pass limit `umin(passes, (umax(v, p) + 31) >> 5)` in `blk`.
        let emit_limit = |m: &mut Module, blk: usize, fv: V, fp: V| -> V {
            if !all_exports_use_tid {
                return m.i32(passes);
            }
            let fty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(fty);
            let bin_fn = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
            let op_umax = m.i32(39);
            let op_umin = m.i32(40);
            let max_vp = m.call(blk, bin_fn, vec![op_umax, fv, fp]);
            let k31 = m.i32(31);
            let k5 = m.i32(5);
            let plus31 = m.bin(blk, Bin::Add, max_vp, k31);
            let needed = m.bin(blk, Bin::LShr, plus31, k5);
            let max_passes = m.i32(passes);
            m.call(blk, bin_fn, vec![op_umin, needed, max_passes])
        };

        // Check if prologue (`pre_set` + `counts_blk` up to `counts_inst`) references `tid_insts`.
        let mut pre_uses_tid = false;
        if !m1_synthetic_lds {
            for &b in pre_set.iter().chain(std::iter::once(&counts_blk)) {
                let body_slice: &[u32] = if b == counts_blk {
                    &self.blocks[b].body[..=counts_pos]
                } else {
                    &self.blocks[b].body
                };
                for &id in self.blocks[b].phis.iter().chain(body_slice) {
                    if tid_insts.contains(&id) {
                        continue;
                    }
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(dep) = v
                            && tid_insts.contains(&dep)
                        {
                            pre_uses_tid = true;
                        }
                    });
                }
                if b != counts_blk
                    && let Some(Term::CondBr(V::Inst(cid), _, _)) = self.blocks[b].term
                    && tid_insts.contains(&cid)
                {
                    pre_uses_tid = true;
                }
            }
        }

        // --- Subcase 2A: Pure group-uniform prologue (no LDS, no tid use before counts_inst) ---
        if !m1_synthetic_lds && !pre_uses_tid {
            // Emit `lane` at start of block 0.
            let fty = self.func_ty(i32t, vec![i32t]);
            self.ptr(fty);
            let flat_fn = self.function(
                "dx.op.flattenedThreadIdInGroup.i32",
                fty,
                Some(Attr::ReadNone),
                false,
            );
            let V::Func(flat_fn_id) = flat_fn else {
                return false;
            };
            let op96 = self.i32(96);
            let lane_id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: i32t,
                op: Op::Call(flat_fn_id, vec![op96]),
                precise: false,
            });
            self.blocks[0].body.insert(0, lane_id);
            let lane = V::Inst(lane_id);

            // Split `counts_blk` after `counts_inst` if there is no `empty_ret_blk`.
            let body_start = if let Some(bs) = body_start_existing {
                bs
            } else {
                let tail_body: Vec<u32> = self.blocks[counts_blk].body.drain(counts_pos + 1..).collect();
                let tail_term = self.blocks[counts_blk].term.take();
                let bs = self.new_block();
                self.blocks[bs].body = tail_body;
                self.blocks[bs].term = tail_term;
                for &b in &body_set {
                    for &pid in &self.blocks[b].phis {
                        if let Op::Phi(inc) = &mut self.insts[pid as usize].op {
                            for (_, from) in inc.iter_mut() {
                                if *from == counts_blk {
                                    *from = bs;
                                }
                            }
                        }
                    }
                }
                body_set.insert(bs);
                bs
            };

            let loop_header = self.new_block();
            let loop_latch = self.new_block();
            let exit_block = self.new_block();

            // Emit `limit` in `counts_blk` BEFORE its terminator (and before `is_empty` cmp if present).
            let saved_tail = if empty_ret_blk.is_some() {
                self.blocks[counts_blk].body.pop()
            } else {
                None
            };
            let limit = emit_limit(self, counts_blk, out_v, out_p);
            if let Some(cmp_id) = saved_tail {
                self.blocks[counts_blk].body.push(cmp_id);
            }

            if let Some(er) = empty_ret_blk {
                let Some(Term::CondBr(cond, t, f)) = self.blocks[counts_blk].term else {
                    unreachable!()
                };
                debug_assert_eq!(t, er);
                debug_assert_eq!(f, body_start);
                self.blocks[counts_blk].term = Some(Term::CondBr(cond, er, loop_header));
                for &pid in &self.blocks[body_start].phis {
                    if let Op::Phi(inc) = &mut self.insts[pid as usize].op {
                        for (_, from) in inc.iter_mut() {
                            if *from == counts_blk {
                                *from = loop_header;
                            }
                        }
                    }
                }
            } else if all_exports_use_tid {
                let zero = self.i32(0);
                let has_work = self.cmp(counts_blk, pred::IUGT, limit, zero);
                self.terminate(counts_blk, Term::CondBr(has_work, loop_header, exit_block));
            } else {
                self.terminate(counts_blk, Term::Br(loop_header));
            }

            let iter = self.phi(loop_header, i32t);
            let five = self.i32(5);
            let base = self.bin(loop_header, Bin::Shl, iter, five);
            let flat = self.bin(loop_header, Bin::Add, lane, base);
            self.terminate(loop_header, Term::Br(body_start));

            let one = self.i32(1);
            let next_iter = self.bin(loop_latch, Bin::Add, iter, one);
            let cont = self.cmp(loop_latch, pred::IULT, next_iter, limit);
            self.terminate(loop_latch, Term::CondBr(cont, loop_header, exit_block));
            self.terminate(exit_block, Term::Ret);

            let zero = self.i32(0);
            self.set_phi(iter, vec![(zero, counts_blk), (next_iter, loop_latch)]);

            // Remove original tid calls from all blocks and clean unreachable blocks.
            for b in 0..old_n {
                if !reached[b] {
                    self.blocks[b].phis.clear();
                    self.blocks[b].body.clear();
                    self.blocks[b].term = Some(Term::Ret);
                    continue;
                }
                self.blocks[b].body.retain(|id| !tid_insts.contains(id));
            }
            self.blocks[body_start].body.retain(|id| !tid_insts.contains(id));

            for &b in &body_set {
                if matches!(self.blocks[b].term, Some(Term::Ret))
                    && Some(b) != self.loop_abort_block
                {
                    self.blocks[b].term = Some(Term::Br(loop_latch));
                }
                if let Some(Term::CondBr(ref mut c, _, _)) = self.blocks[b].term
                    && let V::Inst(id) = *c
                    && tid_insts.contains(&id)
                {
                    *c = flat;
                }
                let ids: Vec<u32> = self.blocks[b]
                    .phis
                    .iter()
                    .chain(&self.blocks[b].body)
                    .copied()
                    .collect();
                for id in ids {
                    map_operands(&mut self.insts[id as usize].op, |v| {
                        if let V::Inst(orig) = *v
                            && tid_insts.contains(&orig)
                        {
                            *v = flat;
                        }
                    });
                }
            }
            return true;
        }

        // --- Subcase 2B: Clone prologue DAG with `tid = 0`, hoist `setMeshOutputCounts`, strip M1 LDS/barrier ---
        // 1. Move original block 0 into `old_entry`.
        let old0_body = std::mem::take(&mut self.blocks[0].body);
        let old0_term = self.blocks[0].term.take();
        let old_entry = self.new_block();
        self.blocks[old_entry].body = old0_body;
        self.blocks[old_entry].term = old0_term;
        for b in (1..old_n).filter(|&b| reached[b]) {
            for &pid in &self.blocks[b].phis {
                if let Op::Phi(inc) = &mut self.insts[pid as usize].op {
                    for (_, from) in inc.iter_mut() {
                        if *from == 0 {
                            *from = old_entry;
                        }
                    }
                }
            }
        }
        let orig_b = |b: usize| if b == 0 { old_entry } else { b };

        // 2. Allocate cloned blocks (`clone_map[0] = 0`).
        let mut clone_map: HashMap<usize, usize> = HashMap::new();
        for &b in &pre_topo {
            let dst = if b == 0 { 0 } else { self.new_block() };
            clone_map.insert(b, dst);
        }
        let clone_alloc = if counts_blk == 0 {
            clone_map.insert(0, 0);
            0
        } else {
            let dst = self.new_block();
            clone_map.insert(counts_blk, dst);
            dst
        };

        // Emit `lane = flattenedThreadIdInGroup()` in new entry block 0.
        let fty = self.func_ty(i32t, vec![i32t]);
        self.ptr(fty);
        let flat_fn = self.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            fty,
            Some(Attr::ReadNone),
            false,
        );
        let op96 = self.i32(96);
        let lane = self.call(0, flat_fn, vec![op96]);

        // 3. Clone `pre_topo` and `counts_blk` prefix (up to before barrier / counts_inst) with `tid -> 0`.
        let zero = self.i32(0);
        let mut val_map: HashMap<u32, V> = HashMap::new();
        for &t in &tid_insts {
            val_map.insert(t, zero);
        }
        let map_v = |v: V, vm: &HashMap<u32, V>| -> V {
            if let V::Inst(id) = v
                && let Some(&nv) = vm.get(&id)
            {
                nv
            } else {
                v
            }
        };

        let mut slice_order: Vec<usize> = pre_topo.clone();
        slice_order.push(counts_blk);
        for &b in &slice_order {
            let src_b = orig_b(b);
            let dst_b = clone_map[&b];
            // Clone phis (only in `pre_topo`, `counts_blk` has no phis or only from `pre_topo`).
            let src_phis = self.blocks[src_b].phis.clone();
            for pid in src_phis {
                let ty = self.insts[pid as usize].ty;
                let Op::Phi(ref inc) = self.insts[pid as usize].op else {
                    unreachable!()
                };
                let new_inc: Vec<(V, usize)> = inc
                    .iter()
                    .map(|&(v, from)| {
                        let orig_from = if from == old_entry { 0 } else { from };
                        (map_v(v, &val_map), clone_map[&orig_from])
                    })
                    .collect();
                let new_phi = self.phi(dst_b, ty);
                self.set_phi(new_phi, new_inc);
                val_map.insert(pid, new_phi);
            }
            // Clone body instructions (stopping before `barrier_inst` or `counts_inst` in `counts_blk`).
            let stop_at = if b == counts_blk {
                if let Some(bi) = barrier_inst {
                    self.blocks[src_b].body.iter().position(|&id| id == bi).unwrap_or(counts_pos)
                } else {
                    counts_pos
                }
            } else {
                self.blocks[src_b].body.len()
            };
            let src_body: Vec<u32> = self.blocks[src_b].body[..stop_at].to_vec();
            for id in src_body {
                if tid_insts.contains(&id) {
                    continue;
                }
                if let Op::Call(f, ref args) = self.insts[id as usize].op
                    && self.funcs[f as usize].name.starts_with("dx.op.waveReadLaneFirst")
                    && let Some(&arg) = args.get(1)
                {
                    let mapped = map_v(arg, &val_map);
                    val_map.insert(id, mapped);
                    continue;
                }
                let mut cloned = self.insts[id as usize].clone();
                map_operands(&mut cloned.op, |v| {
                    *v = map_v(*v, &val_map);
                });
                let new_id = self.insts.len() as u32;
                self.insts.push(cloned);
                self.blocks[dst_b].body.push(new_id);
                val_map.insert(id, V::Inst(new_id));
            }
            // Clone terminator (for `pre_topo` blocks only; `clone_alloc` gets its own terminator below).
            if b != counts_blk {
                if Some(b) == pre_alloc_end_blk {
                    self.terminate(dst_b, Term::Br(clone_alloc));
                } else {
                    match self.blocks[src_b].term {
                        Some(Term::Br(t)) => self.terminate(dst_b, Term::Br(clone_map[&t])),
                        Some(Term::CondBr(c, t, f)) => {
                            let mc = map_v(c, &val_map);
                            self.terminate(dst_b, Term::CondBr(mc, clone_map[&t], clone_map[&f]));
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }

        // 4. Emit hoisted `setMeshOutputCounts(final_v, final_p)`, `limit`, and optional empty early-return in `clone_alloc`.
        let final_v = map_v(pre_counts.0, &val_map);
        let final_p = map_v(pre_counts.1, &val_map);
        let counts_inst_cloned = {
            let mut inst = self.insts[counts_inst as usize].clone();
            if let Op::Call(_, ref mut args) = inst.op {
                args[1] = final_v;
                args[2] = final_p;
            }
            let new_id = self.insts.len() as u32;
            self.insts.push(inst);
            self.blocks[clone_alloc].body.push(new_id);
            new_id
        };
        let _ = counts_inst_cloned;
        let limit = emit_limit(self, clone_alloc, final_v, final_p);

        let loop_header = self.new_block();
        let loop_latch = self.new_block();
        let exit_block = self.new_block();

        if empty_ret_blk.is_some() {
            let is_empty = self.cmp(clone_alloc, pred::EQ, final_v, zero);
            let clone_empty = self.new_block();
            self.terminate(clone_empty, Term::Ret);
            self.terminate(clone_alloc, Term::CondBr(is_empty, clone_empty, loop_header));
        } else if all_exports_use_tid {
            let has_work = self.cmp(clone_alloc, pred::IUGT, limit, zero);
            self.terminate(clone_alloc, Term::CondBr(has_work, loop_header, exit_block));
        } else {
            self.terminate(clone_alloc, Term::Br(loop_header));
        }

        // 5. Wire outer wave32 loop: `loop_header -> old_entry -> ... -> loop_latch -> exit_block`.
        let iter = self.phi(loop_header, i32t);
        let five = self.i32(5);
        let base = self.bin(loop_header, Bin::Shl, iter, five);
        let flat = self.bin(loop_header, Bin::Add, lane, base);
        self.terminate(loop_header, Term::Br(old_entry));

        let one = self.i32(1);
        let next_iter = self.bin(loop_latch, Bin::Add, iter, one);
        let cont = self.cmp(loop_latch, pred::IULT, next_iter, limit);
        self.terminate(loop_latch, Term::CondBr(cont, loop_header, exit_block));
        self.terminate(exit_block, Term::Ret);
        self.set_phi(iter, vec![(zero, clone_alloc), (next_iter, loop_latch)]);

        // 6. Patch original body: strip M1 LDS/barrier/setMeshOutputCounts/empty_ret, rewrite tid -> flat & lds_loads -> final_v/p.
        let mut dead_blks: HashSet<usize> = HashSet::new();
        if let Some(sb) = store_blk {
            dead_blks.insert(sb);
            let end_orig = orig_b(pre_alloc_end_blk.expect("checked"));
            self.blocks[end_orig].term = Some(Term::Br(orig_b(counts_blk)));
        }
        if let Some(er) = empty_ret_blk {
            dead_blks.insert(er);
            let bs = body_start_existing.expect("checked");
            self.blocks[orig_b(counts_blk)].term = Some(Term::Br(bs));
        }
        let counts_orig = orig_b(counts_blk);
        self.blocks[counts_orig].body.retain(|&id| {
            id != counts_inst
                && Some(id) != barrier_inst
                && !lds_v_loads.contains(&id)
                && !lds_p_loads.contains(&id)
                && !lds_geps.contains_key(&id)
        });
        // If `counts_orig` had the old `is_empty` cmp for `empty_ret_blk`, drop it too.
        if empty_ret_blk.is_some()
            && let Some(&last_id) = self.blocks[counts_orig].body.last()
            && let Op::Cmp(pred::EQ, a, b) = self.insts[last_id as usize].op
            && ((a == out_v && self.int_value(b) == Some(0))
                || (b == out_v && self.int_value(a) == Some(0)))
        {
            self.blocks[counts_orig].body.pop();
        }

        for b in 1..old_n {
            if !reached[b] || dead_blks.contains(&b) {
                self.blocks[b].phis.clear();
                self.blocks[b].body.clear();
                self.blocks[b].term = Some(Term::Ret);
                continue;
            }
            self.blocks[b].body.retain(|id| !tid_insts.contains(id));
        }
        self.blocks[old_entry].body.retain(|id| !tid_insts.contains(id));

        let rewrite_val = |v: &mut V| {
            if let V::Inst(orig) = *v {
                if tid_insts.contains(&orig) {
                    *v = flat;
                } else if lds_v_loads.contains(&orig) {
                    *v = final_v;
                } else if lds_p_loads.contains(&orig) {
                    *v = final_p;
                }
            }
        };

        for b in (1..old_n)
            .filter(|&b| reached[b] && !dead_blks.contains(&b))
            .chain(std::iter::once(old_entry))
        {
            if matches!(self.blocks[b].term, Some(Term::Ret))
                && Some(b) != self.loop_abort_block
            {
                self.blocks[b].term = Some(Term::Br(loop_latch));
            }
            if let Some(Term::CondBr(ref mut c, _, _)) = self.blocks[b].term {
                rewrite_val(c);
            }
            let ids: Vec<u32> = self.blocks[b]
                .phis
                .iter()
                .chain(&self.blocks[b].body)
                .copied()
                .collect();
            for id in ids {
                map_operands(&mut self.insts[id as usize].op, |v| rewrite_val(v));
            }
        }

        // 7. Remove the synthetic `[2 x i32]` LDS global and shift higher global indices down by 1.
        if let Some(g_lds) = lds_idx {
            self.globals.remove(g_lds as usize);
            for inst in &mut self.insts {
                map_operands(&mut inst.op, |v| {
                    if let V::Global(ref mut g) = *v
                        && *g > g_lds
                    {
                        *g -= 1;
                    }
                });
            }
        }
        true
    }

    /// Test-only: runs the module as one lane whose `flattenedThreadIdInGroup` (and
    /// `threadIdInGroup`) is `lane`, over its integer ops and branches, and gives the index
    /// operand of every `emitIndices` (169) and `storeVertexOutput` (171) call it reaches,
    /// in order, as `(opcode, index)`. Other calls give 0; floats are not modelled.
    #[cfg(test)]
    pub(crate) fn mesh_rows_of_lane(&self, lane: i64) -> Vec<(i64, i64)> {
        let mut vals: HashMap<u32, i64> = HashMap::new();
        let get = |vals: &HashMap<u32, i64>, v: V| match v {
            V::Inst(i) => vals.get(&i).copied().unwrap_or(0),
            _ => self.int_value(v).unwrap_or(0),
        };
        let mut out = Vec::new();
        let (mut b, mut prev) = (0usize, usize::MAX);
        for _ in 0..100_000 {
            let incoming: Vec<(u32, i64)> = self.blocks[b]
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(inc) = &self.insts[p as usize].op else { unreachable!() };
                    let v = inc.iter().find(|(_, from)| *from == prev).map(|&(v, _)| v);
                    (p, v.map_or(0, |v| get(&vals, v)))
                })
                .collect();
            vals.extend(incoming);
            for &i in &self.blocks[b].body {
                let x = match &self.insts[i as usize].op {
                    Op::Bin(op, l, r) => {
                        let (l, r) = (get(&vals, *l) as u32, get(&vals, *r) as u32);
                        i64::from(match op {
                            Bin::Add => l.wrapping_add(r),
                            Bin::Sub => l.wrapping_sub(r),
                            Bin::Mul => l.wrapping_mul(r),
                            Bin::Shl => l.wrapping_shl(r),
                            Bin::LShr => l.wrapping_shr(r),
                            Bin::And => l & r,
                            Bin::Or => l | r,
                            Bin::Xor => l ^ r,
                            _ => 0,
                        })
                    }
                    Op::Cmp(p, l, r) => {
                        let (l, r) = (get(&vals, *l) as u32, get(&vals, *r) as u32);
                        i64::from(match *p {
                            pred::EQ => l == r,
                            pred::NE => l != r,
                            pred::IUGT => l > r,
                            pred::IUGE => l >= r,
                            pred::IULT => l < r,
                            pred::IULE => l <= r,
                            pred::SGT => (l as i32) > (r as i32),
                            pred::SGE => (l as i32) >= (r as i32),
                            pred::SLT => (l as i32) < (r as i32),
                            pred::SLE => (l as i32) <= (r as i32),
                            _ => false,
                        })
                    }
                    Op::Select(c, t, f) => get(&vals, if get(&vals, *c) != 0 { *t } else { *f }),
                    Op::Cast(_, v) => get(&vals, *v),
                    Op::Call(_, args) => match args.first().and_then(|&a| self.int_value(a)) {
                        Some(95 | 96) => lane,
                        Some(code @ 169) => {
                            out.push((code, get(&vals, args[1])));
                            0
                        }
                        Some(code @ 171) => {
                            out.push((code, get(&vals, *args.last().unwrap())));
                            0
                        }
                        _ => 0,
                    },
                    _ => 0,
                };
                vals.insert(i, x);
            }
            prev = b;
            b = match self.blocks[b].term {
                Some(Term::Br(t)) => t,
                Some(Term::CondBr(c, t, f)) => {
                    if get(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
                Some(Term::Ret) | None => return out,
            };
        }
        panic!("lane {lane} did not return");
    }

    /// Test-only counts for mesh LocalSize=32 folding verification:
    /// `(set_mesh_counts_in_block0, total_set_mesh_counts, flat_tid_calls, reached_blocks)`.
    #[cfg(test)]
    pub(crate) fn mesh_fold_summary(&self) -> (usize, usize, usize, usize) {
        let reached = self.reached();
        let mut counts_b0 = 0;
        let mut counts_all = 0;
        let mut flat_calls = 0;
        let mut n_reached = 0;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            n_reached += 1;
            for &i in &blk.body {
                let code = match &self.insts[i as usize].op {
                    Op::Call(_, args) => args.first().and_then(|&a| self.int_value(a)),
                    _ => None,
                };
                match code {
                    Some(168) => {
                        counts_all += 1;
                        if b == 0 {
                            counts_b0 += 1;
                        }
                    }
                    Some(96) => flat_calls += 1,
                    _ => {}
                }
            }
        }
        (counts_b0, counts_all, flat_calls, n_reached)
    }

    pub fn write(&self) -> Vec<u8> {
        let est_words = self
            .insts
            .len()
            .saturating_mul(4)
            .saturating_add(self.consts.len().saturating_mul(2))
            .saturating_add(self.mds.len().saturating_mul(4))
            .saturating_add(256);
        let mut w = Writer::with_capacity(est_words);
        // Reusable scratch buffer for variable-length records across all blocks.
        let mut r: Vec<u64> = Vec::with_capacity(16);
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            r.clear();
            r.extend([id, 0xFFFF_FFFF]);
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Half => w.record(10, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    r.clear();
                    r.push(0);
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record_bytes(19, &[], n.as_bytes());
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    r.clear();
                    r.extend([0, u64::from(ret.0)]);
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record_bytes(2, &[], b"dxil-ms-dx");
        w.record_bytes(
            3,
            &[],
            b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
        );
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (u64::from(!g.mutable), first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Half(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    r.clear();
                    r.extend(ids.iter().map(|&i| const_id(i)));
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                blk.phis.is_empty() && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
                // Not into the latch of another loop: one block would close
                // two loops (see `split_shared_latches`).
                && !succs(*p).iter().any(|&s| s != b && pos[s] <= pos[*p])
            {
                fold[b] = Some((*p, h));
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record_bytes(1, &[], s.as_bytes()),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    r.clear();
                    r.extend(ops.iter().map(|o| o.map_or(0, |m| u64::from(m.0) + 1)));
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record_bytes(4, &[], name.as_bytes());
            r.clear();
            r.extend(nodes.iter().map(|m| u64::from(m.0)));
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        .enumerate()
        {
            w.record_bytes(6, &[id as u64], kind.as_bytes());
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            w.record_bytes(1, &[i as u64], name.as_bytes());
        }
        w.exit();

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => {
                        let is_fp = matches!(
                            self.types[inst.ty.0 as usize],
                            TypeDef::Float | TypeDef::Half | TypeDef::Double
                        );
                        let is_fp_op = matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv);
                        if is_fp && is_fp_op && !inst.precise && super::fast_math() {
                            // LLVM 3.7 FastMathFlags: UnsafeAlgebra|NoNaNs|NoInfs|NoSignedZeros|AllowReciprocal (0x1F = `fast`)
                            w.record(2, &[rel(*a), rel(*b), *op as u64, 0x1F]);
                        } else {
                            w.record(2, &[rel(*a), rel(*b), *op as u64]);
                        }
                    }
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

fn map_operands(op: &mut Op, mut f: impl FnMut(&mut V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(a);
            f(b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(f),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| f(&mut x.0)),
        Op::Gep(_, p, idx) => {
            f(p);
            idx.iter_mut().for_each(f);
        }
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, index of its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn with_capacity(words: usize) -> Self {
        Self {
            words: Vec::with_capacity(words),
            cur: 0,
            bits: 0,
            stack: Vec::with_capacity(4),
        }
    }

    #[inline]
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    #[inline]
    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width <= 32 && (width == 64 || v >> width == 0));
        self.cur |= v << self.bits;
        self.bits += width;
        if self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        if v < hi {
            self.emit(v, width);
            return;
        }
        while v >= hi {
            self.emit((v & (hi - 1)) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    /// An unabbreviated record with `prefix` operands followed by raw bytes
    /// encoded as VBR6 operands (bit-exact with `chars()` without allocating).
    fn record_bytes(&mut self, code: u64, prefix: &[u64], bytes: &[u8]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr((prefix.len() + bytes.len()) as u64, 6);
        for &o in prefix {
            self.vbr(o, 6);
        }
        for &b in bytes {
            self.vbr(u64::from(b), 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_record_bytes_and_finish_match_reference() {
        let payloads: &[(&[u64], &[u8])] = &[
            (&[], b""),
            (&[], b"dxil-ms-dx"),
            (&[0], b"dbg"),
            (&[42, 999], b"dx.op.rawBufferLoad.i32"),
            (
                &[],
                b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
            ),
        ];
        for &(prefix, bytes) in payloads {
            let mut w_new = Writer::with_capacity(16);
            w_new.enter(MODULE_BLOCK, 3);
            w_new.record_bytes(6, prefix, bytes);
            w_new.exit();
            let got = w_new.finish();

            let mut w_ref = Writer::default();
            w_ref.enter(MODULE_BLOCK, 3);
            let mut ops = prefix.to_vec();
            ops.extend(bytes.iter().map(|&b| u64::from(b)));
            w_ref.record(6, &ops);
            w_ref.exit();
            w_ref.align();
            let expected: Vec<u8> = w_ref.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn primitive_type_cache_preserves_insertion_order_and_single_latches() {
        let mut m = Module::default();
        let f = m.float();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let i8t = m.int(8);
        let void = m.void();
        assert_eq!(m.types, vec![TypeDef::Float, TypeDef::Int(32), TypeDef::Int(1), TypeDef::Int(8), TypeDef::Void]);
        assert_eq!(m.float(), f);
        assert_eq!(m.int(32), i32t);
        assert_eq!(m.int(1), i1t);
        assert_eq!(m.int(8), i8t);
        assert_eq!(m.void(), void);

        // Nested loop with shared latch (triggers split_shared_latches + unify_latches).
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let entry = m.new_block();
        let outer = m.new_block();
        let inner = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let zero = m.i32(0);
        let one = m.i32(1);
        let p_outer = m.phi(outer, i32t);
        let p_inner = m.phi(inner, i32t);
        let next = m.bin(latch, Bin::Add, p_inner, one);
        let c1 = m.cmp(latch, pred::IULT, next, one);
        let c2 = m.cmp(outer, pred::EQ, p_outer, zero);
        m.terminate(entry, Term::Br(outer));
        m.terminate(outer, Term::CondBr(c2, inner, exit));
        m.terminate(inner, Term::Br(latch));
        m.terminate(latch, Term::CondBr(c1, inner, outer));
        m.terminate(exit, Term::Ret);
        m.set_phi(p_outer, vec![(zero, entry), (next, latch)]);
        m.set_phi(p_inner, vec![(p_outer, outer), (next, latch)]);

        m.single_latches();
        let bytes = m.write();
        assert!(bytes.starts_with(b"BC\xC0\xDE"));
    }

    #[test]
    fn mod4_mask_tracks_even_and_zero_mod4_expressions() {
        use std::collections::HashSet;
        let mut m = Module::default();
        let i32t = m.int(32);
        let b = m.new_block();
        let unk = m.phi(b, i32t);
        let shift = m.phi(b, i32t);
        let zero_mod4: HashSet<V> = [shift].into_iter().collect();

        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let k3 = m.i32(3);
        let k4 = m.i32(4);

        assert_eq!(m.mod4_mask(k3, &zero_mod4), 1 << 3);
        assert_eq!(m.mod4_mask(shift, &zero_mod4), 0b0001);
        assert_eq!(m.mod4_mask(unk, &zero_mod4), 0b1111);

        // `(unk << 1) + 4 + shift` is always even (0 or 2 mod 4, never 3 mod 4).
        let sh1 = m.bin(b, Bin::Shl, unk, k1);
        assert_eq!(m.mod4_mask(sh1, &zero_mod4), 0b0101);
        let plus4 = m.bin(b, Bin::Add, sh1, k4);
        let biased = m.bin(b, Bin::Add, plus4, shift);
        assert_eq!(m.mod4_mask(biased, &zero_mod4), 0b0101);
        assert_eq!(m.mod4_mask(biased, &zero_mod4) & (1 << 3), 0);

        // `select(cond, plus4, biased)` stays even.
        let cond = m.cmp(b, pred::IULT, biased, shift);
        let sel = m.select(b, cond, plus4, biased);
        assert_eq!(m.mod4_mask(sel, &zero_mod4), 0b0101);

        // `(unk << 1) | 1` can be 1 or 3 mod 4 (must keep straddle load).
        let odd = m.bin(b, Bin::Or, sh1, k1);
        assert_eq!(m.mod4_mask(odd, &zero_mod4), 0b1010);
        assert_ne!(m.mod4_mask(odd, &zero_mod4) & (1 << 3), 0);

        // `unk << (1 & 31)` (unfolded shift-mask before opt.rs) still proves even.
        let k31 = m.i32(31);
        let masked1 = m.bin(b, Bin::And, k1, k31);
        let sh1_masked = m.bin(b, Bin::Shl, unk, masked1);
        assert_eq!(m.mod4_mask(sh1_masked, &zero_mod4), 0b0101);

        // `unk << 2` and `unk * 2`
        let sh2 = m.bin(b, Bin::Shl, unk, k2);
        assert_eq!(m.mod4_mask(sh2, &zero_mod4), 0b0001);
        let mul2 = m.bin(b, Bin::Mul, unk, k2);
        assert_eq!(m.mod4_mask(mul2, &zero_mod4), 0b0101);
    }
}
