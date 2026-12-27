use anyhow::{Result, ensure};
use cairo_vm::types::{
    builtin_name::BuiltinName,
    layout_name::LayoutName,
    program::Program,
    relocatable::{MaybeRelocatable as Cell, Relocatable},
};
use cairo_vm::{Felt252, vm::trace::trace_entry::TraceEntry};
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use stwo_cairo_common::builtins::*;
use stwo_cairo_common::memory::MEMORY_ADDRESS_BOUND;

pub struct Raw {
    pub trace: Vec<TraceEntry>,
    pub memory: Vec<Vec<Option<Cell>>>,
    pub reserved: Vec<usize>,
    pub public: HashMap<usize, Vec<(usize, usize)>>,
    pub builtins: BTreeMap<usize, BuiltinName>,
}

fn word(r: &mut impl Read) -> Result<usize> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b).try_into()?)
}

fn address(r: &mut impl Read) -> Result<Relocatable> {
    Ok(Relocatable {
        segment_index: word(r)?.try_into()?,
        offset: word(r)?,
    })
}

pub fn read(mut r: impl Read, layout: LayoutName, program: &Program) -> Result<Raw> {
    use BuiltinName::*;
    let kinds = [
        output,
        pedersen,
        range_check,
        bitwise,
        ec_op,
        poseidon,
        range_check96,
        add_mod,
        mul_mod,
    ];
    let builtins: BTreeMap<_, _> = (2..)
        .zip(
            kinds
                .into_iter()
                .filter(|k| *k != ec_op || layout == LayoutName::all_cairo_stwo),
        )
        .collect();
    let mut available = builtins.values();
    for k in program.iter_builtins() {
        ensure!(available.any(|x| x == k), "layout");
    }
    ensure!(
        program
            .shared_program_data
            .hints_collection
            .hints
            .is_empty(),
        "hints"
    );
    ensure!(word(&mut r)? == 0x31305741524d5643, "magic");
    let (rows, n, count) = (word(&mut r)?, word(&mut r)?, word(&mut r)?);
    ensure!(
        (2..=65536).contains(&rows) && n == builtins.len() + 3 && count < 132000,
        "shape"
    );
    ensure!(program.data_len() <= 65536, "program size");
    let mut trace = Vec::with_capacity(rows);
    for _ in 0..rows {
        let pc = address(&mut r)?;
        let (ap, fp) = (word(&mut r)?, word(&mut r)?);
        ensure!(
            (pc.segment_index as usize) < n
                && ap < MEMORY_ADDRESS_BOUND - program.data_len() - 1
                && fp < MEMORY_ADDRESS_BOUND - program.data_len() - 1,
            "trace"
        );
        trace.push(TraceEntry { pc, ap, fp });
    }
    let first = &trace[0];
    let last = &trace[rows - 1];
    let label = |key| program.get_identifier(key).and_then(|x| x.pc);
    ensure!(
        first.pc.segment_index == 0
            && Some(first.pc.offset) == label("__main__.__start__")
            && (first.ap, first.fp) == (2, 2)
            && last.pc.segment_index == 0
            && Some(last.pc.offset) == label("__main__.__end__")
            && last.fp == 2,
        "trace endpoints"
    );
    let mut memory = Vec::with_capacity(n);
    let mut reserved = Vec::with_capacity(n);
    for i in 0..n {
        let (used, size) = (word(&mut r)?, word(&mut r)?);
        ensure!(used <= size && size <= 262144, "segment size");
        // Refuse malformed shapes before calling the assertion-based adapter.
        let width = match builtins.get(&i) {
            Some(pedersen) => PEDERSEN_BUILTIN_MEMORY_CELLS,
            Some(bitwise) => BITWISE_BUILTIN_MEMORY_CELLS,
            Some(ec_op) => EC_OP_BUILTIN_MEMORY_CELLS,
            Some(poseidon) => POSEIDON_BUILTIN_MEMORY_CELLS,
            Some(add_mod) => ADD_MOD_BUILTIN_MEMORY_CELLS,
            Some(mul_mod) => MUL_MOD_BUILTIN_MEMORY_CELLS,
            _ => 1,
        };
        ensure!(used.is_multiple_of(width), "partial instance");
        reserved.push(size);
        let mut segment = Vec::with_capacity(used);
        for _ in 0..used {
            let mut tag = [0];
            r.read_exact(&mut tag)?;
            segment.push(match tag[0] {
                0 => {
                    ensure!(i <= 2 || i == n - 1, "builtin hole");
                    None
                }
                1 => {
                    let mut bytes = [0; 32];
                    r.read_exact(&mut bytes)?;
                    let x = Felt252::from_bytes_le(&bytes);
                    ensure!(x.to_bytes_le() == bytes, "noncanonical felt");
                    Some(Cell::Int(x))
                }
                2 => Some(Cell::RelocatableValue(address(&mut r)?)),
                _ => anyhow::bail!("cell tag"),
            });
        }
        memory.push(segment);
    }
    ensure!(
        memory[0]
            .iter()
            .map(Option::as_ref)
            .eq(program.iter_data().map(Some)),
        "program"
    );
    for x in memory.iter().flatten().flatten() {
        if let Cell::RelocatableValue(a) = x {
            ensure!(
                reserved
                    .get(a.segment_index as usize)
                    .is_some_and(|s| a.offset <= *s),
                "pointer"
            );
        }
    }
    for t in &trace {
        ensure!(
            memory[t.pc.segment_index as usize]
                .get(t.pc.offset)
                .is_some_and(|c| matches!(c, Some(Cell::Int(_)))),
            "trace pc"
        );
    }
    let k = program.builtins_len();
    ensure!(
        last.ap >= k && count == program.data_len() + 2 + 2 * k + memory[2].len(),
        "public count"
    );
    let stack = &memory[1];
    let points = |idx: usize, seg: usize, off: usize| {
        stack.get(idx) == Some(&Some(Cell::RelocatableValue((seg as isize, off).into())))
    };
    ensure!(
        points(0, 1, 2) && stack.get(1) == Some(&Some(Cell::Int(Felt252::ZERO))),
        "safe call"
    );
    for (j, name) in program.iter_builtins().enumerate() {
        let (&seg, _) = builtins.iter().find(|(_, x)| *x == name).unwrap();
        ensure!(
            points(2 + j, seg, 0) && points(last.ap - k + j, seg, memory[seg].len()),
            "builtin bounds"
        );
    }
    let mut public = HashMap::<usize, Vec<_>>::new();
    for (seg, offsets) in [
        (0, 0..program.data_len()),
        (1, 0..2 + k),
        (1, last.ap - k..last.ap),
        (2, 0..memory[2].len()),
    ] {
        for off in offsets {
            let a = address(&mut r)?;
            ensure!(
                a.segment_index == seg as isize && a.offset == off && off < memory[seg].len(),
                "public"
            );
            public.entry(seg).or_default().push((off, 0));
        }
    }
    ensure!(r.read(&mut [0])? == 0, "trailing bytes");
    Ok(Raw {
        trace,
        memory,
        reserved,
        public,
        builtins,
    })
}
