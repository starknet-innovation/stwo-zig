//! One prepared, single-owner C VM. Never retain a cell or row across runs.
use crate::raw::{self, Raw, Source};
use anyhow::{Context, Result, ensure};
use cairo_vm::{
    Felt252,
    types::{
        layout_name::LayoutName,
        program::Program,
        relocatable::{MaybeRelocatable as Cell, Relocatable},
    },
    vm::trace::trace_entry::TraceEntry,
};
use std::{
    ffi::{CStr, c_char, c_void},
    ptr::NonNull,
};

#[cfg(not(all(
    target_pointer_width = "64",
    target_endian = "little",
    target_os = "linux"
)))]
compile_error!("the C witness ABI requires little-endian Linux LP64");

#[repr(C)]
struct Felt([u64; 4]);

unsafe extern "C" {
    fn bridge_new(
        code: *const Felt,
        n: usize,
        entry: usize,
        end: usize,
        mask: u32,
        ec: i32,
    ) -> *mut c_void;
    fn bridge_public_cache(vm: *mut c_void) -> i32;
    fn bridge_free(vm: *mut c_void);
    fn bridge_run(vm: *mut c_void, shape: *mut usize) -> *const c_char;
    fn bridge_row(vm: *const c_void, i: usize, out: *mut usize);
    fn bridge_public(vm: *const c_void, i: usize, out: *mut usize);
    fn bridge_segment(vm: *const c_void, i: usize, out: *mut usize);
    fn bridge_cell(vm: *const c_void, i: usize, j: usize, out: *mut u64) -> i32;
}

pub struct Session<'a> {
    vm: NonNull<c_void>,
    program: &'a Program,
    layout: LayoutName,
}
impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: only bridge_new creates this unique owner.
        unsafe { bridge_free(self.vm.as_ptr()) }
    }
}

impl<'a> Session<'a> {
    pub fn new(program: &'a Program, layout: LayoutName) -> Result<Self> {
        raw::check_program(layout, program)?;
        let mut code = Vec::with_capacity(program.data_len());
        for word in program.iter_data() {
            let bytes = word.get_int().context("program pointer")?.to_bytes_le();
            code.push(Felt(std::array::from_fn(|i| {
                u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap())
            })));
        }
        let mask = raw::KINDS.iter().enumerate().fold(0, |a, (i, k)| {
            a | (u32::from(program.iter_builtins().any(|x| x == k)) << i)
        });
        let label = |name| {
            program
                .get_identifier(name)
                .and_then(|x| x.pc)
                .context("proof labels")
        };
        let (entry, end) = (label("__main__.__start__")?, label("__main__.__end__")?);
        // SAFETY: LP64 repr(C) words. cvm_program validates and copies every word.
        let vm = NonNull::new(unsafe {
            bridge_new(
                code.as_ptr(),
                code.len(),
                entry,
                end,
                mask,
                i32::from(layout == LayoutName::all_cairo_stwo),
            )
        })
        .context("C VM initialization")?;
        Ok(Self {
            vm,
            program,
            layout,
        })
    }
    pub fn public_cache(&mut self) -> Result<()> {
        // SAFETY: the session owns the cache and detaches it on destruction.
        ensure!(
            unsafe { bridge_public_cache(self.vm.as_ptr()) } == 1,
            "builtin cache"
        );
        Ok(())
    }

    pub fn execute(&mut self) -> Result<Raw> {
        let mut shape = [0; 3];
        // SAFETY: exclusive VM access, three writable words. Errors are static C strings.
        let err = unsafe { bridge_run(self.vm.as_ptr(), shape.as_mut_ptr()) };
        if !err.is_null() {
            anyhow::bail!(
                "C runner: {}",
                unsafe { CStr::from_ptr(err) }.to_string_lossy()
            );
        }
        let (layout, program) = (self.layout, self.program);
        raw::import(
            &mut View {
                session: self,
                shape,
            },
            layout,
            program,
        )
    }
}

// The view cannot outlive the exclusive borrow. Every getter checks its index
// against the corresponding count from this successful run.
struct View<'a, 'b> {
    session: &'a mut Session<'b>,
    shape: [usize; 3],
}
impl Source for View<'_, '_> {
    fn shape(&mut self) -> Result<[usize; 3]> {
        Ok(self.shape)
    }
    fn row(&mut self, i: usize) -> Result<TraceEntry> {
        ensure!(i < self.shape[0], "row index");
        let mut x = [0; 4];
        // SAFETY: in-bounds row and four writable size_t words.
        unsafe { bridge_row(self.session.vm.as_ptr(), i, x.as_mut_ptr()) }
        Ok(TraceEntry {
            pc: (isize::try_from(x[0])?, x[1]).into(),
            ap: x[2],
            fp: x[3],
        })
    }
    fn public(&mut self, i: usize) -> Result<Relocatable> {
        ensure!(i < self.shape[2], "public index");
        let mut x = [0; 2];
        // SAFETY: valid public index and space for both address components.
        unsafe { bridge_public(self.session.vm.as_ptr(), i, x.as_mut_ptr()) }
        Ok((isize::try_from(x[0])?, x[1]).into())
    }
    fn segment(&mut self, i: usize) -> Result<(usize, usize)> {
        ensure!(i < self.shape[1], "segment index");
        let mut x = [0; 2];
        // SAFETY: valid segment, two writable words.
        unsafe { bridge_segment(self.session.vm.as_ptr(), i, x.as_mut_ptr()) }
        Ok((x[0], x[1]))
    }
    fn cell(&mut self, i: usize, j: usize) -> Result<Option<Cell>> {
        let mut x = [0; 4];
        // SAFETY: cvm_read handles absent cells. The shim copies at most four words.
        match unsafe { bridge_cell(self.session.vm.as_ptr(), i, j, x.as_mut_ptr()) } {
            0 => Ok(None),
            1 => {
                let bytes = std::array::from_fn(|i| x[i / 8].to_le_bytes()[i % 8]);
                let f = Felt252::from_bytes_le(&bytes);
                ensure!(f.to_bytes_le() == bytes, "noncanonical felt");
                Ok(Some(Cell::Int(f)))
            }
            2 => Ok(Some(Cell::RelocatableValue(
                (isize::try_from(x[0])?, x[1] as usize).into(),
            ))),
            _ => anyhow::bail!("cell tag"),
        }
    }
}
