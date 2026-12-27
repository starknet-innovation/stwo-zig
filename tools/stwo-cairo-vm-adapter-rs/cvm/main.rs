mod compact;
#[cfg(feature = "proof")]
mod proof;
mod raw;
mod session;

use anyhow::{Result, ensure};
use cairo_vm::cairo_run::{Cairo0RunConfig, cairo_run_program};
use cairo_vm::hint_processor::builtin_hint_processor::builtin_hint_processor_definition::BuiltinHintProcessor;
use cairo_vm::types::{builtin_name::BuiltinName, layout_name::LayoutName, program::Program};
use cairo_vm::vm::runners::cairo_runner::RunResources;
use std::io::{self, Read, Write};
use std::time::Instant;
use stwo_cairo_adapter::{ProverInput, PublicSegmentContext, adapter};

fn native(
    w: Option<&raw::Raw>,
    program: &Program,
    layout: LayoutName,
    log: bool,
) -> Result<ProverInput> {
    let config = Cairo0RunConfig {
        layout,
        trace_enabled: true,
        relocate_mem: false,
        relocate_trace: false,
        proof_mode: true,
        fill_holes: true,
        secure_run: Some(true),
        disable_trace_padding: true,
        ..Default::default()
    };
    let mut hints = BuiltinHintProcessor::new(Default::default(), RunResources::new(65536));
    let start = Instant::now();
    let runner = cairo_run_program(program, &config, &mut hints)?;
    let execution = start.elapsed();
    if let Some(w) = w {
        ensure!(runner.get_relocatable_trace()? == w.trace, "native trace");
        ensure!(runner.get_relocatable_memory() == w.memory, "native memory");
        ensure!(
            runner.get_builtin_segments() == w.builtins,
            "native builtins"
        );
        let mut public = runner.vm.segments.public_memory_offsets.clone();
        public.retain(|_, cells| !cells.is_empty());
        ensure!(public == w.public, "native public offsets");
    }
    let start = Instant::now();
    let mut input = adapter::adapt(&runner)?;
    input.public_memory_addresses.sort_unstable();
    if log {
        eprintln!(
            "rust_trace_finish_ns={} rust_adapt_ns={}",
            execution.as_nanos(),
            start.elapsed().as_nanos()
        );
    }
    Ok(input)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() >= 4,
        "direct|direct-frames|public-frames|native-frames|direct-compare|direct-audit|direct-prove|native|compare|convert|audit|prove LAYOUT PROGRAM [EXPECTED_OUTPUT_JSON EXPORT_BLAKE2S]"
    );
    let mode = args[1].as_str();
    let layout = match args[2].as_str() {
        "all_cairo_stwo" => LayoutName::all_cairo_stwo,
        "stwo_no_ecop" => LayoutName::stwo_no_ecop,
        _ => anyhow::bail!("layout"),
    };
    let start = Instant::now();
    let program = {
        let mut bytes = Vec::new();
        std::fs::File::open(&args[3])?
            .take((16 << 20) + 1)
            .read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= 16 << 20, "program file size");
        Program::from_bytes(&bytes, Some("main"))?
    };
    let loaded = start.elapsed();
    if matches!(mode, "native-frames" | "direct-frames" | "public-frames") {
        return frames(&program, layout, mode);
    }
    let input = if matches!(
        mode,
        "direct" | "direct-compare" | "direct-audit" | "direct-prove"
    ) {
        let start = Instant::now();
        let mut vm = session::Session::new(&program, layout)?;
        let setup = start.elapsed();
        let start = Instant::now();
        let w = vm.execute()?;
        eprintln!(
            "program_ns={} setup_ns={} c_trace_import_ns={}",
            loaded.as_nanos(),
            setup.as_nanos(),
            start.elapsed().as_nanos()
        );
        let Some(input) = adapt(
            w,
            &program,
            layout,
            mode.strip_prefix("direct-").unwrap_or(mode),
        )?
        else {
            return Ok(());
        };
        input
    } else if mode == "native" {
        eprintln!("program_ns={}", loaded.as_nanos());
        native(None, &program, layout, true)?
    } else {
        let Some(input) = from_c(&program, layout, &args, loaded)? else {
            return Ok(());
        };
        input
    };
    publish(input, &program, &args)
}

fn from_c(
    program: &Program,
    layout: LayoutName,
    args: &[String],
    loaded: std::time::Duration,
) -> Result<Option<ProverInput>> {
    let start = Instant::now();
    let mode = args[1].as_str();
    let w = match mode {
        #[cfg(feature = "proof")]
        "prove" => proof::read_export(
            program,
            layout,
            args.get(5)
                .ok_or_else(|| anyhow::anyhow!("expected export digest"))?,
        )?,
        "convert" | "compare" | "audit" => raw::read(io::stdin().lock(), layout, program)?,
        _ => anyhow::bail!("mode or missing proof feature"),
    };
    eprintln!(
        "program_ns={} import_ns={}",
        loaded.as_nanos(),
        start.elapsed().as_nanos()
    );
    adapt(w, program, layout, mode)
}

fn adapt(
    mut w: raw::Raw,
    program: &Program,
    layout: LayoutName,
    mode: &str,
) -> Result<Option<ProverInput>> {
    let oracle = (mode == "compare")
        .then(|| native(Some(&w), program, layout, true))
        .transpose()?;
    let mut stages = [("", std::time::Duration::ZERO); 5];
    let mut next = 0;
    let mut time = Instant::now();
    let mut input = adapter::adapt_parts(
        &w.trace,
        &mut w.memory,
        &w.public,
        w.builtins,
        // The upstream sequential implementation avoids initializing Rayon
        // for a short trace. The reference keeps its original parallel route.
        w.trace.len() <= 2048,
        |stage| {
            stages[next] = (stage, time.elapsed());
            next += 1;
            time = Instant::now();
        },
        |table, trace, public| {
            ensure!(
                table
                    .windows(2)
                    .map(|p| (p[1] - p[0]) as usize)
                    .eq(w.reserved.iter().copied()),
                "reserved sizes"
            );
            if mode == "audit" {
                let mut out = io::BufWriter::new(io::stdout().lock());
                writeln!(
                    out,
                    "{}",
                    w.reserved
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(" ")
                )?;
                for (t, r) in w.trace.iter().zip(trace) {
                    writeln!(out, "p {} {} {}", t.pc.segment_index, t.pc.offset, r.pc)?;
                    writeln!(out, "p 1 {} {}", t.ap, r.ap)?;
                    writeln!(out, "p 1 {} {}", t.fp, r.fp)?;
                }
                for ((s, o), key) in w
                    .public
                    .iter()
                    .flat_map(|(s, v)| v.iter().map(move |x| (s, x.0)))
                    .zip(public)
                {
                    writeln!(out, "c {s} {o} {key}")?;
                }
                out.flush()?;
            }
            Ok(())
        },
    )?;
    if mode != "frames" {
        for (name, dt) in stages {
            eprint!("{name}_ns={} ", dt.as_nanos());
        }
        eprintln!();
    }
    input.public_memory_addresses.sort_unstable();
    if let Some(expected) = oracle {
        ensure!(
            serde_json::to_vec(&input)? == serde_json::to_vec(&expected)?,
            "ProverInput mismatch"
        );
        return Ok(None);
    }
    if mode == "audit" {
        return Ok(None);
    }
    Ok(Some(input))
}

fn publish(mut input: ProverInput, program: &Program, args: &[String]) -> Result<()> {
    let mode = args[1].as_str();
    set_context(&mut input, program)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    match mode {
        "direct" | "convert" | "native" => {
            let start = Instant::now();
            compact::write(&mut out, &input)?;
            out.flush()?;
            eprintln!("compact_ns={}", start.elapsed().as_nanos());
        }
        #[cfg(feature = "proof")]
        "direct-prove" | "prove" => proof::run(
            input,
            program,
            args.get(4)
                .ok_or_else(|| anyhow::anyhow!("expected output"))?,
            &mut out,
        )?,
        _ => anyhow::bail!("mode"),
    }
    out.flush()?;
    Ok(())
}

fn set_context(input: &mut ProverInput, program: &Program) -> Result<()> {
    let names: Vec<_> = program.iter_builtins().copied().collect();
    ensure!(
        names.first() == Some(&BuiltinName::output),
        "proof requires output"
    );
    input.public_segment_context = PublicSegmentContext::new(&names);
    Ok(())
}

// One fixed, hint-free program per process. Each byte requests a fresh
// execution. Never send a length or acknowledge a failure before validation.
fn frames(program: &Program, layout: LayoutName, mode: &str) -> Result<()> {
    let mut vm = (mode != "native-frames")
        .then(|| session::Session::new(program, layout))
        .transpose()?;
    if mode == "public-frames" {
        vm.as_mut().expect("C session").public_cache()?;
    }
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut command = [0];
    let mut output = Vec::new();
    while stdin.read(&mut command)? != 0 {
        ensure!(command == [1], "request");
        let mut input = if let Some(vm) = vm.as_mut() {
            adapt(vm.execute()?, program, layout, "frames")?
                .ok_or_else(|| anyhow::anyhow!("missing input"))?
        } else {
            native(None, program, layout, false)?
        };
        set_context(&mut input, program)?;
        output.clear();
        output.extend_from_slice(&[0; 8]);
        compact::write(&mut output, &input)?;
        let size = (output.len() - 8) as u64;
        ensure!(size <= 64 << 20, "compact size");
        output[..8].copy_from_slice(&size.to_le_bytes());
        stdout.write_all(&output)?;
        stdout.flush()?;
    }
    Ok(())
}
