//! Test-only comparator. Run the locked Rust VM with all security checks.
use cairo_vm::{
    cairo_run::{cairo_run_pie, CairoRunConfig},
    hint_processor::builtin_hint_processor::builtin_hint_processor_definition::BuiltinHintProcessor,
    types::layout_name::LayoutName,
    vm::runners::{cairo_pie::CairoPie, cairo_runner::RunResources},
};
use std::{path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    assert_eq!(args.len(), 3);
    let target = Path::new(&args[2]);
    assert!(!target.exists());
    let start = Instant::now();
    let source = CairoPie::read_zip_file(Path::new(&args[1]))?;
    let loaded = Instant::now();
    let config = CairoRunConfig {
        layout: LayoutName::all_cairo,
        secure_run: Some(true),
        relocate_trace: false,
        ..Default::default()
    };
    let mut hints = BuiltinHintProcessor::new(
        Default::default(),
        RunResources::new(source.execution_resources.n_steps),
    );
    let runner = cairo_run_pie(&source, &config, &mut hints)?;
    drop(source);
    let ran = Instant::now();
    let result = runner.get_cairo_pie()?;
    drop(runner);
    result.write_zip_file(target, false)?;
    std::fs::File::open(target)?.sync_all()?;
    eprintln!(
        "mode=rust read_ms={:.3} execute_validate_ms={:.3} encode_publish_ms={:.3} total_ms={:.3}",
        (loaded - start).as_secs_f64() * 1e3,
        (ran - loaded).as_secs_f64() * 1e3,
        ran.elapsed().as_secs_f64() * 1e3,
        start.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}
