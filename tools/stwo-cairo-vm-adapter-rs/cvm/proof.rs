use anyhow::{Result, ensure};
use cairo_air::{CairoProofForRustVerifier, verifier::verify_cairo};
use cairo_vm::{Felt252, types::program::Program};
use std::{
    io::{self, Read, Write},
    time::Instant,
};
use stwo::core::{
    fri::FriParams,
    vcs::blake2_hash::Blake2sHasher,
    vcs_lifted::blake2_merkle::{Blake2sMerkleChannel as Channel, Blake2sMerkleHasher},
};
use stwo_cairo_adapter::ProverInput;
use stwo_cairo_common::{
    preprocessed_columns::preprocessed_trace::PreProcessedTraceVariant,
    prover_params::{ChannelHash, LiftingSizePolicy, ProverParameters},
};
use stwo_cairo_prover::prover::CairoProver;

// Check transport integrity while decoding, before handing data to the adapter.
pub fn read_export(
    program: &Program,
    layout: cairo_vm::types::layout_name::LayoutName,
    expected: &str,
) -> Result<crate::raw::Raw> {
    struct Tee<R>(R, Blake2sHasher);
    impl<R: Read> Read for Tee<R> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.0.read(buf)?;
            self.1.update(&buf[..n]);
            Ok(n)
        }
    }
    let mut stream = Tee(io::stdin().lock(), Blake2sHasher::new());
    let raw = crate::raw::read(io::BufReader::new(&mut stream), layout, program)?;
    ensure!(
        stream.1.finalize().to_string() == expected,
        "export digest mismatch"
    );
    Ok(raw)
}

fn limbs(x: Felt252) -> [u32; 8] {
    let bytes = x.to_bytes_le();
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

pub fn run(
    input: ProverInput,
    program: &Program,
    expected: &str,
    out: &mut impl Write,
) -> Result<()> {
    let expected: Vec<String> = serde_json::from_str(expected)?;
    let output: Vec<_> = expected
        .iter()
        .map(|s| Felt252::from_dec_str(s).map(limbs))
        .collect::<Result<_, _>>()?;
    let params = ProverParameters {
        channel_hash: ChannelHash::Blake2s,
        fri_params: FriParams::new(26, 0, 1, 91, 1, 24),
        preprocessed_trace_variant: PreProcessedTraceVariant::CanonicalSmall,
        channel_salt: 0,
        store_polynomials_coefficients: false,
        include_all_preprocessed_columns: false,
        opt_n_id_to_big_components: None,
        lifting_size_policy: LiftingSizePolicy::Auto,
    };
    let start = Instant::now();
    let proof: CairoProofForRustVerifier<Blake2sMerkleHasher> = CairoProver::<Channel>::default()
        .prove_cairo(input, params)?
        .into();
    eprintln!("prove_ns={}", start.elapsed().as_nanos());
    let start = Instant::now();
    let bytes = serde_json::to_vec(&proof)?;
    let mut proof: CairoProofForRustVerifier<Blake2sMerkleHasher> = serde_json::from_slice(&bytes)?;
    let public = &proof.claim.public_data.public_memory;
    ensure!(
        public
            .program
            .iter()
            .map(|x| Some(x.1))
            .eq(program.iter_data().map(|x| x.get_int().map(limbs))),
        "program binding"
    );
    ensure!(
        public.output.iter().map(|x| x.1).eq(output),
        "output binding"
    );
    // Pinned CanonicalSmall root from the upstream prover regression test.
    ensure!(
        proof.stark_proof.commitments[0]
            .0
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect::<String>()
            == "068d1166c9f9f0ec247641ca391ee8396170e69343dfcacc632f9638670d2bec",
        "root"
    );
    eprintln!(
        "proof_roundtrip_bind_ns={} proof_bytes={}",
        start.elapsed().as_nanos(),
        bytes.len()
    );
    let valid = proof.clone();
    let start = Instant::now();
    verify_cairo::<Channel>(valid)?;
    eprintln!("verify_ns={}", start.elapsed().as_nanos());
    if let Some(cell) = proof.claim.public_data.public_memory.output.first_mut() {
        cell.1[0] ^= 1;
        let err = verify_cairo::<Channel>(proof).expect_err("mutated public output verified");
        eprintln!("changed_output_rejected={err:?}");
    }
    out.write_all(&bytes)?;
    Ok(())
}
