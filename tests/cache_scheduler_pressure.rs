use pyo3::prelude::*;
use vosti_verus::boundary::tensor_runtime::Tensor;
use vosti_verus::exec::cache_scheduler::{
    CacheScheduler, SampleResult, SampleResults, SchedulerConfig,
};
use vosti_verus::exec::request_state::{EosTokenSet, RequestState, SamplerState};
use vosti_verus::types::BLOCK_SIZE;

fn request(id: u64, prompt_len: usize, output_len: usize) -> RequestState {
    RequestState::from_parts(
        id,
        vec![id; prompt_len],
        Vec::new(),
        SamplerState::empty(),
        output_len,
        EosTokenSet::singleton(999),
        true,
    )
}

fn lengths(tensor: &Tensor) -> Vec<usize> {
    Python::with_gil(|py| {
        tensor
            .inner
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap()
    })
}

// Read the planned query interval and sample decision before committing.
// Supply a fixed dummy sample for emitting rows so this probe needs no model.
fn step(cs: &mut CacheScheduler) -> Vec<(u64, usize, usize, bool)> {
    let (plan, _) = cs.plan(None);
    let q = lengths(&plan.cu_seqlens_q);
    let k = lengths(&plan.cu_seqlens_k);
    let mut samples = SampleResults::new();
    let mut rows = Vec::new();
    for (i, &id) in plan.scheduled_ids.iter().enumerate() {
        let end = k[i + 1] - k[i];
        let start = end - (q[i + 1] - q[i]);
        let state = cs.live_requests.get(&id).unwrap();
        if state.generated_tokens.is_empty() {
            let matched = cs.request_residency.get(&id).unwrap().cached_prefix_blocks;
            assert_eq!(start, matched as usize * BLOCK_SIZE as usize);
        }
        rows.push((id, start, end, plan.sample_mask[i]));
        if plan.sample_mask[i] {
            samples.insert(
                id,
                SampleResult {
                    sampler_state: SamplerState::empty(),
                    token: 0,
                },
            );
        }
    }
    cs.publish_decode_prefixes(&plan.scheduled_ids);
    cs.commit(&plan, &samples);
    rows
}

#[test]
fn chunked_prefill_resumes_past_a_same_step_shared_prefix() {
    let page = BLOCK_SIZE as usize;
    let donor = request(1, page + 1, 12);
    let mut long = request(2, 8 * page + 1, 1);
    long.prompt_tokens[..page].fill(1);
    let config = SchedulerConfig {
        max_num_seqs: 2,
        max_num_batched_tokens: 4 * page,
    };
    let mut cs = CacheScheduler::init_with_requests(config, 32, vec![donor, long]);
    // Both requests start cold. Only the donor owns the indexed first page.
    assert_eq!(step(&mut cs)[1], (2, 0, 2 * page, false));
    // Rebuild the second page once against the donor's physical first page.
    assert_eq!(step(&mut cs)[1], (2, page, 4 * page, false));
    assert_eq!(step(&mut cs)[1], (2, 4 * page, 7 * page, false));
    assert_eq!(step(&mut cs)[1], (2, 7 * page, 8 * page + 1, true));
    assert!(!cs.live_requests.contains_key(&2));
    assert!(cs.live_requests.contains_key(&1));
}

#[test]
fn parked_prefill_completes_without_repeated_queries_under_cache_pressure() {
    let page = BLOCK_SIZE as usize;
    for pool in [3, 9] {
        let requests = (1..=3).map(|id| request(id, 2 * page + 1, 1)).collect();
        let config = SchedulerConfig {
            max_num_seqs: 3,
            max_num_batched_tokens: page,
        };
        let mut cs = CacheScheduler::init_with_requests(config, pool, requests);
        let mut spans = vec![Vec::new(); 3];
        for turn in 1..=9 {
            if cs.live_requests.is_empty() {
                break;
            }
            for (id, start, end, final_chunk) in step(&mut cs) {
                eprintln!(
                    "pool={pool} step={turn} id={id} prefill=[{start},{end}) final={final_chunk}"
                );
                spans[id as usize - 1].push((start, end));
            }
        }
        assert!(cs.live_requests.is_empty());
        for seen in spans {
            assert_eq!(
                seen,
                [(0, page), (page, 2 * page), (2 * page, 2 * page + 1)]
            );
        }
    }
}

#[test]
fn full_suffix_admission_can_block_a_smaller_waiting_request() {
    let page = BLOCK_SIZE as usize;
    for long_first in [true, false] {
        let holder = request(1, page + 1, 4);
        let long = request(2, 2 * page + 1, 1);
        let short = request(3, 1, 1);
        let requests = if long_first {
            vec![holder, long, short]
        } else {
            vec![holder, short, long]
        };
        let config = SchedulerConfig {
            max_num_seqs: 3,
            max_num_batched_tokens: page + 1,
        };
        let mut cs = CacheScheduler::init_with_requests(config, 4, requests);
        assert_eq!(step(&mut cs), [(1, 0, page + 1, true)]);
        assert_eq!(cs.free_blocks, 2);
        let rows = step(&mut cs);
        if long_first {
            assert_eq!(rows, [(1, page + 1, page + 2, true)]);
            assert_eq!(cs.waiting, [2, 3]);
            assert_eq!(cs.free_blocks, 2);
        } else {
            assert_eq!(rows, [(1, page + 1, page + 2, true), (3, 0, 1, true)]);
            assert_eq!(cs.waiting, [2]);
        }
    }
}

#[test]
fn overlapping_decodes_have_room_to_cross_page_boundaries() {
    let page = BLOCK_SIZE as usize;
    let requests = vec![request(1, 2 * page - 1, 4), request(2, 2 * page - 1, 4)];
    let config = SchedulerConfig {
        max_num_seqs: 2,
        max_num_batched_tokens: 4 * page,
    };
    let mut cs = CacheScheduler::init_with_requests(config, 4, requests);
    // Both prompts fit side by side, but both tails would be full after their
    // first sample. Admit them in turn so at least one request can finish.
    assert_eq!(step(&mut cs), [(1, 0, 2 * page - 1, true)]);
    for _ in 0..7 {
        assert!(!step(&mut cs).is_empty());
    }
    assert!(cs.live_requests.is_empty());
}

#[test]
fn decode_growth_budget_counts_shared_resident_pages_once() {
    let page = BLOCK_SIZE as usize;
    let first = request(1, 2 * page - 1, 4);
    let mut second = request(2, 2 * page - 1, 4);
    second.prompt_tokens[..page].fill(1);
    let config = SchedulerConfig {
        max_num_seqs: 2,
        max_num_batched_tokens: 2 * page - 1,
    };
    let mut cs = CacheScheduler::init_with_requests(config, 5, vec![first, second]);
    assert_eq!(step(&mut cs), [(1, 0, 2 * page - 1, true)]);
    // One shared page, two private tails, and two future pages fit exactly.
    assert_eq!(
        step(&mut cs),
        [
            (1, 2 * page - 1, 2 * page, true),
            (2, page, 2 * page - 1, true)
        ]
    );
    for _ in 0..3 {
        assert!(!step(&mut cs).is_empty());
    }
    assert!(cs.live_requests.is_empty());
}
