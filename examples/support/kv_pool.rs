// Host-side pool sizing runs once, after model loading and before Engine construction.
use pyo3::prelude::*;
use vosti_verus::boundary::tensor_runtime as rt;
use vosti_verus::types::BLOCK_SIZE;

const DEFAULT_GPU_MEMORY_UTILIZATION: f64 = 0.90;

#[derive(Debug, PartialEq)]
enum PoolSize {
    Blocks(u64),
    Fraction(f64),
}

fn pool_size(
    blocks: Option<&str>,
    fraction: Option<&str>,
    default_blocks: Option<u64>,
) -> Result<PoolSize, String> {
    if let Some(value) = blocks {
        return value
            .parse::<u64>()
            .ok()
            .filter(|n| *n > 0 && *n <= u64::MAX / BLOCK_SIZE)
            .map(PoolSize::Blocks)
            .ok_or_else(|| format!("invalid VOSTI_NUM_BLOCKS: {value:?}"));
    }
    let fraction = match fraction {
        Some(value) => value
            .parse::<f64>()
            .map_err(|_| format!("invalid VOSTI_GPU_MEMORY_UTILIZATION: {value:?}"))?,
        None => match default_blocks {
            Some(n) => return Ok(PoolSize::Blocks(n)),
            None => DEFAULT_GPU_MEMORY_UTILIZATION,
        },
    };
    if !(fraction > 0.0 && fraction < 1.0) {
        return Err("VOSTI_GPU_MEMORY_UTILIZATION must be strictly between 0 and 1".into());
    }
    Ok(PoolSize::Fraction(fraction))
}

fn blocks_for_memory(free: u64, total: u64, fraction: f64, page_bytes: u64) -> Result<u64, String> {
    let used = total
        .checked_sub(free)
        .ok_or("CUDA free memory exceeds total memory")?;
    let target = (total as f64 * fraction) as u64;
    let blocks = target
        .saturating_sub(used)
        .checked_div(page_bytes)
        .ok_or("model has no KV page storage")?;
    if blocks == 0 {
        return Err(format!(
            "KV pool cannot fit one page: total={total} free={free} target={target} page_bytes={page_bytes}"
        ));
    }
    Ok(blocks)
}

// Sample the exact bytes requested from the allocator, excluding the padding
// and segments that CUDA's caching allocator may reserve on top of payloads.
fn requested_bytes(cuda: &Bound<'_, PyModule>, device: &str) -> PyResult<u64> {
    let stats = cuda.call_method1("memory_stats", (device,))?;
    stats
        .get_item("requested_bytes.all.current")
        .map_err(|_| pyo3::exceptions::PyRuntimeError::new_err(
            "CUDA allocator does not expose requested bytes; set VOSTI_NUM_BLOCKS explicitly"
        ))?
        .extract()
}

pub fn configured_blocks(
    weights: &rt::ModelWeights,
    device: &str,
    default_blocks: Option<u64>,
) -> u64 {
    let blocks = std::env::var("VOSTI_NUM_BLOCKS").ok();
    let fraction = std::env::var("VOSTI_GPU_MEMORY_UTILIZATION").ok();
    let fraction = match pool_size(blocks.as_deref(), fraction.as_deref(), default_blocks)
        .unwrap_or_else(|error| panic!("{error}"))
    {
        PoolSize::Blocks(n) => return n,
        PoolSize::Fraction(fraction) => fraction,
    };

    let (free, total, page_bytes) = Python::with_gil(|py| -> PyResult<(u64, u64, u64)> {
        let cuda = py.import_bound("torch.cuda")?;
        cuda.call_method1("synchronize", (device,))?;
        let before = requested_bytes(&cuda, device)?;
        // Measure one complete K/V page across all layers using the same
        // allocator, dtype and per-layer geometries as the final pool.
        let (page, _) = rt::init_model_kv_caches(weights, BLOCK_SIZE as usize);
        let during = requested_bytes(&cuda, device)?;
        drop(page);
        let page_bytes = during.checked_sub(before).filter(|n| *n > 0)
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err(
                "CUDA allocator did not report the KV page allocation; set VOSTI_NUM_BLOCKS explicitly"
            ))?;
        // Release cached loading/probe allocations before measuring device usage.
        cuda.call_method0("empty_cache")?;
        let (free, total) = cuda.call_method1("mem_get_info", (device,))?.extract()?;
        Ok((free, total, page_bytes))
    }).expect("measure CUDA memory and model KV page cost");
    let blocks = blocks_for_memory(free, total, fraction, page_bytes)
        .unwrap_or_else(|error| panic!("{error}"));
    println!("KV_POOL fraction={fraction} total_bytes={total} free_bytes={free} page_bytes={page_bytes} blocks={blocks}");
    blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_blocks_take_precedence_and_examples_keep_their_small_default() {
        assert_eq!(
            pool_size(Some("8192"), Some("0.75"), None),
            Ok(PoolSize::Blocks(8192))
        );
        assert_eq!(pool_size(None, None, Some(32)), Ok(PoolSize::Blocks(32)));
        assert_eq!(pool_size(None, None, None), Ok(PoolSize::Fraction(0.90)));
        assert_eq!(
            pool_size(None, Some("0.75"), Some(32)),
            Ok(PoolSize::Fraction(0.75))
        );
        for value in ["0", "1", "-0.1", "NaN", "inf", "bad"] {
            assert!(pool_size(None, Some(value), None).is_err());
        }
        assert!(pool_size(Some("0"), None, None).is_err());
    }

    #[test]
    fn budget_includes_existing_allocations_and_rounds_down_to_pages() {
        assert_eq!(blocks_for_memory(700, 1000, 0.8, 80), Ok(6));
        assert!(blocks_for_memory(279, 1000, 0.8, 80).is_err());
        assert!(blocks_for_memory(100, 1000, 0.8, 80).is_err());
        assert!(blocks_for_memory(1001, 1000, 0.8, 80).is_err());
    }
}
