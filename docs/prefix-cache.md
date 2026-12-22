# Verified prefix caching

The engine can reuse full key and value (KV) pages from earlier prompts
or generated tokens. Even after the last request releases a page, the
scheduler can keep it until another request needs the space.

A page holds 64 tokens. A 128-token prompt can reuse at most one page.
A 129-token prompt can reuse two. In both cases the engine must compute
at least the last prompt row to obtain the logits for sampling.

## Protocol

### 1. Find the longest reusable prefix

`match_cached_prefix` walks full prompt pages from left to right and stops
at the first miss. It uses the rolling hash from `chain_hash_span` to look
up a candidate in `hash_to_block`. For each candidate it checks the tokens,
the one-based page depth and the exact physical predecessor. The depths
increase at each step, so a physical page cannot appear twice in the match.

The scheduler decides all matches before it publishes any pages from the
current step. A request cannot read another row's KV values before that
row has computed them.

### 2. Attach shared pages and reserve space

`allocate_prefill_from_match` increments the matched pages' reference counts,
records `cached_prefix_blocks` and allocates the rest of the prompt.
Even a short prefill chunk reserves space for the full prompt. The slot
mapping includes only positions that this step will write.

Shared pages are full and immutable. Only an exclusively owned partial tail
can grow in place, so sharing needs no copy-on-write operation.

Under memory pressure the scheduler accounts for the uncached suffix and
pending commits. If it has to reclaim pages, it repeats the match against
the remaining cache.

### 3. Plan the prefill chunk

Let `c` be the number of cached tokens and `e` the exclusive endpoint of the
chunk. The engine processes token positions `[c, e)`. The cumulative query
length increases by `e - c` and the cumulative key length by `e`. The block
table covers all `e` positions, while the slot mapping covers only `[c, e)`.

A non-final chunk ends on a page boundary. It fills KV pages without
emitting a token. The batched sampler may compute a candidate for that row,
but the engine discards it. Commit releases the request's temporary pages
and returns the unchanged request to the front of the waiting queue.
The next plan schedules running decode requests first, then tries to resume
the prompt while the completed pages are still cached.

Only a final chunk can enter decode. Before it joins other running requests,
the scheduler checks whether vacant and reclaimable pages can cover their
remaining output budgets, including the new request's. It accounts for pages
already shared and pages that the new request will pin. Large output limits
can therefore reduce concurrency even when requests often stop early. A
request running alone can still start if its maximum output exceeds the pool.

### 4. Publish completed pages

`publish_full_prefix_pages` records the rolling hash, depth and physical
parent of each newly completed page. These fields record the page's
**provenance**. The hash index determines which pages a lookup can find.

Two requests in the same batch can compute separate physical copies of the
same prefix. The first copy wins the index entry. A child of the second
copy would fail the matcher's parent check, so the scheduler leaves that
child out of the index. It still records provenance for both copies and
their descendants. The reserved hash value zero also stops indexing a chain.

For prefill, planning publishes metadata after matching all requests.
The forward pass and KV scatter establish the page contents before a later
step can reuse them. For decode, the engine publishes newly completed pages
after the forward pass and before commit. The sampled token has no KV yet.

### 5. Release and reclaim

`deallocate` drops references from child to parent. When a page's reference
count reaches zero, its provenance determines where it goes.

| Page state | Scheduler action |
| --- | --- |
| No provenance (`prefix_depth == 0`) | Release the page and put its ID in `free_queue`. |
| Has provenance, whether indexed or not | Keep the page resident and put it in `cached_queue`. |

Cached children precede their parents. The head of `cached_queue` is
therefore a leaf. Under pressure, `reclaim_cached_leaves_until` calls
`evict_one_cached_leaf` until enough space is free. Eviction removes an
index entry only if it points to that page, then returns the ID to
`free_queue`. No resident child can still refer to the old contents when
the scheduler reuses the ID.

## Why hashes are not trusted

The hash narrows the search. A collision can cause a cache miss, but the
matcher accepts a page only after checking its tokens, depth and parent.
Two identical pages following different token histories can have different
KV values. Checking the entire parent chain keeps those histories separate.

## Proof structure

| Property | What the proof establishes | Source |
| --- | --- | --- |
| Scheduler invariants | `cs_valid`, `free_queue_valid` and `persistent_provenance_closed` cover ownership, queues, chains and safe eviction. `allocate_prefill_reuse_success` identifies the accepted chain. | [Scheduler proofs](../src/proof/scheduler/) |
| Page contents | `provenance_cache_fidelity` covers every resident chain, including unindexed pages. `registered_cache_fidelity` specializes it to cache hits. | [Provenance](../src/proof/cache/provenance.rs) |
| Preservation | New writes miss inherited pages, completed pages receive the correct KV values and reclamation preserves the surviving pages. | [Cache semantics](../src/proof/cache/semantics.rs) |
| Observable outputs | Fresh prefill, cached prefill and decode all refine the same independent request machine. | [Step refinement](../src/proof/engine/refinement.rs) and [theorem](../src/proof.rs) |

The scheduler code lives in [planning](../src/exec/cache_scheduler/planning.rs),
[matching and publication](../src/exec/cache_scheduler/prefix_cache.rs) and
[reclamation](../src/exec/cache_scheduler/reclamation.rs). The
[prefix tests](../tests/prefix_cache.rs) and
[pressure tests](../tests/cache_scheduler_pressure.rs) cover duplicate
parents and reuse under pressure. The [cold/warm experiment](../scripts/determinism_tests/README.md)
checks for actual reuse and compares logit bits on the device.

## Limitations

The proof permits different replacement policies among eligible leaves.
It guarantees neither fairness nor completion. Sliding-window attention
still retains the full causal prefix. Evicting older rows would require a
proof that they cannot affect the output.

The [verification assumptions](verification.md#open-gaps) include the
runtime representation, the imported KV scatter contract and finite
attention values.
